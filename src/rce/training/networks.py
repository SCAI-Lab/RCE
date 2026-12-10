"""Networks for RCE-BP: encoders, heads, fusions, decoders and the Siamese regressor.

  ResNet1DEncoder   : shared 1D ResNet-18-style trunk, deterministic embedding.
                      Reuses ResBlock1d from morvade_networks.py.
  ResNet1DSiamese   : shared encoder over (x_event, x_baseline) + fusion + head.
                      fusion="subtract"  → Δz = z_e - z_b        (R1–R4, paper default)
                      fusion="attention" → learned additive fusion (G1)
                      fusion="concat"    → [z_e; z_b] → Linear → d   (ablation)
  FCHead / MoEHead  : interchangeable regression heads (--head_type).

The forward always CAN return the fused embedding Δz — R2 (RnC) and R3 (Dist)
consume it, and P1 (linear probes on frozen Δz) needs it too.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# The recipe table only — losses.py imports nothing from this module, so there
# is no cycle. Needed because with_decoder is a consequence of the STAGED
# recipe's phases, not just of loss.loss_mode.
from rce.training.losses import recipe_terms
from rce.utils import get_or


# --------------------------------------------------------------------------- #
# Paired dropout
# --------------------------------------------------------------------------- #
class PairedDropout(nn.Dropout):
    """Dropout that gives both Siamese branches the SAME mask.

    ResNet1DSiamese.forward encodes (x_event, x_baseline) as ONE concatenated
    batch of 2B rows, so row i and row i+B are the two halves of one pair. A
    plain Dropout draws an independent mask for each of them, and that noise
    lands directly in Δz = z_e - z_b, which is the quantity being regressed.
    Measured on a real batch with the transformer config: feeding IDENTICAL
    inputs (so Δz must be 0) independent masks produced ||Δz||=0.88, against a
    real-pair signal of 0.06.

    Installed on the encoder only, which is called nowhere but that forward, so
    the batch is always the concatenated pair.
    """

    def forward(self, x):  # pylint: disable=arguments-renamed
        if not self.training or self.p == 0.0:
            return x
        h = x.size(0) // 2
        keep = 1.0 - self.p
        mask = torch.empty_like(x[:h]).bernoulli_(keep).div_(keep)
        return x * torch.cat([mask, mask], dim=0)


def pair_dropouts(module):
    """Swap every nn.Dropout in `module` for PairedDropout, in place.

    Dropout carries no parameters or buffers, so state_dict keys and shapes are
    untouched and existing checkpoints keep loading.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Dropout) and not isinstance(child, PairedDropout):
            setattr(module, name, PairedDropout(child.p, child.inplace))
        else:
            pair_dropouts(child)


# --------------------------------------------------------------------------- #
# Heads
# --------------------------------------------------------------------------- #
class FCHead(nn.Module):
    """Single-hidden-layer head (the paper's 'fully-connected regression head')."""

    def __init__(self, in_dim, hidden=64, n_outputs=2, dropout=0.2):
        """Initialises the module; see the class docstring."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x):
        return self.net(x)


class MoEHead(nn.Module):
    """PaPaGei-S's regression heads (PaPaGei/models/resnet.py::ResNet1DMoE).

    One mixture-of-experts head per output. Each head mixes n_experts
    Linear(in, in//2)-ReLU-Linear(1) experts with a softmax gate read from the
    same input. PaPaGei-S's second head adds Dropout(0.3) after the ReLU, its
    first has none; outputs past the first follow the second.
    """

    def __init__(self, in_dim, n_outputs=2, n_experts=3, dropout=0.3):
        """Initialises the module; see the class docstring."""
        super().__init__()

        def expert(p):
            return nn.Sequential(
                nn.Linear(in_dim, in_dim // 2),
                nn.ReLU(),
                nn.Dropout(p) if p > 0 else nn.Identity(),
                nn.Linear(in_dim // 2, 1),
            )

        self.experts = nn.ModuleList(
            nn.ModuleList(expert(0.0 if k == 0 else dropout) for _ in range(n_experts))
            for k in range(n_outputs)
        )
        self.gates = nn.ModuleList(
            nn.Sequential(nn.Linear(in_dim, n_experts), nn.Softmax(dim=1)) for _ in range(n_outputs)
        )
        self.out_features = n_outputs

    def forward(self, x):
        outs = [
            (g(x).unsqueeze(2) * torch.stack([e(x) for e in ex], dim=1)).sum(1)
            for ex, g in zip(self.experts, self.gates)
        ]
        return torch.cat(outs, dim=1)


def build_head(head_type, in_dim, n_outputs=2, fc_hidden=64, dropout=0.2, moe_experts=3):
    """Builds the 'fc' (the paper's head) or 'moe' (PaPaGei-S's mixture-of-experts) head.

    'mlp' and 'linear' were removed on 2026-10-21: no finished run used them.
    """
    if head_type == "moe":
        return MoEHead(in_dim, n_outputs=n_outputs, n_experts=moe_experts)
    if head_type == "fc":
        return FCHead(in_dim, hidden=fc_hidden, n_outputs=n_outputs, dropout=dropout)
    raise ValueError(f"unknown head_type={head_type!r} (expected 'fc' or 'moe')")


class CrossAttentionFusion(nn.Module):
    """Cross-attention fusion: the EVENT tokens query the BASELINE tokens.

    Why this is not a variant of AttentionFusion. That module scores two
    POOLED vectors and softmaxes over the pair -- with a sequence of length 2
    there is nothing to attend over, so it is a learned gate, not attention.
    Real cross-attention needs the pre-pooled token sequences, which is why
    both encoders gained `return_tokens`.

    What it buys: a per-token comparison. The event beat can ask "which part of
    the baseline morphology does my upstroke correspond to" and read out a
    position-matched context vector, instead of comparing two summaries that
    have already averaged the waveform away.

    Superset property, as in AttentionFusion: the plain difference is kept and
    the cross-attention context enters through a ZERO-INIT output projection,
    so the module STARTS as exact subtraction fusion and can only depart from
    it if the gradient pays for it. (A gate initialised at sigmoid(-4)~0.018 is
    not small enough: the context leaves a LayerNorm with unit variance, while
    z_e - z_b is tiny; measured, a -4 gate still moved dz by 174% of its norm.)
    The MorVaDE ablation switches (thin post-norm block, concatenated context,
    raw token width, symmetric attention) were removed on 2026-10-21: no
    finished run used them.
    """

    def __init__(self, d, n_heads=4, n_layers=1, dropout=0.0):
        """Initialises the module; see the class docstring."""
        super().__init__()
        if d % n_heads != 0:
            n_heads = max(1, next((h for h in (8, 4, 2, 1) if d % h == 0), 1))
            logging.warning(
                "CrossAttentionFusion: attention width=%d not "
                "divisible by n_heads; falling back to %d heads",
                d,
                n_heads,
            )
        self.n_heads, self.n_layers = n_heads, n_layers
        self.attn_dim = self.out_dim = d
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(d)
        self.attn = nn.ModuleList(
            [
                nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
                for _ in range(n_layers)
            ]
        )
        self.ffn = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, tok_e, tok_b, z_e, z_b, return_weights=False):
        q = self.q_norm(tok_e)
        kv = self.kv_norm(tok_b)
        w = None
        for attn, ffn in zip(self.attn, self.ffn):
            a, w = attn(q, kv, kv, need_weights=return_weights, average_attn_weights=True)
            q = q + a
            q = q + ffn(q)
        ctx = self.out_norm(q).mean(dim=1)
        dz = (z_e - z_b) + self.out(ctx)
        return (dz, w) if return_weights else dz


class UFusion(nn.Module):
    """Compositional head input u = cat([Linear_i(term_i) for i in terms]).

    The grammar and the term catalogue live in fusions.md. Spec strings reach
    here with the "u:" prefix already stripped. Terms are separated by "+" and
    each is one of:

        latent        z_e | z_b | dz | dzhat | l2
        direct        corr | sbp_b | dbp_b
        combine.pool  {none|diff|xattn|slratio}.{avg|max|std|cm|flat}[@k]

    "@k" swaps which window is the query, so `none.cm+none.cm@k` yields cm(q)
    and cm(k) as two SEPARATE terms — that is the timing feature. cm(q - k),
    spelled `diff.cm`, is a different quantity and is not a substitute for it.

    Every term gets its OWN nn.Linear. Sharing one projection would force the
    terms into a common subspace, which is the thing this class exists to avoid.

    Tokens are taken from the PROJECTED sequence by default (arch.u_token_width,
    'proj' | 'raw'). With 'proj', pooling is the mean and proj is affine, so
    `none.avg` reproduces z_e exactly — which is what makes `z_e+none.avg` an
    exact width control (same width, provably zero new information).
    """

    LATENT = ("z_e", "z_b", "dz", "dzhat", "l2")
    DIRECT = ("corr", "sbp_b", "dbp_b")
    COMBINE = ("none", "diff", "xattn", "slratio")
    POOL = ("avg", "max", "std", "cm", "flat")

    def __init__(
        self, spec, d, token_channels, n_heads=4, eps=1e-6, proj_mode="cat", n_tokens=None
    ):
        """Initialises the module; see the class docstring."""
        super().__init__()
        if proj_mode not in ("cat", "on_cat", "raw"):
            raise ValueError(
                f"UFusion: proj_mode={proj_mode!r}; expected "
                "'cat' (project then concat), 'on_cat' "
                "(concat then project) or 'raw' (concat, no "
                "projection)"
            )
        self.n_tokens = n_tokens
        self.spec, self.eps, self.proj_mode = spec, eps, proj_mode
        self.terms = self._parse(spec)

        # What the caller must supply. Derived from the parsed terms, never from
        # a hard-coded list of spec names.
        self.needs_tokens = any(t[0] in ("combine", "corr") for t in self.terms)
        self.needs_sbp_b = any(t[0] == "sbp_b" for t in self.terms)
        self.needs_dbp_b = any(t[0] == "dbp_b" for t in self.terms)

        if n_tokens is None and any(t[0] == "combine" and t[2] == "flat" for t in self.terms):
            raise ValueError(
                f"UFusion: spec {spec!r} uses a '.flat' pool, which "
                "needs the token count (n_tokens) at construction"
            )
        widths = [self._in_width(t, d, token_channels, n_tokens) for t in self.terms]
        if proj_mode == "raw":
            # 'ur:' -- concatenate the terms as they are, no learned map. This is
            # what lets RnC contrast e.g. the flattened token difference
            # (`ur:diff.flat`) directly rather than a learned projection of it.
            self.proj = nn.ModuleList()
            self.out_dim = sum(widths)
        elif proj_mode == "cat":
            # Project each term, THEN concatenate: u is d * n_terms wide and
            # every term keeps its own subspace.
            self.proj = nn.ModuleList([nn.Linear(w, d) for w in widths])
            self.out_dim = d * len(self.terms)
        else:
            # Concatenate the RAW terms, then one Linear over the whole thing.
            # This is what the legacy `concat` fusion does, and it is equivalent
            # to summing per-term projections -- so u stays d wide however many
            # terms there are, and the terms share one subspace.
            self.proj = nn.ModuleList([nn.Linear(sum(widths), d)])
            self.out_dim = d

        if self.needs_sbp_b:
            # Whole-split standardisation of the absolute baseline SBP, filled
            # by set_sbp_stats() from the TRAIN split (see train.py::fit).
            # An affine map with run-fixed constants is a bijection, so the
            # term stays absolute and subject-specific -- unlike per-batch
            # re-centring, which would make it relative to whoever else is in
            # the batch and, under SubjectIIDBatchSampler, a different function
            # every step. Registered only when the spec asks for it, so no
            # other arm gains state_dict keys.
            self.register_buffer("sbp_mean", torch.zeros(1))
            self.register_buffer("sbp_std", torch.ones(1))
        if self.needs_dbp_b:
            # Same treatment for the baseline DBP ('dbp_b', 24 Oct 2026).
            self.register_buffer("dbp_mean", torch.zeros(1))
            self.register_buffer("dbp_std", torch.ones(1))

        if any(t[0] == "combine" and t[1] == "xattn" for t in self.terms):
            c = token_channels
            if c % n_heads:
                n_heads = next((h for h in (8, 4, 2, 1) if c % h == 0), 1)
                logging.warning(
                    "UFusion: token width %d not divisible by " "n_heads; falling back to %d heads",
                    c,
                    n_heads,
                )
            self.attn = nn.MultiheadAttention(c, n_heads, batch_first=True)
        else:
            self.attn = None

    @staticmethod
    def _in_width(t, d, token_channels, n_tokens=None):
        if t[0] == "combine" and t[2] == "flat":
            return token_channels * n_tokens  # every position, in order
        if t[0] in ("combine", "corr"):
            return token_channels
        if t[0] in ("sbp_b", "dbp_b"):
            return 1
        return 1 if t[1] == "l2" else d

    @classmethod
    def _legal(cls):
        return (
            f"latent {list(cls.LATENT)}; direct {list(cls.DIRECT)}; "
            f"combine.pool {list(cls.COMBINE)}.{list(cls.POOL)} "
            f"(optional @k suffix)"
        )

    @classmethod
    def _parse(cls, spec):
        """Validate the whole spec at construction, not at the first forward."""
        terms = []
        for raw in [s.strip() for s in spec.split("+") if s.strip()]:
            name, _, win = raw.partition("@")
            if win not in ("", "k"):
                raise ValueError(
                    f"UFusion: term {raw!r} — window suffix must "
                    f"be '@k'; got '@{win}'. Legal: {cls._legal()}"
                )
            swap = win == "k"
            if "." in name:
                combine, _, pool = name.partition(".")
                if combine not in cls.COMBINE or pool not in cls.POOL:
                    raise ValueError(
                        f"UFusion: term {raw!r} is not a legal "
                        f"combine.pool. Legal: {cls._legal()}"
                    )
                terms.append(("combine", combine, pool, swap))
            elif name in cls.LATENT:
                terms.append(("latent", name))
            elif name in cls.DIRECT:
                terms.append((name,))
            else:
                raise ValueError(f"UFusion: unknown term {name!r}. " f"Legal: {cls._legal()}")
        if not terms:
            raise ValueError(f"UFusion: spec {spec!r} has no terms. " f"Legal: {cls._legal()}")
        return terms

    def set_sbp_stats(self, mean, std):
        """Fill the sbp_b standardisation buffers from the train split."""
        if self.needs_sbp_b:
            self.sbp_mean.fill_(float(mean))
            self.sbp_std.fill_(max(float(std), 1e-6))

    def set_dbp_stats(self, mean: float, std: float) -> None:
        """Fill the dbp_b standardisation buffers from the train split."""
        if self.needs_dbp_b:
            self.dbp_mean.fill_(float(mean))
            self.dbp_std.fill_(max(float(std), 1e-6))

    def _combine(self, kind, q, k):
        if kind == "none":
            return q
        if kind == "diff":
            return q - k
        if kind == "slratio":
            # sign(x)*log1p(|x|), NOT log(x + eps). The tokens are
            # pre-activation — ResBlock1d returns h + identity with no trailing
            # ReLU — so ~48% of entries are negative on real input and log()
            # would be NaN on half of every batch. This form is odd, ~identity
            # near zero, compressive in the tails.
            return torch.sign(q) * torch.log1p(q.abs()) - torch.sign(k) * torch.log1p(k.abs())
        return q + self.attn(q, k, k, need_weights=False)[0]

    def _pool(self, kind, h):
        if kind == "flat":
            # No reduction: (B, L, C) -> (B, L*C) with position order kept, so an
            # L2 distance on it sums per-position differences -- the timing that
            # every other pool throws away.
            return h.flatten(1)
        if kind == "avg":
            return h.mean(dim=1)
        if kind == "max":
            return h.amax(dim=1)
        if kind == "std":
            return h.std(dim=1)
        # cm: centre of mass along positions — WHERE each channel peaks. Built
        # on the device from the token count, so no host sync per batch.
        pos = torch.linspace(0, 1, h.size(1), device=h.device, dtype=h.dtype).view(1, -1, 1)
        return (h.softmax(dim=1) * pos).sum(dim=1)

    def _corr(self, q, k):
        """Per-channel Pearson correlation of q and k along positions."""
        qc = q - q.mean(dim=1, keepdim=True)
        kc = k - k.mean(dim=1, keepdim=True)
        den = qc.norm(dim=1) * kc.norm(dim=1) + self.eps
        return (qc * kc).sum(dim=1) / den

    def forward(self, tok_e, tok_b, z_e, z_b, sbp_b=None, dbp_b=None):
        dz = z_e - z_b
        parts = []
        for t in self.terms:
            if t[0] == "latent":
                n = t[1]
                if n == "z_e":
                    v = z_e
                elif n == "z_b":
                    v = z_b
                elif n == "dz":
                    v = dz
                elif n == "dzhat":
                    v = dz / (dz.norm(dim=-1, keepdim=True) + self.eps)
                else:  # l2
                    v = dz.norm(dim=-1, keepdim=True)
            elif t[0] == "corr":
                v = self._corr(tok_e, tok_b)
            elif t[0] == "sbp_b":
                if sbp_b is None:
                    raise RuntimeError(
                        "UFusion: spec includes 'sbp_b' but no value was "
                        "passed; the dataset must emit meta['sbp_b']."
                    )
                v = (sbp_b.view(-1, 1).to(z_e.dtype) - self.sbp_mean) / self.sbp_std
            elif t[0] == "dbp_b":
                if dbp_b is None:
                    raise RuntimeError(
                        "UFusion: spec includes 'dbp_b' but no value was "
                        "passed; the dataset must emit meta['dbp_b']."
                    )
                v = (dbp_b.view(-1, 1).to(z_e.dtype) - self.dbp_mean) / self.dbp_std
            else:  # combine.pool
                _, combine, pool, swap = t
                q, k = (tok_b, tok_e) if swap else (tok_e, tok_b)
                v = self._pool(pool, self._combine(combine, q, k))
            parts.append(v)
        if self.proj_mode == "raw":
            return torch.cat(parts, dim=1)
        if self.proj_mode == "on_cat":
            return self.proj[0](torch.cat(parts, dim=1))
        return torch.cat([p(v) for p, v in zip(self.proj, parts)], dim=1)


# PaPaGei-S (PaPaGei/models/resnet.py::BasicBlock) puts Dropout(p=0.5) before
# both convs of every block; encoder_type='papagei' uses the same value.
PAPAGEI_BLOCK_DROPOUT = 0.5


def _pad_same(x, kernel_size, stride):
    """Pads x the PaPaGei 'same' way (MyConv1dPadSame / MyMaxPool1dPadSame).

    The output length is ceil(L / stride), with the odd sample on the RIGHT.
    """
    length = x.size(-1)
    out = (length + stride - 1) // stride
    p = max(0, (out - 1) * stride + kernel_size - length)
    return F.pad(x, (p // 2, p - p // 2))


class PaPaGeiShortcut(nn.Module):
    """Parameter-free PaPaGei shortcut (BasicBlock.forward).

    Maxpool with 'same' padding when the block halves the length, then
    zero-padded channels when it widens.
    """

    def __init__(self, in_ch, out_ch, stride):
        """Initialises the module; see the class docstring."""
        super().__init__()
        self.in_ch, self.out_ch, self.stride = in_ch, out_ch, stride

    def forward(self, x):
        if self.stride > 1:
            # MyMaxPool1dPadSame computes its padding with stride 1: one zero
            # on the right, then a kernel=stride max pool.
            x = F.max_pool1d(_pad_same(x, self.stride, 1), self.stride)
        if self.out_ch != self.in_ch:
            ch1 = (self.out_ch - self.in_ch) // 2
            x = F.pad(x.transpose(-1, -2), (ch1, self.out_ch - self.in_ch - ch1)).transpose(-1, -2)
        return x


class Conv1dPadSame(nn.Conv1d):
    """Conv1d subclass that applies PaPaGei's 'same' padding inside forward.

    A Conv1d subclass rather than a wrapper, so state_dict keys stay `convN.weight` and
    adapters/LoRA still recognise it. LoRAConv1d's 1x1 branch sees the unpadded input and yields
    ceil(L / stride), the same length as this conv.
    """

    def forward(self, x):  # pylint: disable=arguments-renamed
        return super().forward(_pad_same(x, self.kernel_size[0], self.stride[0]))


class ResBlock1d(nn.Module):
    """Pre-activation 1D residual block with optional stride-2 downsampling.

    The keyword switches exist for encoder_type='papagei'. Their defaults build
    the original block, so every other encoder is unchanged.

    Args:
        in_ch: Input channels.
        out_ch: Output channels.
        kernel_size: Kernel size of both convs.
        stride: Stride of conv1 and of the shortcut (2 halves the length).
        dropout: Dropout rate before conv2, and before conv1 when preact is True
            (PaPaGei: 0.5).
        preact: False means no BN-ReLU-dropout before conv1 (PaPaGei's first
            block; the stem has just applied BN-ReLU).
        papagei_skip: PaPaGei's weight-free shortcut and its 'same' conv padding.
        bias: Biases on the convs, as in PaPaGei-S (every conv is followed by BN
            in both trunks, so RCE drops them).
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        kernel_size=3,
        stride=1,
        dropout=0.0,
        preact=True,
        papagei_skip=False,
        bias=False,
    ):
        """Initialises the module; see the class docstring."""
        super().__init__()
        conv = Conv1dPadSame if papagei_skip else nn.Conv1d
        pad = 0 if papagei_skip else kernel_size // 2
        self.preact = preact
        self.bn1 = nn.BatchNorm1d(in_ch) if preact else nn.Identity()
        self.conv1 = conv(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=bias)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.conv2 = conv(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=bias)
        self.act = nn.ReLU(inplace=True)
        self.drop1 = nn.Dropout(dropout) if dropout > 0 and preact else nn.Identity()
        self.drop2 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if papagei_skip:
            self.skip = PaPaGeiShortcut(in_ch, out_ch, stride)
        elif stride != 1 or in_ch != out_ch:
            self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=bias)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        h = self.drop1(self.act(self.bn1(x))) if self.preact else x
        h = self.conv1(h)
        h = self.conv2(self.drop2(self.act(self.bn2(h))))
        return h + identity


class LearnedPositionalEncoding(nn.Module):
    """Learned additive positional embedding for up to `max_len` tokens."""

    def __init__(self, d_model, max_len):
        """Initialises the module; see the class docstring."""
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #
class ResNet1DEncoder(nn.Module):
    """Deterministic 1D ResNet trunk that returns a single embedding vector.

    It has NO fc_mu/fc_logvar — one embedding vector is what a Siamese
    regressor needs.

    blocks_per_stage=2 with 4 stages ≈ ResNet-18 depth.
    Global average pooling (not flatten) keeps the parameter count independent
    of input_length, so the same checkpoint transfers across resampled cohorts.
    """

    def __init__(
        self,
        input_length=250,
        in_channels=1,
        embed_dim=128,
        base_channels=32,
        blocks_per_stage=2,
        n_stages=4,
        kernel_size=3,
        stem_kernel=7,
        with_attn=False,
        attn_heads=4,
        attn_layers=2,
        dropout=0.0,
        papagei_style=False,
        papagei_block_dropout=None,
        papagei_halving=None,
        papagei_skip=None,
        papagei_preact0=None,
        final_bn_relu=False,
        conv_bias=False,
    ):
        """Initialises the module; see the class docstring."""
        super().__init__()
        # conv_bias: biases on the stem and every block conv, as in PaPaGei-S.
        # False by default, so existing encoders are unchanged.
        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels, base_channels, stem_kernel, padding=stem_kernel // 2, bias=conv_bias
            ),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )

        # blocks_per_stage: an int (the same count in every stage) or one count
        # per stage, e.g. [4, 4, 4, 4, 2] for the PaPaGei-S layout
        # (encoder_type='papagei').
        # The length check matters: ResNet1DDecoder reads n_stages, not the list.
        per_stage = (
            [blocks_per_stage] * n_stages
            if isinstance(blocks_per_stage, int)
            else list(blocks_per_stage)
        )
        if len(per_stage) != n_stages:
            raise ValueError(
                f"blocks_per_stage={blocks_per_stage!r} has "
                f"{len(per_stage)} entries but n_stages={n_stages}"
            )

        # PaPaGei-S block internals, each switchable on its own for the
        # component ablation. None => the PaPaGei-S value, so a papagei_style
        # encoder built without these keys is bit-identical to before.
        pg_drop = (
            PAPAGEI_BLOCK_DROPOUT if papagei_block_dropout is None else float(papagei_block_dropout)
        )
        pg_halve = True if papagei_halving is None else bool(papagei_halving)
        pg_skip = True if papagei_skip is None else bool(papagei_skip)
        # PaPaGei-S omits the BN-ReLU before block 0's first conv, because the
        # stem has just applied one. True restores the RCE block, which
        # applies it again — one BatchNorm, 2*base_channels params. Reverting
        # all four switches AND this one reproduces the plain resnet trunk.
        pg_preact0 = False if papagei_preact0 is None else bool(papagei_preact0)

        stages, c_in, g = [], base_channels, 0
        for s, n_blocks in enumerate(per_stage):
            c_out = base_channels * (2**s)
            if papagei_style:
                # PaPaGei-S (ResNet1D): halve at every odd block g
                # (downsample_gap=2), independently of the widening at each
                # stage's first block (increasefilter_gap=4 for [4,4,4,4,2]).
                # pg_halve=False falls back to the RCE schedule: halve
                # once per stage, at its first block.
                blocks = []
                for b in range(n_blocks):
                    stride = (2 if g % 2 == 1 else 1) if pg_halve else (2 if b == 0 else 1)
                    blocks.append(
                        ResBlock1d(
                            c_in if b == 0 else c_out,
                            c_out,
                            kernel_size=kernel_size,
                            stride=stride,
                            dropout=pg_drop,
                            preact=(pg_preact0 if g == 0 else True),
                            papagei_skip=pg_skip,
                            bias=conv_bias,
                        )
                    )
                    g += 1
            else:
                blocks = [
                    ResBlock1d(c_in, c_out, kernel_size=kernel_size, stride=2, bias=conv_bias)
                ]
                blocks += [
                    ResBlock1d(c_out, c_out, kernel_size=kernel_size, bias=conv_bias)
                    for _ in range(n_blocks - 1)
                ]
            stages.append(nn.Sequential(*blocks))
            c_in = c_out
        self.stages = nn.ModuleList(stages)

        # PaPaGei-S ends its trunk with BN-ReLU before pooling; RCE pools
        # straight out of the last block. Identity by default, so existing
        # encoders are unchanged.
        self.final_norm = (
            nn.Sequential(nn.BatchNorm1d(c_in), nn.ReLU(inplace=True))
            if final_bn_relu
            else nn.Identity()
        )

        # PaPaGei's 9 halvings reach length 1 at 250/500 samples, where a
        # train-mode BatchNorm fed a single row has one value per channel and
        # raises; two rows avoid that. Other encoders keep the one-row probe.
        probe_rows = 2 if papagei_style else 1
        with torch.no_grad():
            h = self.stem(torch.zeros(probe_rows, in_channels, input_length))
            for st in self.stages:
                h = st(h)
        self.out_channels, self.out_length = h.shape[1], h.shape[2]
        if self.out_length < 4:
            logging.warning(
                "ResNet1DEncoder: out_length=%d is very short — "
                "reduce n_stages or increase input_length",
                self.out_length,
            )

        self.with_attn = with_attn
        if with_attn:
            d = self.out_channels
            self.pos = LearnedPositionalEncoding(d, self.out_length)
            layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=attn_heads,
                dim_feedforward=4 * d,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.attn = nn.TransformerEncoder(layer, num_layers=attn_layers)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Sequential(
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(self.out_channels, embed_dim),
        )
        self.embed_dim = embed_dim

    @property
    def token_channels(self):
        """Width of the PRE-projection token sequence (return_tokens='raw')."""
        return self.out_channels

    def proj_tokens(self, tok_raw):
        """Projects raw tokens (B, T, out_channels) to (B, T, embed_dim).

        This is exactly what return_tokens='proj' yields. Split out so a caller that asked for raw
        tokens can recover the projected ones without a second encoder pass.
        """
        return self.proj(tok_raw)

    def forward(self, x, return_tokens=None):
        """Encodes x and returns the pooled embedding or a token sequence.

        Args:
            x: Input batch (B, C, L).
            return_tokens: None -> pooled (B, embed_dim); 'proj' -> projected
                tokens (B, T, embed_dim); 'raw' -> pre-projection
                (B, T, out_channels). An enum, not a bool: 'raw' and 'proj'
                differ in WIDTH, so a caller that got one where it wanted the
                other would only fail later, on a shape.
        """
        if return_tokens not in (None, "proj", "raw"):
            raise ValueError(f"return_tokens={return_tokens!r}; expected None, " "'proj' or 'raw'")
        h = self.stem(x)
        for st in self.stages:
            h = st(h)
        h = self.final_norm(h)
        if self.with_attn:
            h = self.attn(self.pos(h.transpose(1, 2))).transpose(1, 2)
        if return_tokens == "raw":
            # Only arch.xattn_token_width='raw' asks for this — it is the width
            # MorVaDE attends over, and it is NOT the projected sequence.
            return h.transpose(1, 2)
        if return_tokens == "proj":
            # (B, C, L') -> (B, L', embed_dim). self.proj is Linear over the
            # last dim, so it applies per token. Pooling AFTER projection is
            # equivalent to the pooled path below (proj is affine and pool is a
            # mean), so the two branches stay consistent.
            return self.proj(h.transpose(1, 2))
        h = self.pool(h).squeeze(-1)
        return self.proj(h)

    def pool_tokens(self, tok):
        """Pool a (B, T, embed_dim) token sequence the way forward() does.

        Mean pooling here matches AdaptiveAvgPool1d followed by the affine
        proj, since mean(W x_i + b) == W mean(x_i) + b.
        """
        return tok.mean(dim=1)

    def blocks(self):
        # self.proj is the Linear that produces the embedding. It was missing
        # here, so freeze_backbone froze it while lp_gradual_ft never unfroze
        # it -- the layer that literally produces Delta z stayed frozen through
        # every gradual stage.
        """Ordered trainable units (stem, stages, pool, projection) for gradual / RGN FT."""
        return [self.stem, *self.stages] + ([self.attn] if self.with_attn else []) + [self.proj]


# --------------------------------------------------------------------------- #
# Transformer encoder
# --------------------------------------------------------------------------- #
class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sin/cos table.

    Preferred over learned PE when n_tokens changes between cohorts (a learned table is tied to the
    token count it was trained at; the sinusoid extrapolates).
    """

    def __init__(self, d_model, max_len=4096):
        """Initialises the module; see the class docstring."""
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class PatchTokenizer(nn.Module):
    """Waveform -> token sequence.

    A strided Conv1d IS the patch embedding (kernel=patch_size,
    stride=patch_stride): it is exactly a linear projection of each window,
    and overlapping windows (stride < patch) are available for free. An
    optional short conv stem runs first, because a raw 1-sample-resolution
    linear patch projection throws away the local morphology (upstroke slope,
    notch) that a PPG/ABP template carries, and self-attention over ~25 tokens
    cannot recover it.

    Owns the CLS token and the positional encoding so that
    Transformer1DEncoder.blocks()[0] is a self-contained unfreezable unit —
    otherwise lp_gradual_ft would leave cls/pos frozen forever.
    """

    def __init__(
        self,
        in_channels,
        d_model,
        patch_size=10,
        patch_stride=None,
        stem_kernel=7,
        stem_channels=None,
        pool="cls",
        pos="sinusoidal",
        max_tokens=4096,
        dropout=0.0,
        tang_style=False,
        cls_token=None,
    ):
        """Initialises the module; see the class docstring."""
        super().__init__()
        patch_stride = patch_stride or patch_size
        self.patch_size, self.patch_stride = patch_size, patch_stride
        self.pool = pool
        # tang_style: Tang always carries a CLS token, whatever the pooling, and
        # leaves it OUT of the positional encoding, so the patches take
        # positions 0..N-1 (tang10s/models.py::sinusoidal_with_cls).
        self.tang_style = tang_style

        if stem_kernel and stem_kernel > 1:
            c = stem_channels or max(8, d_model // 4)
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, c, stem_kernel, padding=stem_kernel // 2, bias=False),
                nn.BatchNorm1d(c),
                nn.GELU(),
            )
            proj_in = c
        else:
            self.stem = nn.Identity()
            proj_in = in_channels

        self.proj = nn.Conv1d(proj_in, d_model, kernel_size=patch_size, stride=patch_stride)

        # cls_token: None keeps the default (a CLS token iff pool='cls' or
        # tang_style); False removes Tang's always-present CLS (component
        # ablation). pool='cls' reads that token, so it cannot drop it.
        want_cls = (pool == "cls" or tang_style) if cls_token is None else bool(cls_token)
        if pool == "cls" and not want_cls:
            raise ValueError("cls_token=False needs transformer_pool mean or attention")
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model)) if want_cls else None
        if self.cls is not None:
            nn.init.trunc_normal_(self.cls, std=0.02)

        if pos == "learned":
            self.pos = LearnedPositionalEncoding(d_model, max_tokens)
        elif pos == "sinusoidal":
            self.pos = SinusoidalPositionalEncoding(d_model, max_tokens)
        elif pos == "none":
            self.pos = nn.Identity()
        else:
            raise ValueError(f"pos={pos!r} (expected learned/sinusoidal/none)")
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def n_tokens(self, input_length):
        """Number of tokens (incl. CLS) produced for an input of `input_length` samples."""
        n = (input_length - self.patch_size) // self.patch_stride + 1
        return n + (1 if self.cls is not None else 0)

    def forward(self, x):  # (B, C, L) -> (B, T, d)
        h = self.proj(self.stem(x)).transpose(1, 2)  # (B, T, d)
        if self.tang_style:
            h = self.pos(h)  # patches only; CLS unencoded
            if self.cls is not None:
                h = torch.cat([self.cls.expand(h.size(0), -1, -1), h], dim=1)
            return self.drop(h)
        if self.cls is not None:
            h = torch.cat([self.cls.expand(h.size(0), -1, -1), h], dim=1)
        return self.drop(self.pos(h))


class AttentionPool1d(nn.Module):
    """Tang's attention pooling (tang10s/models.py::AttentionPool), (B, T, d) -> (B, d).

    One learned query attends over the token sequence, then a residual MLP on
    the pooled vector. Separate q/k/v Linears as in Tang, rather than
    nn.MultiheadAttention, so LoRA and adapters (which target
    TransformerEncoderLayer) leave it alone.
    """

    def __init__(self, dim, heads=8, mlp_ratio=4, tang_init=True):
        """Initialises the module; see the class docstring."""
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"AttentionPool1d: dim={dim} is not divisible by " f"heads={heads}")
        self.heads, self.head_dim = heads, dim // heads
        self.latent = nn.Parameter(torch.zeros(1, 1, dim))
        self.key_layer = nn.Linear(dim, dim)
        self.query_layer = nn.Linear(dim, dim)
        self.value_layer = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim)
        )
        nn.init.normal_(self.latent, std=0.02)
        if tang_init:
            _tang_init(self)

    def forward(self, x):
        b, n, d = x.shape
        q = self.query_layer(self.latent.expand(b, -1, -1))
        q = q.reshape(b, 1, self.heads, self.head_dim).transpose(1, 2)
        k = self.key_layer(x).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.value_layer(x).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        h = ((q * self.head_dim**-0.5) @ k.transpose(-2, -1)).softmax(-1) @ v
        h = self.proj(h.transpose(1, 2).reshape(b, 1, d))
        h = h + self.mlp(self.norm(h))
        return h[:, 0]


def _tang_init(module):
    """Applies Tang's initialisation (tang10s/models.py::_init_module) to `module`.

    Mapped onto PyTorch's fused attention: each Q/K/V slice of in_proj_weight
    gets its own Xavier draw, so its std matches Tang's separate d x d
    query/key/value Linears rather than that of one 3d x d tensor.
    """
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None:
            with torch.no_grad():
                for w in m.in_proj_weight.chunk(3, dim=0):
                    nn.init.xavier_normal_(w)
                if m.in_proj_bias is not None:
                    m.in_proj_bias.zero_()
        elif isinstance(m, nn.LayerNorm) and m.elementwise_affine:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class Transformer1DEncoder(nn.Module):
    """Deterministic transformer trunk, a drop-in for ResNet1DEncoder.

    Same constructor contract (input_length / in_channels / embed_dim), same
    forward signature (B, C, L) -> (B, embed_dim), same blocks() protocol.

    Notes that matter for this model rather than for transformers in general:

      * norm_first=True (pre-LN). Post-LN needs a warmup schedule to train at
        all at this depth; pre-LN does not, and the tuner's warmup_epochs may
        legitimately be sampled as 0.
      * pool='cls' by default. Mean pooling over tokens is a second averaging
        on top of the fusion subtraction and empirically washes out the small
        Δ-signal; a CLS token lets attention decide what to read out.
      * embedding is projected to embed_dim from d_model, so embed_dim keeps
        its meaning as "the width Δz lives in" — the RnC geometry and every
        downstream probe are unchanged when d_model is retuned.
      * LayerNorm everywhere except the conv stem means the batch composition
        of the subject-IID sampler no longer perturbs the trunk statistics
        (the ResNet trunk's BatchNorm did).
    """

    def __init__(
        self,
        input_length=250,
        in_channels=1,
        embed_dim=128,
        d_model=128,
        depth=4,
        n_heads=4,
        mlp_ratio=4.0,
        patch_size=10,
        patch_stride=None,
        dropout=0.0,
        attn_dropout=0.1,
        pool="cls",
        pos="sinusoidal",
        stem_kernel=7,
        activation="gelu",
        tang_style=False,
        token_proj=True,
        norm_first=True,
        final_norm_affine=None,
        tang_init=None,
        cls_token=None,
        window_znorm=False,
        **unused,
    ):
        """Initialises the module; see the class docstring."""
        super().__init__()
        if unused:
            logging.debug("Transformer1DEncoder: ignoring %s", sorted(unused))

        if d_model % n_heads != 0:
            d_new = int(math.ceil(d_model / n_heads) * n_heads)
            logging.warning(
                "Transformer1DEncoder: d_model=%d not divisible by "
                "n_heads=%d — rounding up to %d",
                d_model,
                n_heads,
                d_new,
            )
            d_model = d_new

        self.tokenizer = PatchTokenizer(
            in_channels,
            d_model,
            patch_size=patch_size,
            patch_stride=patch_stride,
            stem_kernel=stem_kernel,
            pool=pool,
            pos=pos,
            dropout=attn_dropout,
            tang_style=tang_style,
            cls_token=cls_token,
        )
        self.pool = pool
        self.n_tokens = self.tokenizer.n_tokens(input_length)
        if self.n_tokens < 4:
            logging.warning(
                "Transformer1DEncoder: only %d token(s) for "
                "input_length=%d, patch=%d, stride=%d — attention "
                "has almost nothing to attend over; reduce "
                "patch_size or patch_stride.",
                self.n_tokens,
                input_length,
                patch_size,
                patch_stride or patch_size,
            )

        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=int(mlp_ratio * d_model),
                    dropout=attn_dropout,
                    batch_first=True,
                    norm_first=norm_first,
                    activation=activation,
                    # Tang's blocks use eps 1e-6; 1e-5 is PyTorch's default.
                    layer_norm_eps=1e-6 if tang_style else 1e-5,
                )
                for _ in range(depth)
            ]
        )
        # Tang's downstream encoder ends in a LayerNorm with no learnable
        # scale/shift (TangRegressor: final_norm_affine=False, eps 1e-5).
        # final_norm_affine / tang_init / token_proj / window_znorm: None or the
        # default reproduces every saved run; each can be flipped on its own
        # (Tang component ablation, Appendix E of the block report).
        affine = (not tang_style) if final_norm_affine is None else bool(final_norm_affine)
        self.norm = nn.LayerNorm(d_model, elementwise_affine=affine)
        if token_proj:
            self.proj = nn.Sequential(
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(d_model, embed_dim),
            )
        else:
            # Tang pools the d_model-wide tokens directly: no per-token Linear.
            # Kept a Sequential (possibly empty) so LoRA / proj_tokens still work.
            if embed_dim != d_model:
                raise ValueError(
                    f"token_proj=False needs embed_dim == d_model " f"({embed_dim} != {d_model})"
                )
            self.proj = nn.Sequential(*([nn.Dropout(dropout)] if dropout > 0 else []))
        self.window_znorm = bool(window_znorm)
        do_tang_init = tang_style if tang_init is None else bool(tang_init)
        # pool='attention' (Tang) pools the PROJECTED tokens rather than the
        # raw ones, so pool_tokens(proj tokens) == forward(x) still holds; the
        # token path of cross-attention and u: fusions depends on it.
        self.attn_pool = (
            AttentionPool1d(
                embed_dim,
                n_heads,
                int(mlp_ratio),
                tang_init=True if tang_init is None else bool(tang_init),
            )
            if pool == "attention"
            else None
        )
        if do_tang_init:
            _tang_init(self)
            with torch.no_grad():
                # Tang overwrites only the patch conv's weight, not its bias.
                nn.init.xavier_normal_(self.tokenizer.proj.weight.flatten(1))
            if self.tokenizer.cls is not None:
                nn.init.normal_(self.tokenizer.cls, std=0.02)
        self.d_model, self.depth = d_model, depth
        self.embed_dim = embed_dim
        # Transformer1DDecoder reconstructs to this; the tokenizer cannot
        # supply it (patches need not tile L exactly).
        self.input_length = input_length

    @property
    def token_channels(self):
        """Width of the PRE-projection token sequence (return_tokens='raw')."""
        return self.d_model

    def proj_tokens(self, tok_raw):
        """Projects raw tokens (B, T, d_model) to (B, T, embed_dim).

        This is exactly what return_tokens='proj' yields.
        """
        return self.proj(tok_raw)

    def forward(self, x, return_tokens=None):  # (B, C, L) -> (B, embed_dim)
        """Encodes x and returns the pooled embedding or a token sequence.

        Args:
            x: Input batch (B, C, L).
            return_tokens: None -> pooled (B, embed_dim); 'proj' -> projected
                tokens (B, T, embed_dim); 'raw' -> pre-projection (B, T, d_model).
        """
        if return_tokens not in (None, "proj", "raw"):
            raise ValueError(f"return_tokens={return_tokens!r}; expected None, " "'proj' or 'raw'")
        if self.window_znorm:
            # Tang's forward, on top of the stored subject z-normalisation
            x = znorm_windows(x)
        h = self.tokenizer(x)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        if return_tokens == "raw":
            return h
        if return_tokens == "proj":
            # Keep the CLS token in the sequence: it is a legitimate thing for
            # the other branch to attend to, and dropping it would make the
            # token count depend on transformer_pool.
            return self.proj(h)
        if self.attn_pool is not None:
            return self.pool_tokens(self.proj(h))
        h = h[:, 0] if self.pool == "cls" else h.mean(dim=1)
        return self.proj(h)

    def pool_tokens(self, tok):
        """Pool a (B, T, embed_dim) token sequence the way forward() does.

        MUST honour transformer_pool: with pool='cls', mean-pooling the tokens
        instead would make the token path's z_e a different vector from the
        pooled path's, so cross-attention fusion would not reduce to
        subtraction fusion even with the context gated off.
        """
        if self.attn_pool is not None:
            # Tang pools the patch tokens only; the CLS token is not attended.
            return self.attn_pool(tok[:, 1:] if self.tokenizer.cls is not None else tok)
        return tok[:, 0] if self.pool == "cls" else tok.mean(dim=1)

    def blocks(self):
        """Ordered trainable units for gradual / RGN fine-tuning."""
        return [self.tokenizer, *self.layers, self.norm, self.proj] + (
            [self.attn_pool] if self.attn_pool is not None else []
        )


# --------------------------------------------------------------------------- #
# Encoder dispatch
# --------------------------------------------------------------------------- #
def znorm_windows(x):
    """Normalises every window to zero mean / unit std as Tang does (population var, eps 1e-6)."""
    x = x - x.mean(dim=-1, keepdim=True)
    return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


# papagei / tang are PRESETS on the two trunks, not classes of their own:
# utils.ENCODER_PRESETS fills in their arch keys in assemble_cfg. The family
# decides which class is built and which decoder mirrors it.
ENCODER_FAMILY = {
    "resnet": "resnet",
    "resnet24": "resnet",
    "transformer": "transformer",
    "papagei": "resnet",
    "tang": "transformer",
}
ENCODER_TYPES = tuple(ENCODER_FAMILY)


def encoder_family(encoder_type):
    """Returns the family, 'resnet' or 'transformer', of any encoder_type (None -> 'resnet')."""
    enc = encoder_type or "resnet"
    if enc not in ENCODER_FAMILY:
        raise ValueError(f"encoder_type={enc!r} not in {ENCODER_TYPES}")
    return ENCODER_FAMILY[enc]


def build_encoder(arch):
    """One place that turns cfg['arch'] into an encoder.

    Both encoders expose the same contract (embed_dim attribute, (B,C,L)->(B,embed_dim) forward,
    blocks()), so nothing downstream branches on the choice.
    """
    enc = encoder_family(arch.get("encoder_type", "resnet"))

    common = dict(
        input_length=arch.get("input_length", 250),
        in_channels=arch.get("in_channels", 1),
        embed_dim=arch.get("embed_dim", 128),
        dropout=arch.get("encoder_dropout", 0.0),
    )

    if enc == "resnet":
        return ResNet1DEncoder(
            base_channels=arch.get("base_channels", 32),
            blocks_per_stage=arch.get("blocks_per_stage", 2),
            n_stages=arch.get("n_stages", 4),
            kernel_size=arch.get("kernel_size", 3),
            stem_kernel=arch.get("stem_kernel", 7),
            with_attn=arch.get("encoder_attn", False),
            papagei_style=arch.get("papagei_style", False),
            papagei_block_dropout=arch.get("papagei_block_dropout", None),
            papagei_halving=arch.get("papagei_halving", None),
            papagei_skip=arch.get("papagei_skip", None),
            papagei_preact0=arch.get("papagei_preact0", None),
            final_bn_relu=arch.get("final_bn_relu", False),
            conv_bias=arch.get("conv_bias", False),
            **common,
        )

    return Transformer1DEncoder(
        d_model=arch.get("d_model", 128),
        depth=arch.get("depth", 4),
        n_heads=arch.get("n_heads", 4),
        mlp_ratio=arch.get("mlp_ratio", 4.0),
        patch_size=arch.get("patch_size", 10),
        patch_stride=arch.get("patch_stride", None),
        attn_dropout=arch.get("attn_dropout", 0.1),
        pool=arch.get("transformer_pool", "cls"),
        pos=arch.get("pos_encoding", "sinusoidal"),
        stem_kernel=arch.get("stem_kernel", 7),
        tang_style=arch.get("tang_style", False),
        # a key present with value None (yaml null) means "default" too
        token_proj=arch.get("token_proj") is not False,
        norm_first=arch.get("norm_first") is not False,
        final_norm_affine=arch.get("final_norm_affine", None),
        tang_init=arch.get("tang_init", None),
        cls_token=arch.get("cls_token", None),
        window_znorm=bool(arch.get("window_znorm")),
        **common,
    )


class ResNet1DDecoder(nn.Module):
    """Mirror of the ResNet1D encoder: upsamples an embedding back to the input waveform length.

    Used only when 'recon' is in the loss mode.
    """

    def __init__(
        self, embed_dim, base_channels, n_stages, out_length, out_channels=1, kernel_size=3
    ):
        """Initialises the module; see the class docstring."""
        super().__init__()
        self.n_stages = n_stages
        # length at the encoder's bottleneck (after n_stages of /2 downsampling)
        self.bottleneck_len = math.ceil(out_length / (2**n_stages))
        # widest channel count = base_channels * 2**(n_stages-1), matching the
        # encoder's deepest stage
        self.start_ch = base_channels * (2 ** (n_stages - 1))

        # project the pooled embedding back to (start_ch, bottleneck_len)
        self.project = nn.Linear(embed_dim, self.start_ch * self.bottleneck_len)

        blocks, ch = [], self.start_ch
        for s in range(n_stages):
            out_ch = ch // 2 if s < n_stages - 1 else base_channels
            blocks += [
                nn.ConvTranspose1d(
                    ch,
                    out_ch,
                    kernel_size=kernel_size,
                    stride=2,
                    padding=kernel_size // 2,
                    output_padding=1,
                ),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
            ]
            ch = out_ch
        self.up = nn.Sequential(*blocks)
        self.head = nn.Conv1d(ch, out_channels, kernel_size=1)
        self.out_length = out_length

    def forward(self, z):
        x = self.project(z).view(z.size(0), self.start_ch, self.bottleneck_len)
        x = self.up(x)
        x = self.head(x)
        # guard against off-by-a-few from output_padding rounding
        if x.size(-1) != self.out_length:
            x = nn.functional.interpolate(
                x, size=self.out_length, mode="linear", align_corners=False
            )
        return x


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
class AttentionFusion(nn.Module):
    """G1's 'attention layer' in g(·,·) over the pair (z_e, z_b).

    Treats (z_e, z_b) as a length-2 sequence, scores each with a shared MLP,
    softmaxes across the two, and returns the weighted combination PLUS the
    plain difference. Keeping the difference term means attention fusion is a
    strict superset of subtraction fusion — the model can recover R1's
    behaviour by driving the gate to zero, which is what makes the G1-vs-R1
    comparison interpretable.
    """

    def __init__(self, d, attn_dim=128, keep_difference=True):
        """Initialises the module; see the class docstring."""
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(d, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
        self.keep_difference = keep_difference
        self.gate = nn.Parameter(torch.zeros(1))  # init at 0 → starts as pure subtraction

    def forward(self, z_e, z_b, return_weights=False):
        zs = torch.stack([z_e, z_b], dim=1)  # (B, 2, d)
        w = F.softmax(self.scorer(zs).squeeze(-1), dim=1)  # (B, 2)
        ctx = torch.bmm(w.unsqueeze(1), zs).squeeze(1)  # (B, d)
        dz = (z_e - z_b) + torch.sigmoid(self.gate) * ctx if self.keep_difference else ctx
        return (dz, w) if return_weights else dz


class Transformer1DDecoder(nn.Module):
    """Mirror of Transformer1DEncoder, built only when the recon term is active.

    Geometry is taken from the encoder instance rather than re-derived from
    cfg: n_tokens depends on patch_size, patch_stride AND input_length, and
    the encoder has already measured it. Recomputing invites the two to
    disagree the moment one of those is retuned.
    """

    def __init__(
        self, encoder, embed_dim, out_channels=1, depth=2, n_heads=4, mlp_ratio=4.0, dropout=0.0
    ):
        """Initialises the module; see the class docstring."""
        super().__init__()
        d = encoder.d_model
        self.n_tokens = encoder.n_tokens
        self.has_cls = encoder.tokenizer.cls is not None
        self.n_patches = self.n_tokens - (1 if self.has_cls else 0)
        self.out_length = encoder.input_length

        # embedding -> one token per patch position
        self.expand = nn.Linear(embed_dim, self.n_patches * d)
        self.pos = SinusoidalPositionalEncoding(d, max_len=self.n_patches)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=n_heads,
                    dim_feedforward=int(mlp_ratio * d),
                    dropout=dropout,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(d)

        # exact inverse of PatchTokenizer.proj
        self.unpatch = nn.ConvTranspose1d(
            d,
            out_channels,
            kernel_size=encoder.tokenizer.patch_size,
            stride=encoder.tokenizer.patch_stride,
        )

    def forward(self, z):  # (B, embed_dim) -> (B, C, L)
        h = self.expand(z).view(z.size(0), self.n_patches, -1)
        h = self.pos(h)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h).transpose(1, 2)  # (B, d, T)
        x = self.unpatch(h)
        if x.size(-1) != self.out_length:
            x = F.interpolate(x, size=self.out_length, mode="linear", align_corners=False)
        return x


# --------------------------------------------------------------------------- #
# Siamese model
# --------------------------------------------------------------------------- #
class ResNet1DSiamese(nn.Module):
    """R1: shared ResNet encoder, subtraction fusion, regression head, Huber only.

    R4 adds a decoder to reconstruct x_event from (Δz, z_b).

    Constructed from a nested cfg dict, mirroring rce_model.RCE:

        cfg["arch"] — architecture knobs (channels, depth, fusion, head, ...)
        cfg["loss"] — read ONLY for structure the model must match:
                        loss_mode  -> whether to build the decoder (R4)
                        bin_*      -> n_bins, if a class head is ever added
        cfg["data"] — target_cols -> n_outputs (so the head width follows the
                      run's actual targets rather than a hard-coded 2)

    All keys have defaults, so a partial cfg still builds.
    """

    SUPPORTED_FUSIONS = ("subtract", "attention", "concat", "cross_attention")

    # Fusions whose module has its own weights.
    LEARNED_FUSIONS = ("attention", "concat", "cross_attention")

    # Fusions that need the pre-pooled token sequences.
    TOKEN_FUSIONS = ("cross_attention",)

    def __init__(self, cfg=None, **overrides):
        """Builds the model from a nested cfg dict plus arch overrides; see the class docstring."""
        super().__init__()
        cfg = cfg or {}

        arch = {**cfg.get("arch", {}), **overrides}
        loss = cfg.get("loss", {})
        data = cfg.get("data", {})

        fusion = arch.get("fusion")
        # "u:<spec>" selects the compositional head input (UFusion, fusions.md).
        # Every legacy name keeps its own hard-coded branch untouched, so no
        # existing run changes meaning.
        # "u:"  -> project each term then concat (u is d * n_terms wide)
        # "ul:" -> concat the raw terms then ONE Linear (u stays d wide), the
        #          legacy `concat` algebra generalised to any term list.
        # "ur:" -> concat the raw terms, NO projection (u = sum of term widths).
        self.is_uspec = isinstance(fusion, str) and fusion.split(":")[0] in ("u", "ul", "ur")
        if not self.is_uspec and fusion not in self.SUPPORTED_FUSIONS:
            raise ValueError(
                f"fusion={fusion!r} not in {self.SUPPORTED_FUSIONS} " "and not a 'u:<spec>' string"
            )

        self.fusion = fusion

        # n_outputs from data.target_cols (arch.n_outputs overrides if present),
        # matching RCE so both models size their head the same way.
        target_cols = data.get("target_cols", ["delta_sbp", "delta_dbp"])
        n_outputs = arch.get("n_outputs", len(target_cols))

        # with_decoder is a STRUCTURAL consequence of the loss, not a free arch
        # knob: the decoder must exist iff the recon term is active. A staged
        # recipe's loss_mode is only its FIRST phase's, and a config can name
        # the recipe while loss_mode still says something else, so every phase
        # of the recipe is asked as well (losses.recipe_terms).
        mode_terms = recipe_terms(loss.get("loss_mode", ""), loss.get("staged"))
        with_decoder = "recon" in mode_terms

        self.encoder = build_encoder(arch)
        self.encoder_type = arch.get("encoder_type", "resnet")
        d = self.encoder.embed_dim

        # The two Siamese branches must be the SAME function. forward() encodes
        # them in one concatenated pass, which makes BatchNorm use a single set
        # of batch statistics for the pair; these two steps do the same for the
        # encoder's stochastic parts. nn.Dropout is swapped for a paired version
        # that reuses one mask across the pair, and attention-matrix dropout is
        # switched off because nn.MultiheadAttention takes it as a float inside
        # F.multi_head_attention_forward — there is no module to tie, and
        # leaving it on left Δz noise at 1.6x the signal. attn_dropout still
        # regularises the FFN, residual and tokenizer paths.
        pair_dropouts(self.encoder)
        n_mha = 0
        for mod in self.encoder.modules():
            if isinstance(mod, nn.MultiheadAttention) and mod.dropout:
                mod.dropout = 0.0
                n_mha += 1
        if n_mha:
            logging.info(
                "Siamese encoder: attention-matrix dropout disabled in "
                "%d MultiheadAttention module(s), and nn.Dropout masks "
                "shared across the pair, so both branches are one "
                "function.",
                n_mha,
            )

        # Token sequences (u: ctx terms, cross-attention) are always taken on
        # the PROJECTED path, so `none.avg` == z_e exactly.
        if fusion == "cross_attention":
            # xattn_heads / xattn_layers / xattn_dropout are read for the
            # archived pre-Sep presets (archive/advanced_legacy_presets.yaml legacy_arch_*);
            # nothing else sets them.
            self.fuser = CrossAttentionFusion(
                d,
                n_heads=get_or(arch, "xattn_heads", 4),
                n_layers=get_or(arch, "xattn_layers", 1),
                dropout=get_or(arch, "xattn_dropout", 0.0),
            )
            logging.info(
                "cross_attention: %d layer(s), %d heads -> Δz %d",
                self.fuser.n_layers,
                self.fuser.n_heads,
                self.fuser.out_dim,
            )
        elif fusion != "subtract":
            # u:/ul:/ur: specs, attention and concat share one builder with
            # the stage-2 input module below
            self.fuser = self._build_stage_fuser(fusion, arch, d)[0]
        # A "u:" fuser owns weights like any LEARNED_FUSIONS one; whether it
        # needs the token sequences is derived from its parsed terms, not from
        # membership of TOKEN_FUSIONS.
        self.fuser_learned = self.is_uspec or fusion in self.LEARNED_FUSIONS
        self.needs_tokens = (
            self.fuser.needs_tokens if self.is_uspec else fusion in self.TOKEN_FUSIONS
        )
        self.needs_sbp_b = self.is_uspec and self.fuser.needs_sbp_b
        self.needs_dbp_b = self.is_uspec and self.fuser.needs_dbp_b
        # Width of Δz (embed_dim; a learned fuser reports its own out_dim).
        # The head and recon_proj are sized from this.
        self.dz_dim = getattr(self.fuser, "out_dim", d) if self.fuser_learned else d

        # --- stage-2 input (fusions.md, "Per-stage inputs") -----------------
        # arch.stage2_fusion = what the regression head reads. Unset => `fusion`,
        # which is exactly the single-input model: no extra module, no new
        # state_dict key, the same RNG draws. A spec of its own gets a module
        # trained WITH THE HEAD in stage 2 (predictor_parameters), not with the
        # encoder in stage 1. The RnC term always ranks `fusion`'s output
        # (arch.stage1_fusion was removed on 2026-10-21: never set).
        s2 = arch.get("stage2_fusion") or fusion
        self.stage_fusion = {"fusion": fusion, "stage2": s2}
        self._rnc_key = "fusion"
        self._head_key = "fusion" if s2 == fusion else "stage2"
        self.extra_fusers = None
        self.head_in_dim = self.dz_dim
        if self._head_key == "stage2":
            self.extra_fusers = nn.ModuleDict()
            mod, self.head_in_dim, needs_tok, needs_sbp, needs_dbp = self._build_stage_fuser(
                s2, arch, d
            )
            if mod is not None:
                self.extra_fusers["stage2"] = mod
            self.needs_tokens = self.needs_tokens or needs_tok
            self.needs_sbp_b = self.needs_sbp_b or needs_sbp
            self.needs_dbp_b = self.needs_dbp_b or needs_dbp
            logging.info(
                "[inputs] RnC ranks %r (%d-d, trained in stage 1) | head reads "
                "%r (%d-d, trained in stage 2 with the head)",
                fusion,
                self.dz_dim,
                s2,
                self.head_in_dim,
            )
        self.rnc_in_dim = self.dz_dim

        self.head = build_head(
            arch.get("head_type", "fc"),
            self.head_in_dim,
            n_outputs=n_outputs,
            fc_hidden=arch.get("fc_hidden", 64),
            dropout=arch.get("dropout", 0.2),
            moe_experts=arch.get("moe_experts", 3),
        )
        self.embed_dim = d
        self.n_outputs = n_outputs

        # pool_in_head: Tang trains its attention pool with the head (a new
        # module in the supervised LoRA stage), not with the frozen encoder.
        # The pool then stays trainable wherever the encoder is frozen (lp,
        # stage 2, LoRA/adapters) and is still trained with the encoder in
        # stage 1, where the objective needs a pooled embedding.
        self.pool_in_head = bool(arch.get("pool_in_head", False))
        if self.pool_in_head and getattr(self.encoder, "attn_pool", None) is None:
            raise ValueError(
                "pool_in_head needs encoder_type tang/transformer "
                "with transformer_pool attention"
            )

        # --- anchor offset (data.anchor_mode="anchor") ----------------------
        # forward adds the anchor's own Δ, so a loaded checkpoint returns the
        # prediction rather than a residual. Buffers registered ONLY in this
        # mode: always registering them would add state_dict keys and break the
        # strict loads that restore an in-run snapshot.
        self.anchor_offset = data.get("anchor_mode", "reference") == "anchor"
        if self.anchor_offset:
            self.register_buffer("target_mean", torch.zeros(n_outputs))
            self.register_buffer("target_std", torch.ones(n_outputs))

        # R4 — reconstruct x_event from (Δz, z_b). Built iff the recon term is
        # active; geometry is taken from the encoder's measured bottleneck, not
        # recomputed, so it stays correct when n_stages or input_length change.
        self.with_decoder = with_decoder
        if with_decoder:
            # cat([dz, z_b]) — dz_dim + d, which is 2*d only while the fuser
            # leaves Δz at embed_dim.
            self.recon_proj = nn.Linear(self.dz_dim + d, d)
            # --recon_baseline: ALSO reconstruct the baseline waveform, from z_b
            # alone, through the SAME decoder. Without it nothing forces z_b to
            # stay informative -- the decoder may reconstruct x_event from dz and
            # ignore z_b, while dz = z_e - z_b quietly loses meaning. Sharing the
            # decoder keeps capacity identical to the single-target arm, so the
            # flag isolates the second target rather than added parameters.
            # Off by default: no extra module, no new state_dict key, so every
            # existing checkpoint and saved run is unaffected.
            self.recon_baseline = bool(arch.get("recon_baseline", False))
            if self.recon_baseline:
                # BOTH waveforms decode from dz ALONE: dz has to carry the event
                # and the baseline, instead of the decoder being handed z_b. Two
                # projections into the same decoder, so the capacity matches the
                # single-target arm apart from one Linear.
                self.recon_proj = nn.Linear(self.dz_dim, d)
                self.recon_proj_b = nn.Linear(self.dz_dim, d)
            if encoder_family(self.encoder_type) == "transformer":
                self.decoder = Transformer1DDecoder(
                    self.encoder,
                    embed_dim=d,
                    out_channels=arch.get("in_channels", 1),
                    depth=2,
                    n_heads=arch.get("n_heads", 4),
                    mlp_ratio=arch.get("mlp_ratio", 4.0),
                    dropout=arch.get("attn_dropout", 0.0),
                )
            else:
                self.decoder = ResNet1DDecoder(
                    embed_dim=d,
                    base_channels=arch.get("base_channels", 32),
                    n_stages=arch.get("n_stages", 4),
                    out_length=arch.get("input_length", 250),
                    out_channels=arch.get("in_channels", 1),
                    kernel_size=arch.get("kernel_size", 3),
                )

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def _n_tokens(self):
        """Token-sequence length L (ResNet: measured bottleneck length; transformer: patch count).

        Needed to size a '.flat' term.
        """
        n = getattr(self.encoder, "out_length", None)
        return int(n if n is not None else self.encoder.n_tokens)

    def _build_stage_fuser(self, spec, arch, d):
        """Input module for a fusion spec (the main `fusion` or stage2_fusion).

        cross_attention is the main fusion only (built in __init__); per
        stage, token attention is available as a u: `xattn.*` term.

        Returns:
            A tuple (module or None, out_dim, needs_tokens, needs_sbp_b, needs_dbp_b).
        """
        kind = spec.split(":")[0] if isinstance(spec, str) else None
        if kind in ("u", "ul", "ur"):
            uspec = spec.partition(":")[2]
            mod = UFusion(
                uspec,
                d,
                token_channels=d,
                n_heads=get_or(arch, "xattn_heads", 4),
                proj_mode={"u": "cat", "ul": "on_cat", "ur": "raw"}[kind],
                n_tokens=self._n_tokens(),
            )
            logging.info(
                "UFusion: spec=%r terms=%d proj=%s -> u %d",
                uspec,
                len(mod.terms),
                mod.proj_mode,
                mod.out_dim,
            )
            return mod, mod.out_dim, mod.needs_tokens, mod.needs_sbp_b, mod.needs_dbp_b
        if spec == "subtract":
            return None, d, False, False, False
        if spec == "concat":
            return nn.Linear(2 * d, d), d, False, False, False
        if spec == "attention":
            return (
                AttentionFusion(d, attn_dim=arch.get("attn_dim", 128)),
                d,
                False,
                False,
                False,
            )
        raise ValueError(
            f"fusion {spec!r}: expected subtract, concat, attention or a "
            "u:/ul:/ur: spec (cross_attention is only available as the main "
            "--fusion; per stage use a u: spec with an xattn term)"
        )

    @staticmethod
    def _apply_fusion(spec, mod, z_e, z_b, tok_e, tok_b, sbp_b, dbp_b=None):
        """Run one fusion spec through its module (None for subtract)."""
        if spec == "subtract":
            return z_e - z_b
        if spec == "attention":
            return mod(z_e, z_b)
        if spec == "concat":
            return mod(torch.cat([z_e, z_b], dim=-1))
        if spec == "cross_attention":
            if tok_e is None or tok_b is None:
                raise RuntimeError(
                    "fusion='cross_attention' needs the token sequences; call "
                    "the encoder with return_tokens='proj'."
                )
            return mod(tok_e, tok_b, z_e, z_b)
        return mod(tok_e, tok_b, z_e, z_b, sbp_b, dbp_b)  # u: / ul: / ur:

    def _stage_input(self, key, dz, z_e, z_b, tok_e, tok_b, sbp_b, dbp_b=None):
        """Output of input module `key` ('fusion' | 'stage2')."""
        if key == "fusion":
            return dz
        spec = self.stage_fusion[key]
        mod = None if spec == "subtract" else self.extra_fusers[key]
        return self._apply_fusion(spec, mod, z_e, z_b, tok_e, tok_b, sbp_b, dbp_b)

    def fuse(self, z_e, z_b, tok_e=None, tok_b=None, sbp_b=None, dbp_b=None):
        """Combine the event and baseline embeddings with the configured fusion."""
        return self._apply_fusion(
            self.fusion,
            self.fuser if self.fuser_learned else None,
            z_e,
            z_b,
            tok_e,
            tok_b,
            sbp_b,
            dbp_b,
        )

    def set_sbp_b_stats(self, mean, std):
        """Forward the train split's baseline-SBP stats to UFusion.

        A no-op for every fusion whose spec does not name 'sbp_b'.
        """
        if self.is_uspec:
            self.fuser.set_sbp_stats(mean, std)
        for mod in (self.extra_fusers.values() if self.extra_fusers is not None else ()):
            if isinstance(mod, UFusion):
                mod.set_sbp_stats(mean, std)

    def set_dbp_b_stats(self, mean: float, std: float) -> None:
        """Forward the train split's baseline-DBP stats to UFusion.

        Same as set_sbp_b_stats, for the 'dbp_b' term.
        """
        if self.is_uspec:
            self.fuser.set_dbp_stats(mean, std)
        for mod in (self.extra_fusers.values() if self.extra_fusers is not None else ()):
            if isinstance(mod, UFusion):
                mod.set_dbp_stats(mean, std)

    def set_target_stats(self, mean, std):
        """Fill the standardisation buffers y_anchor is converted with.

        Mirrors RCELoss.set_target_stats; a no-op outside anchor mode.
        """
        if self.anchor_offset:
            self.target_mean.copy_(mean.detach().to(self.target_mean.device))
            self.target_std.copy_(std.detach().to(self.target_std.device))

    def forward(
        self,
        x_event,
        x_baseline,
        y_anchor=None,
        sbp_b=None,
        return_features=False,
        return_recon=False,
        dbp_b=None,
    ):
        # ONE pass over both branches, then split. Encoding them separately made
        # the branches different functions during training: BatchNorm normalised
        # each branch by its own batch statistics (median 11% of ||Δz|| on a
        # real batch, and a row paired with itself stopped giving Δz = 0), and
        # the running statistics advanced twice per step. Concatenating gives
        # the pair one set of statistics; PairedDropout does the same for the
        # dropout masks.
        n_batch = x_event.size(0)
        x = torch.cat([x_event, x_baseline], dim=0)
        tok_e = tok_b = None
        if self.needs_tokens:
            # The pooled vector is derived from the (projected) tokens rather
            # than recomputed, so the difference term and the attention
            # context see exactly the same features.
            tok = self.encoder(x, return_tokens="proj")
            z_e = self.encoder.pool_tokens(tok[:n_batch])
            z_b = self.encoder.pool_tokens(tok[n_batch:])
            tok_e, tok_b = tok[:n_batch], tok[n_batch:]
        else:
            z = self.encoder(x)
            z_e, z_b = z[:n_batch], z[n_batch:]
        dz = self.fuse(z_e, z_b, tok_e, tok_b, sbp_b, dbp_b)
        dz_head = self._stage_input(self._head_key, dz, z_e, z_b, tok_e, tok_b, sbp_b, dbp_b)
        y = self.head(dz_head)

        if self.anchor_offset:
            # Raise rather than silently return a residual: a run that meant to
            # be calibrated would otherwise look like a bad one.
            if y_anchor is None:
                raise ValueError(
                    "anchor_mode='anchor' needs y_anchor; pass the anchor's own "
                    "target (delta_collate puts it in meta['y_anchor'])"
                )
            y = y + (y_anchor - self.target_mean) / self.target_std

        if not (return_features or return_recon):
            return y

        out = {"pred": y, "dz": dz, "z_event": z_e, "z_baseline": z_b}
        # What the ranking term contrasts: Δz itself (no projection head, no
        # normalisation, as in the Rank-N-Contrast reference).
        if self._head_key != "fusion":
            out["dz_head"] = dz_head
        out["z_rnc"] = dz
        if return_recon and self.with_decoder:
            if getattr(self, "recon_baseline", False):
                out["x_hat"] = self.decoder(self.recon_proj(dz))
                out["x_hat_b"] = self.decoder(self.recon_proj_b(dz))
            else:
                out["x_hat"] = self.decoder(self.recon_proj(torch.cat([dz, z_b], -1)))
        return out

    # ------------------------------------------------------------------ #
    def head_parameters(self):
        """Everything above the shared encoder — trainable during linear probing."""
        ps = list(self.head.parameters())
        if self.fuser_learned:
            ps += list(self.fuser.parameters())
        if self.extra_fusers is not None:
            ps += list(self.extra_fusers.parameters())
        return ps + self.pool_head_parameters()

    def pool_head_parameters(self):
        """The encoder's attention pool when arch.pool_in_head, else []."""
        if not getattr(self, "pool_in_head", False):
            return []
        return list(self.encoder.attn_pool.parameters())

    def stage2_extra_parameters(self):
        """Encoder-group parameters that still train once the encoder is frozen.

        Currently the attention pool (pool_in_head).
        """
        return self.pool_head_parameters()

    def _release_pool(self):
        for p in self.pool_head_parameters():
            p.requires_grad = True

    def _release_stage2_extras(self):
        for p in self.stage2_extra_parameters():
            p.requires_grad = True

    def _encoder_group(self, include_fuser=True):
        """The modules that jointly produce Δz."""
        mods = [self.encoder]
        if include_fuser and self.fuser_learned:
            mods.append(self.fuser)
        return mods

    def encoder_parameters(self, include_fuser=True, include_decoder=True):
        """Returns everything trained in STAGE 1 of a staged recipe.

        That is the Δz group (_encoder_group) plus, when the recipe's phase-1
        objective contains a reconstruction term (R6_stage), the decoder.
        Without the decoder the recon loss is evaluated through a frozen random
        one: the term barely moves, the encoder gets almost no reconstruction
        gradient, and the recipe quietly collapses to the RnC-only one.
        """
        ps = [p for m in self._encoder_group(include_fuser) for p in m.parameters()]
        if include_decoder and self.with_decoder:
            ps += list(self.decoder.parameters())
            ps += list(self.recon_proj.parameters())
        return ps

    def train(self, mode=True):
        """Puts fully-frozen submodules in EVAL mode even when the model is put in train mode.

        This is not a cosmetic detail. requires_grad=False stops gradients but
        does NOT stop BatchNorm from updating its running statistics, and the
        conv stem of both encoders has BatchNorm. Without this override the
        'frozen' encoder of a staged stage 2 (or of any lp/head transfer run)
        keeps re-estimating its normalisation from the new batches, so the
        representation the predictor is probing drifts at eval time — the run
        stops being a probe of a FIXED representation, which is the one thing
        the staged recipe is supposed to guarantee. Dropout is silenced for the
        same reason: a frozen trunk should be a deterministic feature map.

        The test is per-module and reads requires_grad, so partial unfreezing
        works correctly: lp_gradual_ft flips individual blocks back on, and
        those blocks return to train mode at the next model.train() call while
        the still-frozen ones stay in eval.
        """
        super().train(mode)
        if not mode:
            return self

        def _eval_if_frozen(mod):
            ps = list(mod.parameters())
            if ps and not any(p.requires_grad for p in ps):
                mod.eval()  # whole subtree, so nested Dropout is off too
                return
            for child in mod.children():
                _eval_if_frozen(child)

        for mod in self._encoder_group():
            _eval_if_frozen(mod)
        return self

    def freeze_encoder(self, freeze=True, include_fuser=True):
        """Stage 2 freezes everything that produced Δz.

        The fuser is included by default: with fusion='attention'/'concat' it is part of the map
        that makes Δz, so leaving it trainable would mean the representation keeps moving during the
        'frozen encoder' stage and the staged recipe stops being the staged recipe.

        Freezing also DROPS the .grad buffers. requires_grad=False only stops
        new gradients from accumulating; the tensors left over from stage 1 stay
        attached, and any optimizer that later sees those parameters (a transfer
        run reloading the checkpoint with ft_mode='full', say) would apply a
        stale stage-1 gradient on its very first step.
        """
        for mod in self._encoder_group(include_fuser):
            for p in mod.parameters():
                p.requires_grad = not freeze
                if freeze:
                    p.grad = None
        if freeze:
            self._release_stage2_extras()
        self._encoder_frozen = bool(freeze)
        # Apply the eval/train consequence immediately, not only at the next
        # model.train() call.
        self.train(self.training)
        return self

    def predictor_parameters(self):
        """Returns stage 2's trainable set.

        The regression head, plus the stage-2 input module when
        arch.stage2_fusion names one of its own.
        """
        ps = list(self.head.parameters())
        if self.extra_fusers is not None and "stage2" in self.extra_fusers:
            ps += list(self.extra_fusers["stage2"].parameters())
        return ps

    def backbone_blocks(self):
        """The encoder's ordered trainable units (see ResNet1DEncoder.blocks)."""
        return self.encoder.blocks()

    def freeze_backbone(self, freeze=True):
        """Freeze the shared encoder only (lp / head transfer modes).

        Sets the same eval-mode flag as freeze_encoder, so a linear probe really does probe a fixed
        feature map rather than one whose BatchNorm statistics keep tracking the target cohort.
        """
        for p in self.encoder.parameters():
            p.requires_grad = not freeze
            if freeze:
                p.grad = None
        if freeze:
            self._release_pool()
        self._encoder_frozen = bool(freeze)
        self.train(self.training)
        return self


# The class is no longer ResNet-specific — the encoder is chosen by
# cfg['arch']['encoder_type']. `SiameseRegressor` is the name to use in new
# code; the old name stays as an alias so every existing import keeps working.
SiameseRegressor = ResNet1DSiamese


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters of `model`."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _smoke_test():
    """Shape smoke test over every fusion and head (no data needed)."""
    # shape smoke test: python training/networks.py (no data)
    n_batch, length = 8, 250
    xe, xb = torch.randn(n_batch, 1, length), torch.randn(n_batch, 1, length)
    for fusion in ResNet1DSiamese.SUPPORTED_FUSIONS + ("u:z_e+z_b", "ur:diff.flat"):
        for head in ("fc", "moe"):
            cfg = {
                "arch": {"fusion": fusion, "head_type": head},
                "data": {"target_cols": ["delta_sbp", "delta_dbp"]},
            }
            m = ResNet1DSiamese(cfg)
            y = m(xe, xb)
            print(f"{fusion:12s} {head:4s} -> {tuple(y.shape)}  " f"{count_parameters(m):,} params")
    # R6: decoder switched on by the staged recipe, the same signal build_loss reads
    m6 = ResNet1DSiamese(
        {"arch": {"fusion": "concat"}, "loss": {"loss_mode": "rnc_recon", "staged": "R6_stage"}}
    )
    o = m6(xe, xb, return_features=True, return_recon=True)
    print("R6 recon:", tuple(o["x_hat"].shape), "dz:", tuple(o["dz"].shape))
    # single-channel target -> head sized to 1
    m1 = ResNet1DSiamese({"arch": {"fusion": "subtract"}, "data": {"target_cols": ["delta_sbp"]}})
    print("1-output head:", m1(xe, xb).shape[-1])
    # stage-2 head input of its own
    ms = ResNet1DSiamese({"arch": {"fusion": "concat", "stage2_fusion": "u:z_e"}})
    o = ms(xe, xb, return_features=True)
    print("stage2_fusion u:z_e -> head", tuple(o["dz_head"].shape), "rnc", tuple(o["z_rnc"].shape))
    # transformer encoder, both pooling modes
    for pool in ("cls", "mean"):
        cfg = {
            "arch": {
                "encoder_type": "transformer",
                "fusion": "subtract",
                "d_model": 96,
                "depth": 3,
                "n_heads": 4,
                "patch_size": 10,
                "patch_stride": 5,
                "transformer_pool": pool,
            }
        }
        mt = ResNet1DSiamese(cfg)
        o = mt(xe, xb, return_features=True)
        print(
            f"transformer {pool:4s} -> pred {tuple(o['pred'].shape)} "
            f"dz {tuple(o['dz'].shape)}  {count_parameters(mt):,} params | tokens="
            f"{mt.encoder.n_tokens}"
        )


if __name__ == "__main__":
    _smoke_test()
