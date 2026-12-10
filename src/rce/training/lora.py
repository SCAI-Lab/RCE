"""LoRA (Low-Rank Adaptation, Hu et al., ICLR 2022) for RCE transfer.

Ported from the sibling models: CNN_BiLSTM/training/lora.py supplies the module
shape (wrap an existing layer, freeze its base, zero-init B so the branch starts
as the identity) and Tang_10s_Baseline/models/Transformer_block_LoRA.py supplies
the transformer targeting (attention projections + both MLP linears).

    effective_W = W_frozen + (alpha/r) * B @ A

What gets wrapped, per encoder_type:

  'resnet'       conv1, conv2 and the 1x1 skip (when the block has one) of every
                 ResBlock1d, plus the Linear in encoder.proj. Neither reference
                 model LoRA-wraps a convolution -- CNN_BiLSTM reserves LoRA for
                 its one big Linear and uses Houlsby adapters on its conv stack
                 -- so LoRAConv1d below is new. It follows the standard
                 LoRA-for-conv convention: decompose the CHANNEL dimensions via
                 two 1x1 convolutions and leave the spatial kernel alone. A
                 rank-r branch over a k-wide kernel would be a different (much
                 larger) object and is not what LoRA means.

  'transformer'  target='linears' (default): linear1 and linear2 of each
                 nn.TransformerEncoderLayer (Tang's w_1/w_2 layers). Attention
                 is left alone in this mode: nn.MultiheadAttention FUSES Q, K
                 and V into one in_proj_weight tensor (no query_layer/
                 value_layer module to wrap), and it consumes out_proj.weight as
                 a raw tensor rather than calling out_proj as a module, so
                 wrapping out_proj would be a silent no-op.
                 target='qv': low-rank deltas on the Q and V row-slices of the
                 fused in_proj_weight, plus linear1/linear2. It costs PyTorch's
                 fused attention kernel, since the adapted weight has to go
                 through the explicit F.multi_head_attention_forward call.
                 target='qv_only': Q and V only -- what Tang's LoRA model
                 (models/Transformer_LoRA.py, commit f21908f) actually adapts:
                 its LoRA block builds the MLP from the plain feed-forward, so
                 w_1/w_2 carry no branch. encoder.proj is not wrapped either.

  Injecting into a transformer encoder also disables PyTorch's sparsity fast
  path process-wide (torch.backends.mha.set_fastpath_enabled(False)). That path
  reads in_proj_weight/linear1.weight/... straight off the modules and runs a
  fused kernel, which would skip every LoRA branch -- and it only triggers in
  eval under no_grad, so the damage would show up as eval numbers that silently
  disagree with training. Adapters do not need this: their forward hooks already
  disqualify the fast path.

At init B is zero -> every LoRA branch is the identity -> training starts from
the pretrained model's exact behaviour and only departs as B learns.

Wrapping RENAMES state_dict entries (`conv1.weight` -> `conv1.base.weight`, plus
new `conv1.A` / `conv1.B`). THIS MEANS: load the pretrained checkpoint BEFORE
calling inject_lora. Same rule as inject_adapters.

BatchNorm: unlike adapters (which live in a sibling ModuleDict), LoRA puts
trainable parameters INSIDE each residual block. ResNet1DSiamese.train() decides
eval-vs-train per module by asking whether any parameter requires grad, so a
LoRA-wrapped block looks trainable and its BatchNorm would resume updating
running statistics on the target cohort. freeze_for_lora_training therefore pins
BatchNorm to eval explicitly -- that is load-bearing here, not a precaution.

USAGE
-----
    from .lora import inject_lora, freeze_for_lora_training

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)   # BEFORE injection
    inject_lora(model, r=8, alpha=16.0)                       # mutates in place
    trainable = freeze_for_lora_training(model, train_head=True)
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-4)
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rce.training.adapters import encoder_blocks, freeze_for_training
from rce.training.networks import pair_dropouts

LORA_TARGETS = ("linears", "qv", "qv_only")


# --------------------------------------------------------------------------- #
# LoRA modules
# --------------------------------------------------------------------------- #
class LoRALinear(nn.Module):
    """Low-rank adaptation wrapper around an nn.Linear.

        y = base(x) + (alpha/r) * dropout(x) @ A^T @ B^T

    A is Kaiming-initialized, B is zero-initialized so the branch starts as the
    identity and only departs from the base as training progresses.
    """

    def __init__(self, base: nn.Linear, r=8, alpha=16.0, dropout=0.0):
        """Initializes the module; see the class docstring."""
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRALinear: r must be > 0, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        # A / B are the paper's names and the checkpoint keys of every finished
        # LoRA run, so they stay.  pylint: disable=invalid-name
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + self.scale * (self.drop(x) @ self.A.T @ self.B.T)


class LoRAConv1d(nn.Module):
    """Low-rank adaptation wrapper around an nn.Conv1d.

        y = base(x) + (alpha/r) * up(down(dropout(x)))

    `down` is a 1x1 convolution C_in -> r, `up` a 1x1 convolution r -> C_out, so
    only the channel mixing is adapted and the base kernel's receptive field is
    left exactly as pretrained. `up` is zero-initialized, so the branch starts
    as the identity.

    `down` carries the base convolution's stride: with stride 2 the base output
    is half-length, and a stride-1 branch would produce a tensor that cannot be
    added to it. Padding stays 0 because a 1x1 kernel needs none.
    """

    def __init__(self, base: nn.Conv1d, r=8, alpha=16.0, dropout=0.0):
        """Initializes the module; see the class docstring."""
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRAConv1d: r must be > 0, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.down = nn.Conv1d(base.in_channels, r, kernel_size=1, stride=base.stride, bias=False)
        self.up = nn.Conv1d(r, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(self.drop(x)))


class LoRAMultiheadAttention(nn.Module):
    """Q/V low-rank adaptation of an nn.MultiheadAttention with FUSED in_proj.

    in_proj_weight is a single (3*d, d) tensor holding Q, K and V stacked in
    that order. Tang adapts Q and V only, so this adds B_q @ A_q to the first d
    rows and B_v @ A_v to the last d rows, then runs attention with the adapted
    weight. Both B matrices are zero-initialized, so the wrapper starts out
    numerically identical to the module it wraps.

    Cost: this goes through the explicit F.multi_head_attention_forward path
    rather than PyTorch's fused kernel. Use target='linears' if that matters
    more than matching Tang's exact targets.
    """

    def __init__(self, base: nn.MultiheadAttention, r=8, alpha=16.0, dropout=0.0):
        """Initializes the module; see the class docstring."""
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRAMultiheadAttention: r must be > 0, got {r}")
        if not base._qkv_same_embed_dim:
            raise ValueError(
                "LoRAMultiheadAttention: only the fused, "
                "same-embed-dim in_proj layout is supported."
            )
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        d = base.embed_dim
        # checkpoint keys, see LoRALinear.  pylint: disable=invalid-name
        self.A_q = nn.Parameter(torch.empty(r, d))
        self.B_q = nn.Parameter(torch.zeros(d, r))
        self.A_v = nn.Parameter(torch.empty(r, d))
        self.B_v = nn.Parameter(torch.zeros(d, r))
        nn.init.kaiming_uniform_(self.A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.A_v, a=math.sqrt(5))

        self.embed_dim = d
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    # nn.TransformerEncoderLayer.forward probes these on self_attn before it
    # decides which path to take; delegate so the wrapper is a drop-in.
    @property
    def batch_first(self):
        return self.base.batch_first

    @property
    def in_proj_bias(self):
        return self.base.in_proj_bias

    @property
    def _qkv_same_embed_dim(self):
        return self.base._qkv_same_embed_dim  # pylint: disable=protected-access  # torch flag

    @property
    def num_heads(self):
        return self.base.num_heads

    @property
    def out_proj(self):
        return self.base.out_proj

    def _adapted_in_proj(self):
        # Dropout lands on the low-rank factor, not the input: the input never
        # becomes reachable here because the projection happens inside
        # F.multi_head_attention_forward. So lora_dropout acts as weight dropout
        # on this path, unlike the activation dropout of the other wrappers.
        delta_q = self.scale * (self.B_q @ self.drop(self.A_q))
        delta_v = self.scale * (self.B_v @ self.drop(self.A_v))
        zeros_k = torch.zeros_like(delta_q)
        return self.base.in_proj_weight + torch.cat([delta_q, zeros_k, delta_v], 0)

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        base = self.base
        if base.batch_first:
            query, key, value = (x.transpose(1, 0) for x in (query, key, value))

        out, weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            base.embed_dim,
            base.num_heads,
            self._adapted_in_proj(),
            base.in_proj_bias,
            base.bias_k,
            base.bias_v,
            base.add_zero_attn,
            base.dropout,
            base.out_proj.weight,
            base.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )

        if base.batch_first:
            out = out.transpose(1, 0)
        return out, weights


# --------------------------------------------------------------------------- #
# Injection / removal
# --------------------------------------------------------------------------- #
def _wrap(parent, attr, r, alpha, dropout):
    """Swap parent.attr for the LoRA wrapper matching its type.

    Returns the wrapper, or None when the attribute is not an adaptable layer (e.g. the nn.Identity
    skip of a ResBlock1d that changes neither shape nor stride).
    """
    mod = getattr(parent, attr, None)
    if isinstance(mod, nn.Conv1d):
        wrapped = LoRAConv1d(mod, r=r, alpha=alpha, dropout=dropout)
    elif isinstance(mod, nn.Linear):
        wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=dropout)
    elif isinstance(mod, nn.MultiheadAttention):
        wrapped = LoRAMultiheadAttention(mod, r=r, alpha=alpha, dropout=dropout)
    else:
        return None

    ref = next(mod.parameters(), None)
    if ref is not None:
        wrapped.to(device=ref.device, dtype=ref.dtype)
    setattr(parent, attr, wrapped)
    return wrapped


def inject_lora(model, r=8, alpha=16.0, dropout=0.0, target="linears"):
    """Wrap the encoder's adaptable layers with LoRA branches, in place.

    `target` only affects the transformer encoder (see the module docstring):
    'linears' wraps out_proj/linear1/linear2, 'qv' wraps the fused in_proj's Q
    and V slices. The resnet encoder ignores it — its blocks are convolutional.

    Returns an nn.ModuleDict of the wrappers for logging/inspection; the
    wrappers themselves live in the encoder, so they are already part of
    state_dict() and parameters().
    """
    if target not in LORA_TARGETS:
        raise ValueError(f"inject_lora: target={target!r} not in {LORA_TARGETS}")
    if has_lora(model):
        raise RuntimeError(
            "inject_lora: encoder already has LoRA. " "Call remove_lora(model) first."
        )

    kind, blocks = encoder_blocks(model)
    wrappers = nn.ModuleDict()

    for idx, block in enumerate(blocks):
        if kind == "conv":
            attrs = [(block, a) for a in ("conv1", "conv2", "skip")]
        elif target == "linears":
            attrs = [(block, "linear1"), (block, "linear2")]
        elif target == "qv_only":
            # What Tang's released LoRA model actually adapts: its LoRA block
            # builds the MLP from the plain PositionwiseFeedForward, so only Q
            # and V carry branches (8 blocks x 2 x r(512+512) = 131,072 at r=8).
            attrs = [(block, "self_attn")]
        else:
            # Tang adapts Q, V AND both MLP linears; only the Q/V half needs
            # the fused-in_proj wrapper.
            attrs = [(block, "self_attn"), (block, "linear1"), (block, "linear2")]

        for parent, attr in attrs:
            w = _wrap(parent, attr, r, alpha, dropout)
            if w is not None:
                wrappers[f"block_{idx:02d}_{attr}"] = w

    # encoder.proj is the Linear that actually produces the embedding Δz is
    # built from; leaving it out would mean adapting everything except the
    # readout. Sequential, so index rather than attribute name.
    proj = model.encoder.proj if target != "qv_only" else []
    for i, sub in enumerate(proj):
        if isinstance(sub, nn.Linear):
            w = _wrap(proj, str(i), r, alpha, dropout)
            if w is not None:
                wrappers[f"proj_{i}"] = w

    if kind == "seq":
        # See the module docstring: the fused encoder-layer kernel reads raw
        # weights and would skip every branch injected above.
        torch.backends.mha.set_fastpath_enabled(False)
        logging.info(
            "inject_lora: disabled torch's MHA fast path so the LoRA "
            "branches are not bypassed at eval time."
        )

    # LoRALinear/LoRAConv1d drop the ACTIVATION, inside the encoder, so their
    # mask must be shared across the Siamese pair the way the trunk's is —
    # injection happens long after ResNet1DSiamese.__init__ paired those. Zero-
    # init `B`/`up` hides this at init; it only shows once the branch has
    # trained (dropout=0.05: |Δz| = 1.8e-1 for a row paired with itself, which
    # must be exactly 0). LoRAMultiheadAttention is deliberately EXCLUDED: it
    # drops the low-rank factor A_q/A_v, which has no batch dimension, so it is
    # already the same for both branches, and pairing would tie the mask across
    # the rank dimension instead.
    for w in wrappers.values():
        if isinstance(w, (LoRALinear, LoRAConv1d)):
            pair_dropouts(w)

    model.encoder.lora_wrappers = wrappers
    n_lora = sum(p.numel() for p in wrappers.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logging.info(
        "inject_lora: %d %s layer(s) wrapped, %s LoRA params "
        "(%.2f%% of %s total) | r=%d alpha=%.1f dropout=%.2f target=%s",
        len(wrappers),
        kind,
        f"{n_lora:,}",
        100.0 * n_lora / max(total, 1),
        f"{total:,}",
        r,
        alpha,
        dropout,
        target,
    )
    return wrappers


def remove_lora(model):
    """Undo inject_lora: restore every wrapped module's .base in place."""
    enc = getattr(model, "encoder", None)
    if enc is None:
        return

    # Drop the registry first: it holds the same wrapper objects as the module
    # tree, so unwrapping with it still attached would rewrite its entries too.
    if hasattr(enc, "_lora"):
        del enc.lora_wrappers

    def _unwrap(mod):
        for name, child in list(mod.named_children()):
            if isinstance(child, (LoRALinear, LoRAConv1d, LoRAMultiheadAttention)):
                setattr(mod, name, child.base)
            else:
                _unwrap(child)

    _unwrap(enc)


def has_lora(model):
    """True when `model.encoder` carries injected LoRA modules."""
    enc = getattr(model, "encoder", None)
    if enc is None:
        return False
    return any(
        isinstance(m, (LoRALinear, LoRAConv1d, LoRAMultiheadAttention)) for m in enc.modules()
    )


def lora_parameters(model):
    """The injected low-rank parameters — everything the wrappers added, and nothing they wrap.

    Excluding by base-parameter identity keeps this correct for all three wrapper types without
    enumerating their internals.
    """
    ps = []
    for m in model.encoder.modules():
        if isinstance(m, (LoRALinear, LoRAConv1d, LoRAMultiheadAttention)):
            base_ids = {id(p) for p in m.base.parameters()}
            ps += [p for p in m.parameters() if id(p) not in base_ids]
    if not ps:
        raise RuntimeError("lora_parameters: no LoRA layers injected.")
    return ps


# --------------------------------------------------------------------------- #
# Freezing
# --------------------------------------------------------------------------- #
def freeze_for_lora_training(model, train_head=True, train_bn_stats=False):
    """Freeze the trunk; train the LoRA branches (+ optionally the head).

    See the module docstring on why BatchNorm pinning is mandatory rather than
    optional on this path.
    """
    if not has_lora(model):
        raise RuntimeError(
            "freeze_for_lora_training: no LoRA layers found. " "Call inject_lora(model) first."
        )
    return freeze_for_training(model, "lora", lora_parameters(model), train_head, train_bn_stats)
