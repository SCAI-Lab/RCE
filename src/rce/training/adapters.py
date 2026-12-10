"""Bottleneck adapters (Houlsby et al., ICML 2019) for RCE transfer.

Ported from the sibling models: PaPaGei/finetuning/adapters.py (ResNet1D
backbone, the direct architectural analog) and CNN_BiLSTM/training/adapters.py
(the SeqAdapter for (B, T, D) activations).

Design:
    - encoder_type='resnet':      ConvAdapter1D after each ResBlock1d in
                                  encoder.stages, on (B, C, T) feature maps.
    - encoder_type='transformer': SeqAdapter after each TransformerEncoderLayer
                                  in encoder.layers, on (B, T, d_model).
    - The regression head trains alongside; everything else is frozen.

Placement is applied via forward hooks -- the encoder is not subclassed, its
state dict names don't change, and removing adapters restores it exactly. The
adapter modules are registered under `model.encoder.adapters` (an nn.ModuleDict)
so they show up in state_dict(), parameters(), and are saved/loaded with the
checkpoint transparently.

At init, up-projection weights are zeroed -> each adapter is the identity
function -> training starts from the pretrained model's exact behaviour and only
departs as the adapters learn to correct it.

The Siamese encoder is SHARED between the event and baseline branches, so one
set of adapters is injected and both branches see it -- which is what we want:
an adapter that behaved differently per branch would break the property that Δz
is a difference of two comparable embeddings.

Backward pass: only adapters (and optionally the head) receive gradients; the
whole pretrained trunk is frozen, including BatchNorm in eval mode to prevent
running-stat drift on the new cohort (toggle with train_bn_stats).

USAGE
-----
    from .adapters import inject_adapters, freeze_for_adapter_training

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)   # BEFORE injection
    inject_adapters(model, bottleneck=32)                     # mutates in place
    trainable = freeze_for_adapter_training(model, train_head=True)
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-4)
"""

from __future__ import annotations

import logging

import torch.nn as nn

from rce.training.networks import pair_dropouts


# --------------------------------------------------------------------------- #
# Adapter modules
# --------------------------------------------------------------------------- #
class ConvAdapter1D(nn.Module):
    """Bottleneck adapter for (B, C, T) feature maps.

    Uses 1x1 Conv1d for the down/up projections (equivalent to a Linear on the channel dim,
    but channel-first native).

        y = x + up(drop(act(down(x))))

    Up-projection is zero-initialized so the adapter starts as the identity.
    """

    def __init__(self, channels: int, bottleneck: int, dropout: float = 0.0):
        """Initializes the module; see the class docstring."""
        super().__init__()
        self.down = nn.Conv1d(channels, bottleneck, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.up = nn.Conv1d(bottleneck, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.drop(self.act(self.down(x))))


class SeqAdapter(nn.Module):
    """Bottleneck adapter for (B, T, D) sequences. Uses Linear projections.

        y = x + up(drop(act(down(x))))

    Up-projection is zero-initialized so the adapter starts as the identity.
    """

    def __init__(self, dim: int, bottleneck: int, dropout: float = 0.0):
        """Initializes the module; see the class docstring."""
        super().__init__()
        self.down = nn.Linear(dim, bottleneck, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.up = nn.Linear(bottleneck, dim, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.drop(self.act(self.down(x))))


# --------------------------------------------------------------------------- #
# Encoder walker
# --------------------------------------------------------------------------- #
def encoder_blocks(model):
    """The per-block adaptation targets, shallow -> deep, with the shape kind.

    Returns (kind, [block, ...]) where kind is 'conv' for the ResNet trunk's
    ResBlock1d list (flattened across stages, so `last_n_blocks` counts blocks
    rather than stages) or 'seq' for the transformer's encoder layers.

    Deliberately NOT encoder.blocks(): that protocol returns stage-level
    Sequentials plus the stem and proj, which is the right granularity for
    gradual unfreezing but too coarse for adapter placement.
    """
    enc = model.encoder
    if hasattr(enc, "stages"):
        return "conv", [blk for stage in enc.stages for blk in stage]
    if hasattr(enc, "layers"):
        return "seq", list(enc.layers)
    raise RuntimeError(
        "inject_adapters: could not locate a block list on the encoder "
        f"({type(enc).__name__}); expected `stages` (resnet) or `layers` "
        "(transformer)."
    )


def _find_last_conv1d(module):
    """Returns the LAST Conv1d in a residual block.

    In ResBlock1d, conv2.out_channels is the block's output width, which is what the adapter
    must match. Sizing off conv1 would be wrong for any block that changes channel count.
    """
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv1d):
            last = m
    return last


# --------------------------------------------------------------------------- #
# Injection / removal
# --------------------------------------------------------------------------- #
def inject_adapters(model, bottleneck=32, last_n_blocks=None, dropout=0.0):
    """Attaches an adapter after each targeted encoder block via forward hooks.

    Args:
        model: The Siamese model whose `model.encoder` receives the adapters.
        bottleneck (int): Adapter hidden width. 32 is a reasonable default; 8-16 for tiny
            target sets, 64 if the domain shift is severe.
        last_n_blocks (int or None): Inject only into the last N blocks. None = all blocks.
        dropout (float): Dropout inside the adapter bottleneck. 0 for small runs, up to 0.1
            if you see overfitting.

    Returns:
        The nn.ModuleDict of adapters (also reachable as model.encoder.adapters).
    """
    enc = model.encoder
    if hasattr(enc, "adapters") and len(enc.adapters) > 0:
        raise RuntimeError(
            "inject_adapters: encoder already has adapters. " "Call remove_adapters(model) first."
        )

    kind, blocks = encoder_blocks(model)
    if last_n_blocks is None or last_n_blocks >= len(blocks):
        targets = list(enumerate(blocks))
    else:
        offset = len(blocks) - last_n_blocks
        targets = [(offset + i, b) for i, b in enumerate(blocks[offset:])]

    adapters = nn.ModuleDict()
    hooks = []
    n_adapter = 0

    for idx, block in targets:
        if kind == "conv":
            conv = _find_last_conv1d(block)
            if conv is None:
                logging.warning("inject_adapters: block %d has no Conv1d, skip.", idx)
                continue
            ad = ConvAdapter1D(conv.out_channels, bottleneck, dropout=dropout)
        else:
            ad = SeqAdapter(model.encoder.d_model, bottleneck, dropout=dropout)
        adapters[f"block_{idx:02d}"] = ad
        hooks.append(block.register_forward_hook(_make_residual_hook(ad)))
        n_adapter += sum(p.numel() for p in ad.parameters())

    enc.adapters = adapters
    enc.adapter_hooks = hooks

    # These run INSIDE the encoder, so their dropout is drawn per branch unless
    # it is paired — and injection happens long after ResNet1DSiamese.__init__
    # did the same to the trunk. Zero-init `up` hides this at init; it only
    # shows once the adapter has trained (dropout=0.1: |Δz| = 7.5e-2 for a row
    # paired with itself, which must be exactly 0).
    pair_dropouts(enc.adapters)

    ref = next(enc.parameters(), None)
    if ref is not None:
        enc.adapters.to(device=ref.device, dtype=ref.dtype)

    total = sum(p.numel() for p in model.parameters())
    logging.info(
        "inject_adapters: %d %s block(s) adapted, %s adapter params "
        "(%.2f%% of %s total) | bottleneck=%d dropout=%.2f",
        len(adapters),
        kind,
        f"{n_adapter:,}",
        100.0 * n_adapter / max(total, 1),
        f"{total:,}",
        bottleneck,
        dropout,
    )
    return adapters


def remove_adapters(model):
    """Undo inject_adapters: unregister hooks and delete the ModuleDict."""
    enc = getattr(model, "encoder", None)
    if enc is None:
        return
    for h in getattr(enc, "adapter_hooks", []):
        h.remove()
    enc.__dict__.pop("adapter_hooks", None)
    if hasattr(enc, "adapters"):
        del enc.adapters


def has_adapters(model):
    """True when `model.encoder` carries injected bottleneck adapters."""
    enc = getattr(model, "encoder", None)
    return enc is not None and hasattr(enc, "adapters") and len(enc.adapters) > 0


def adapter_parameters(model):
    """The injected adapter parameters — the optimizer's low-LR-free group."""
    if not has_adapters(model):
        raise RuntimeError("adapter_parameters: no adapters injected.")
    return list(model.encoder.adapters.parameters())


# --------------------------------------------------------------------------- #
# Freezing
# --------------------------------------------------------------------------- #
def freeze_for_training(model, what, params, train_head=True, train_bn_stats=False):
    """Freezes the trunk and makes `params` (the adapters or the LoRA branches) trainable.

    The head is trainable too when train_head.

    train_bn_stats=False (default) also forces every BatchNorm1d into eval mode
    and replaces its .train() with a no-op, so downstream model.train() calls
    don't reactivate running-stat updates on the new cohort. Set True if the
    target's PPG distribution is far enough from pretraining that stale BN stats
    hurt more than running-stat noise.

    Returns:
        The list of parameters that have requires_grad=True after freezing.
    """
    for p in model.parameters():
        p.requires_grad = False
    n_new = 0
    for p in params:
        p.requires_grad = True
        n_new += p.numel()
    n_head = 0
    if train_head:
        for p in model.head_parameters():
            p.requires_grad = True
            n_head += p.numel()
    if not train_bn_stats:
        pin_batchnorm_eval(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    logging.info(
        "freeze_for_%s_training: %s_params=%s head_params=%s "
        "| train_bn_stats=%s | %d trainable tensors",
        what,
        what,
        f"{n_new:,}",
        f"{n_head:,}",
        train_bn_stats,
        len(trainable),
    )
    return trainable


def freeze_for_adapter_training(model, train_head=True, train_bn_stats=False):
    """Freeze the trunk; train adapters (+ optionally the head)."""
    if not has_adapters(model):
        raise RuntimeError(
            "freeze_for_adapter_training: no adapters found. " "Call inject_adapters(model) first."
        )
    return freeze_for_training(
        model, "adapter", model.encoder.adapters.parameters(), train_head, train_bn_stats
    )


# --------------------------------------------------------------------------- #
# Internals (shared with lora.py)
# --------------------------------------------------------------------------- #
def _make_residual_hook(adapter):
    """Hook for modules whose forward returns a single Tensor.

    Both ResBlock1d and nn.TransformerEncoderLayer do, so no tuple unwrapping is needed here.
    """

    def hook(unused_mod, unused_inp, out):
        return adapter(out)

    return hook


def _make_noop_train(module):
    """Replacement `.train()` that keeps the module in eval mode."""

    def train(unused_mode=True):
        return module

    return train


def pin_batchnorm_eval(model):
    """Put every BatchNorm1d in eval mode permanently.

    requires_grad=False stops gradients but NOT running-stat updates, and the
    ResNet trunk is BatchNorm-heavy. Without this a 'frozen' trunk keeps
    re-estimating its normalisation from the target batches, so the features the
    adapters/head are fitting drift underneath them.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()
            m.train = _make_noop_train(m)
            n += 1
    return n
