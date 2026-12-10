"""The one place an optim cfg becomes a torch optimizer.

optim.optimizer picks the family for every phase. optim.stage1_optimizer /
optim.stage2_optimizer override it for the two phases of a staged recipe, the
same way stage1_lr / stage2_lr override lr. The per-stage override exists
because the Rank-N-Contrast reference trains stage 1 with SGD at lr ~0.5 --
two orders above AdamW's range -- while the frozen-encoder probe is fine on
AdamW; a single global switch would force both phases onto one lr scale.

weight_decay does NOT mean the same thing across families: AdamW decays the
weights decoupled from the gradient step, SGD adds it to the gradient (L2).
The same number is a different regularisation strength under each.

Lives in its own module because train.py imports surgical.py, so a factory in
train.py could not be shared with the RGN optimizer without an import cycle.
"""

from __future__ import annotations

import logging

import torch

from rce.utils import get_or as _get

OPTIMIZERS = ("adamw", "sgd")


def optimizer_kind(o, stage=None):
    """Returns 'adamw' or 'sgd' for this phase.

    `stage` is 'stage1' / 'stage2' or None.
    """
    o = o or {}
    kind = _get(o, f"{stage}_optimizer", None) if stage else None
    kind = str(kind or _get(o, "optimizer", "adamw")).lower()
    if kind not in OPTIMIZERS:
        raise ValueError(f"optim.optimizer={kind!r}; expected one of {OPTIMIZERS}")
    return kind


def make_optimizer(params, o, lr, weight_decay, stage=None):
    """Builds the optimizer for `params` (a list of tensors or param groups).

    Extra keys in the groups (e.g. `_base_lr`, read by the warmup) are kept by
    every torch optimizer, so callers pass the same groups for either family.
    The adamw branch is exactly the call every site made before this existed.
    """
    o = o or {}
    tag = f" ({stage})" if stage else ""
    # Logged because run.log otherwise shows only the lr, so there is no
    # way to tell afterwards which family a phase actually trained with.
    if optimizer_kind(o, stage) == "sgd":
        momentum = float(_get(o, "momentum", 0.9))
        nesterov = bool(_get(o, "nesterov", False))
        logging.info(
            "[optim] SGD%s | lr=%s wd=%s (L2) momentum=%s nesterov=%s",
            tag,
            lr,
            weight_decay,
            momentum,
            nesterov,
        )
        return torch.optim.SGD(
            params, lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov
        )
    logging.info("[optim] AdamW%s | lr=%s wd=%s (decoupled)", tag, lr, weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
