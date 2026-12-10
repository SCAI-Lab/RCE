"""train_resnet.py — training for RCE-BP R1–R4.

Refactored to take a nested `cfg` dict everywhere in place of `argparse.Namespace`.

Layout of cfg used here:
    cfg["data"]     — target_cols, exclude_baseline_rows
    cfg["split"]    — n_min_subj_loso, n_min_subj_holdout, n_kfold
    cfg["arch"]     — model knobs (consumed by ResNet1DSiamese via cfg)
    cfg["loss"]     — loss_mode, huber_beta, lambdas, tau, bin_*, rank_channel,
                      dist_* (also consumed by the model to size the class head)
    cfg["optim"]    — epochs, patience, batch_size, lr, ft_lr,
                      lp_epochs, block_chunk, gradual_*, weight_decay, grad_clip,
                      warmup_epochs, scheduler, lr_factor, lr_patience
    cfg["runtime"]  — num_workers, seed, min_per_dataset, diagnose_rgn
    cfg["rgn"]      — rgn_n_batches, rgn_bn_lr_scale, rgn_head_lr_scale

Same public API as before — top-level functions now take `cfg` first.

Note: build_model passes `cfg` straight to ResNet1DSiamese; ResNet1DSiamese
must accept a cfg dict (mirror the pattern used in rce_model.RCE).
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rce.training.adapters import (
    adapter_parameters,
    freeze_for_adapter_training,
    has_adapters,
    inject_adapters,
    remove_adapters,
)

# dataset_new's versions are a strict superset: unpack_delta_batch is identical
# and delta_collate only adds meta["sbp_b"] / meta["dbp_b"] / meta["y_anchor"] for dataset_new's
# longer sample tuple (the archived pre-September loader emitted a plain
# 6-tuple and collated exactly as before).
from rce.training.dataset_new import delta_collate, unpack_delta_batch  # noqa: F401
from rce.training.lora import (
    freeze_for_lora_training,
    has_lora,
    inject_lora,
    lora_parameters,
    remove_lora,
)
from rce.training.losses import (
    REGRESSION_TERMS,
    STAGED_LOSS_MODES,
    STRATA_EDGES,
    STRATA_NAMES,
    RCELoss,
    lds_weight_table,
    make_delta_bin_edges,
    terms_of,
)
from rce.training.networks import ResNet1DSiamese, count_parameters
from rce.training.optimizers import make_optimizer
from rce.training.stratification import SubjectIIDBatchSampler, kfold_subject_folds
from rce.training.surgical import diagnose_rgn, run_auto_rgn_ft
from rce.utils import get_or, sec

# Transfer modes that ADD parameters to a frozen trunk rather than choosing a
# subset of existing ones to train.
PEFT_MODES = ("adapter", "lora")


# Small cfg accessors; utils.sec / utils.get_or are the shared ones.
_sec = sec


def _g(cfg, section, key, default=None):
    return sec(cfg, section).get(key, default)


def _cpu_state(model):
    """A detached CPU copy of the state dict (one copy per tensor)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def best_resume_stem(ckpt_stem: str) -> str:
    """Stem of the best-epoch resume checkpoint of a phase ("last_rnc" -> "best_resume_rnc").

    Args:
        ckpt_stem: stem of the phase's per-epoch resume checkpoint ("last" or "last_<phase>").
    """
    return "best_resume" + ckpt_stem[len("last") :]


def latest_best_resume(out_dir: Path) -> dict | None:
    """The newest best_resume*.pt in out_dir, i.e. the final phase's, or None when there is none.

    Phases run one after another, so the final phase writes its best-epoch checkpoint last.

    Args:
        out_dir: the run's output directory (train_loop's live_dir).
    """
    files = sorted(Path(out_dir).glob("best_resume*.pt"), key=lambda f: f.stat().st_mtime)
    if not files:
        return None
    return torch.load(files[-1], map_location="cpu", weights_only=False)


def protocol_for(cfg: dict, n_subj: int) -> str:
    """Returns 'loso', 'kfold' or 'holdout' for a cohort with n_subj subjects.

    The thresholds are split.n_min_subj_loso / n_min_subj_holdout. Shared by train(),
    main.run_transfer and scripts/export_rce_rows.py.
    """
    sp = sec(cfg, "split")
    if n_subj < sp.get("n_min_subj_loso", 10):
        return "loso"
    if n_subj < sp.get("n_min_subj_holdout", 25):
        return "kfold"
    return "holdout"


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def apply_baseline_exclusion(cfg, base, train_rows, val_rows, test_rows):
    """cfg["data"]["exclude_baseline_rows"].

        none   keep them everywhere (default)
        train  drop from TRAIN only  <- the usual choice
        all    drop from train, val and test

    A baseline template paired with itself gives x_event == x_baseline, so
    Delta z is identically zero under subtraction fusion and the target is ~0
    by construction. As a training sample it is free loss reduction that
    teaches nothing.

    'train' is recommended over 'all' because dropping them from test changes
    what is being measured: those rows are real samples at the mode of the
    target distribution, so removing them inflates every metric by deleting
    the easiest cases and the numbers stop being comparable across runs.
    """
    mode = _g(cfg, "data", "exclude_baseline_rows", "none")
    if mode in (None, False, "none"):
        return train_rows, val_rows, test_rows
    if mode is True:
        mode = "train"
    if mode not in ("train", "all"):
        raise ValueError(
            f'cfg["data"]["exclude_baseline_rows"]={mode!r}; ' "expected one of none/train/all"
        )

    idx = getattr(base, "_baseline_index", None)
    if not idx:
        logging.info("[exclude_baseline] no baseline index; nothing to drop")
        return train_rows, val_rows, test_rows
    base_rows = np.fromiter((int(r) for r in idx.values()), dtype=np.int64, count=len(idx))

    def drop(rows, split):
        rows = np.asarray(rows)
        if rows.size == 0:
            return rows
        m = np.isin(rows.astype(np.int64), base_rows)
        n = int(m.sum())
        if n:
            logging.info(
                "[exclude_baseline] %-5s: dropped %d baseline rows " "(%.2f%%), %d remain",
                split,
                n,
                100.0 * n / max(1, len(rows)),
                len(rows) - n,
            )
        return rows[~m]

    train_rows = drop(train_rows, "train")
    if mode == "all":
        val_rows, test_rows = drop(val_rows, "val"), drop(test_rows, "test")
        logging.warning(
            "[exclude_baseline] mode='all' also removes these rows "
            "from val/test. Metrics are then computed on a test "
            "set with the easiest samples deleted and are NOT "
            "comparable to a mode='none' or 'train' run."
        )
    return train_rows, val_rows, test_rows


def _eval_loader(ds, bs, pin, workers=0):
    """Sequential loader: predictions align with rows for the report."""
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin,
        collate_fn=delta_collate,
        drop_last=False,
    )


def _train_loader(cfg, train_ds, bs, nw, pin, min_per_dataset, seed):
    """(train loader, sampler).

    One segment per subject per batch (SubjectIIDBatchSampler), unless data.train_sampler ==
    "shuffle": a plain shuffled loader, which main.py sets for a cohort with FEWER SUBJECTS THAN THE
    BATCH SIZE (a subject-IID batch is impossible there; those runs are saved as <mode>_non_iid).
    drop_last, like the sampler's n // bs batches, so no batch of one reaches BatchNorm. Default:
    subject_iid.
    """
    kw = {}
    if nw > 0:
        # persistent_workers keeps the workers (and their memory maps) alive
        # across epochs. Without it they are forked and torn down every epoch,
        # and each fork re-opens the dataset on the network filesystem.
        kw.update(persistent_workers=True, prefetch_factor=4)
    if _g(cfg, "data", "train_sampler", "subject_iid") == "shuffle":
        logging.info(
            "[loaders] train: plain shuffled loader (non-IID), bs %d, " "%d rows", bs, len(train_ds)
        )
        return (
            DataLoader(
                train_ds,
                batch_size=bs,
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
                drop_last=True,
                num_workers=nw,
                pin_memory=pin,
                collate_fn=delta_collate,
                **kw,
            ),
            None,
        )
    sampler = SubjectIIDBatchSampler(
        train_ds, batch_size=bs, min_per_dataset=min_per_dataset, seed=seed
    )
    return (
        DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=nw,
            pin_memory=pin,
            collate_fn=delta_collate,
            **kw,
        ),
        sampler,
    )


def _make_loaders(cfg, train_ds, val_ds, bs, device):
    """Builds the train / val / train_eval loaders and the subject sampler at batch size `bs`.

    Val runs once per epoch: a couple of workers hide its collate cost without competing
    with the train loader; train_eval runs once after training.
    """
    r = sec(cfg, "runtime")
    nw = get_or(r, "num_workers", 0)
    seed = get_or(r, "seed", 42)
    pin = device.type == "cuda"
    nw_val = min(2, nw)
    train_loader, sampler = _train_loader(
        cfg, train_ds, bs, nw, pin, r.get("min_per_dataset", None), seed
    )
    val_kw = {"persistent_workers": True, "prefetch_factor": 2} if nw_val > 0 else {}
    return {
        "train": train_loader,
        "val": DataLoader(
            val_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=nw_val,
            pin_memory=pin,
            collate_fn=delta_collate,
            drop_last=False,
            **val_kw,
        ),
        "train_eval": _eval_loader(train_ds, bs, pin, nw_val),
        "sampler": sampler,
    }


def build_loaders(cfg, base, train_rows, val_rows, test_rows, device):
    """Builds the train / val / test / train_eval loaders and the split datasets.

    Train uses SubjectIIDBatchSampler (one segment per subject per batch,
    dataset-proportional). Val/test/train_eval stay shuffle=False so
    predictions align with rows for the report.
    """
    o, r = sec(cfg, "optim"), sec(cfg, "runtime")
    bs = get_or(o, "batch_size", 128)
    nw = get_or(r, "num_workers", 0)
    seed = get_or(r, "seed", 42)
    pin = device.type == "cuda"

    test_ds = base.subset(test_rows)
    train_ds = base.subset(train_rows)
    # Val rows arrive grouped by subject, so a sequential loader put a median of
    # ONE subject in a 128-sample batch and the RnC/Dist val terms were measured
    # on that. Permuted ONCE with the run seed, not shuffle=True: the order must
    # be identical every epoch or the val loss would jitter on batch composition.
    val_rows = np.random.default_rng(seed).permutation(np.asarray(val_rows))
    val_ds = base.subset(val_rows)

    out = _make_loaders(cfg, train_ds, val_ds, bs, device)
    logging.info(
        "[loaders] workers | train=%d (persistent) val=%d test=%d " "train_eval=%d",
        nw,
        min(2, nw),
        min(2, nw),
        min(2, nw),
    )
    out.update(
        {
            "test": _eval_loader(test_ds, bs, pin, min(2, nw)),
            "datasets": {"train": train_ds, "val": val_ds, "test": test_ds},
        }
    )
    return out


def rebuild_loaders_for_batch_size(cfg, loaders, bs, device):
    """The same splits, re-batched at `bs`. Used by optim.stage_batch_size.

    Only how rows are GROUPED into batches changes: the splits, the row order
    inside them and the sampler seed are untouched. That is why this takes the
    dataset objects from loaders["datasets"] rather than re-subsetting: the
    val rows were permuted ONCE with the run seed in build_loaders, and
    re-deriving them here would draw a different permutation, which would make
    the two phases' val losses incomparable (and, for a ranking loss measured
    on batch composition, incomparable in a way that looks like a real effect).

    `test` and `datasets` are passed through: test is only ever scored under
    the final phase's objective, after training, on the base-batch-size loader.
    Returns a NEW dict, so the caller's `loaders` still holds the base-batch
    loaders that post-training evaluation uses.
    """
    out = dict(loaders)
    out.update(
        _make_loaders(cfg, loaders["datasets"]["train"], loaders["datasets"]["val"], bs, device)
    )
    return out


# --------------------------------------------------------------------------- #
# Target standardization + baseline statistics
# --------------------------------------------------------------------------- #
def _targets_of(x):
    """`x` may be a dataset or an already gathered (N, k) target array."""
    return x.targets() if hasattr(x, "targets") else np.asarray(x)


def compute_target_stats(train_ds, device):
    """Per-target mean and std of the training set as tensors on `device` (std clamped)."""
    t = _targets_of(train_ds)
    mean = torch.tensor(t.mean(0), dtype=torch.float32, device=device)
    std = torch.tensor(t.std(0), dtype=torch.float32, device=device).clamp(min=1e-6)
    return mean, std


def _reference_bp(meta: dict, device) -> torch.Tensor:
    """Returns the (B, 2) baseline-window [SBP, DBP] of a batch, for --target abs.

    Args:
        meta: The batch meta dict of delta_collate.
        device: Device the result is moved to.

    Returns:
        The baseline window's own [SBP, DBP] per row, in mmHg.

    Raises:
        ValueError: The batch carries no baseline BP (a loader other than the 10 s one).
    """
    if "sbp_b" not in meta or "dbp_b" not in meta:
        raise ValueError(
            "--target abs needs each row's baseline [SBP, DBP] in the batch "
            "(meta['sbp_b'] / meta['dbp_b']), which only the 10 s loader provides"
        )
    return torch.stack([meta["sbp_b"], meta["dbp_b"]], dim=1).to(device, non_blocking=True)


# --------------------------------------------------------------------------- #
# Epoch
# --------------------------------------------------------------------------- #
_N_OUT = [2]  # set by build_model; only affects the shape of NaN placeholders


def _batch_dbg(inputs, target):
    """Compact description of a batch, for the nan-guard message."""

    def d(t):
        t = t.detach()
        return (
            f"shape={tuple(t.shape)} finite={bool(torch.isfinite(t).all())} "
            f"min={t.min().item():.4g} max={t.max().item():.4g}"
        )

    parts = [f"in{i}[{d(x)}]" for i, x in enumerate(inputs)]
    parts.append(f"target[{d(target)}]")
    return " ".join(parts)


# The two augmented views, shared by RnC at rnc_views>=2 and by SICL.
#
# THREE TRANSFORMS, and amplitude scaling is deliberately NOT one of them
# (2026-09-19). The templates are z-normalised per subject, so a global gain is
# largely undone by that normalisation, and what survives rescales the pulse
# height — which is part of what carries dSBP rather than a nuisance.
#
#   1. end crop + re-pad   the store is EDGE-padded, not zero-padded: each 500
#                          sample template holds ~126 leading and ~127 trailing
#                          copies of its first/last real value. Cropping k real
#                          samples off the end and extending the trailing edge
#                          pad by k keeps the length at 500 and the leading pad
#                          untouched, so the model sees the same segment ending
#                          a few samples earlier.
#   2. baseline wander     a low-frequency drift (0.5-2 cycles per window,
#                          random phase), the dominant real-world PPG artefact.
#   3. jitter              Gaussian noise, from SICL's augmentation config.
#
# ORDER IS LOAD-BEARING. The crop locates the padding by its constant tail, and
# both wander and jitter destroy that constant, so the crop must run first.
# Each transform draws its own Bernoulli(p) per sample, as torchvision's
# RandomApply does in the SICL reference.
def _view_augment(x, jitter_sigma, wander_sigma, crop_max, p):
    """(B, C, L) -> one augmented view."""
    b, c, length = x.shape
    dev = x.device
    out = x

    if crop_max > 0:
        # trailing run of the repeated edge value, per row
        eq = (out == out[..., -1:]).to(out.dtype)
        tail = torch.flip(eq, dims=[-1]).cumprod(-1).sum(-1)  # (B, C)
        k = torch.randint(1, int(crop_max) + 1, (b, 1), device=dev).to(out.dtype)
        k = k * (torch.rand(b, 1, device=dev) < p).to(out.dtype)
        new_end = (length - tail - k).clamp(min=1.0)  # (B, C)
        idx = torch.arange(length, device=dev).view(1, 1, length)
        # clamping the gather index at new_end-1 IS the re-pad: every position
        # at or past the new end reads the new last real sample.
        src = torch.minimum(idx, (new_end - 1).unsqueeze(-1)).long()
        out = torch.gather(out, -1, src.expand(b, c, length))

    if wander_sigma > 0:
        t = torch.linspace(0.0, 1.0, length, device=dev).view(1, 1, length)
        f = 0.5 + 1.5 * torch.rand(b, 1, 1, device=dev)  # cycles per window
        ph = 2 * math.pi * torch.rand(b, 1, 1, device=dev)
        amp = torch.randn(b, 1, 1, device=dev) * wander_sigma
        keep = (torch.rand(b, 1, 1, device=dev) < p).to(out.dtype)
        out = out + keep * amp * torch.sin(2 * math.pi * f * t + ph)

    if jitter_sigma > 0:
        keep = (torch.rand(b, 1, 1, device=dev) < p).to(out.dtype)
        out = out + keep * torch.randn_like(out) * jitter_sigma
    return out


def run_epoch(
    model,
    loader,
    device,
    loss_fn,
    target_mean,
    target_std,
    unpack_fn,
    optimizer=None,
    keep_preds=True,
    desc="",
    grad_clip=None,
):
    """One pass over `loader`: training when `optimizer` is given, evaluation otherwise.

    Returns the epoch metrics (losses, MAE per target, strata diagnostics).
    """
    is_train = optimizer is not None
    model.train(is_train)
    # RankSim is a train-only regulariser (see RCELoss.forward); every
    # other term ignores this flag.
    loss_fn.train(is_train)

    n_skipped = 0
    tot_loss, n = 0.0, 0
    parts_sum = {}
    preds, targets, uids, subjs, dsets = [], [], [], [], []
    # --log_strata_losses: per-term sums and counts per |dSBP| stratum, kept
    # on the device (no per-batch sync) and normalised once after the loop.
    strata_sum, strata_n = {}, None
    strata_edges = torch.tensor(STRATA_EDGES, device=device)
    absolute_target = getattr(loss_fn, "absolute_target", False)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc=desc, leave=False, disable=not desc):
            inputs, target, meta = unpack_fn(batch, device)
            # --target abs: every loss term sees the row's own [SBP, DBP] (delta + the
            # baseline window's BP). `target` stays delta, so the strata, the stored
            # targets and the stored predictions (reference BP subtracted again below)
            # are on the delta scale and comparable with a delta run.
            reference_bp = _reference_bp(meta, device) if absolute_target else None
            loss_target = target if reference_bp is None else target + reference_bp
            target_z = (loss_target - target_mean) / target_std

            # anchor_mode="anchor" only: the model adds it as a standardised
            # offset. None everywhere else, so the model ignores it.
            y_anchor = (
                meta["y_anchor"].to(device, non_blocking=True) if "y_anchor" in meta else None
            )
            # Only UFusion's 'sbp_b' / 'dbp_b' terms read these; every other
            # fusion ignores them, so they are passed unconditionally.
            sbp_b = meta["sbp_b"].to(device, non_blocking=True) if "sbp_b" in meta else None
            dbp_b = meta["dbp_b"].to(device, non_blocking=True) if "dbp_b" in meta else None

            recon_in = inputs  # what the recon term reconstructs
            if loss_fn.needs_recon and getattr(loss_fn, "needs_views", False):
                # Recon + RnC with TWO views, SELF-RECONSTRUCTION. The plain
                # needs_recon branch below never builds views, so rnc_views>=2
                # with reconstruction used to die on a missing 'z_views' (both
                # A147_R6_2v and the older paper_cosine R6c_both_2view). Both
                # views are augmented; the decoder reconstructs VIEW 1's OWN
                # augmented input, and only view 1 pays for a decoder pass.
                # NOTE: the 1-view recon arms reconstruct the CLEAN input, so this
                # changes the recon target as well as the view count. Denoising
                # (reconstruct the clean input from an augmented view) is the
                # variant that keeps the target identical - not implemented yet.
                aug = (
                    loss_fn.view_jitter_sigma,
                    loss_fn.view_wander_sigma,
                    loss_fn.view_crop_max,
                    loss_fn.view_aug_p,
                )
                v_in = [tuple(_view_augment(t, *aug) for t in inputs) for _ in range(2)]
                views = [
                    model(
                        *vi,
                        y_anchor=y_anchor,
                        sbp_b=sbp_b,
                        dbp_b=dbp_b,
                        return_features=True,
                        return_recon=(k == 0),
                    )
                    for k, vi in enumerate(v_in)
                ]
                out = views[0]
                out["z_views"] = torch.stack([v["z_rnc"] for v in views], dim=1)  # (B, 2, D)
                out["subject"] = meta["subject_id"].to(device, non_blocking=True)
                recon_in = v_in[0]
            elif loss_fn.needs_recon:
                out = model(
                    *inputs,
                    y_anchor=y_anchor,
                    sbp_b=sbp_b,
                    dbp_b=dbp_b,
                    return_features=True,
                    return_recon=True,
                )
            elif getattr(loss_fn, "needs_views", False):
                # SICL, and RnC at rnc_views>=2. Two independently augmented views of the SAME pair;
                # the loss contrasts them and splits negatives by subject. The
                # reported pred/dz come from view 1, so everything logged
                # downstream keeps its meaning. Costs a second encoder pass,
                # which is why this branch is gated on the loss asking for it.
                aug = (
                    loss_fn.view_jitter_sigma,
                    loss_fn.view_wander_sigma,
                    loss_fn.view_crop_max,
                    loss_fn.view_aug_p,
                )
                views = [
                    model(
                        *(_view_augment(t, *aug) for t in inputs),
                        y_anchor=y_anchor,
                        sbp_b=sbp_b,
                        dbp_b=dbp_b,
                        return_features=True,
                    )
                    for _ in range(2)
                ]
                out = views[0]
                out["z_views"] = torch.stack([v["z_rnc"] for v in views], dim=1)  # (B, 2, D)
                out["subject"] = meta["subject_id"].to(device, non_blocking=True)
            elif loss_fn.needs_features:
                out = model(
                    *inputs, y_anchor=y_anchor, sbp_b=sbp_b, dbp_b=dbp_b, return_features=True
                )
            else:
                out = model(*inputs, y_anchor=y_anchor, sbp_b=sbp_b, dbp_b=dbp_b)

            loss, parts = loss_fn(
                out,
                target_z,
                x_event=recon_in[0] if loss_fn.needs_recon else None,
                x_baseline=recon_in[1] if loss_fn.needs_recon else None,
            )

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # NaN guard. clip_grad_norm_ does NOT stop a non-finite
                # gradient: total_norm becomes NaN and every parameter is then
                # scaled by it, so ONE bad batch silently kills the model and
                # every later epoch reports nan. Catch the first occurrence and
                # say which stage produced it rather than training on garbage.
                # Clipping a non-finite norm turns one overflowing batch into
                # permanently NaN weights (clip_coef = max_norm/(inf+1e-6) and
                # 0 * inf = NaN), so the norm is measured first and the step is
                # skipped when it is not finite. get_total_norm +
                # clip_grads_with_norm_ is exactly what clip_grad_norm_ does
                # internally, and ONE host sync covers both checks.
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                gn = torch.nn.utils.get_total_norm(grads)
                loss_ok, gn_ok = torch.isfinite(
                    torch.stack([loss.detach(), gn.to(loss.device)])
                ).tolist()
                if not loss_ok:
                    raise RuntimeError(
                        f"[nan-guard] non-finite LOSS before step: "
                        f"{loss.item()} | parts="
                        f"{ {k: float(v) for k, v in parts.items()} } "
                        f"| {_batch_dbg(inputs, target)}"
                    )
                if gn_ok:
                    if grad_clip:
                        torch.nn.utils.clip_grads_with_norm_(model.parameters(), grad_clip, gn)
                    optimizer.step()
                else:
                    # Weights are left untouched: a wasted batch, not a dead run.
                    n_skipped += 1
                    if n_skipped <= 3:
                        stats = []
                        for n_, q_ in model.named_parameters():
                            if q_.grad is None:
                                continue
                            g64 = q_.grad.detach().double()
                            stats.append(
                                (
                                    float(g64.norm().item()),
                                    float(g64.abs().max().item()),
                                    bool(torch.isfinite(g64).all()),
                                    n_,
                                )
                            )
                        finite = [r for r in stats if r[2] and np.isfinite(r[0])]
                        stats.sort(key=lambda r: -(r[0] if np.isfinite(r[0]) else np.inf))
                        top = "; ".join(f"{n_}: |g|={nm:.3e}" for nm, mx, fin, n_ in stats[:5])
                        total64 = float(np.sqrt(sum(r[0] ** 2 for r in finite)))
                        logging.warning(
                            "[grad-guard] step SKIPPED (loss=%.6f finite, fp32 "
                            "grad norm=%s, float64 norm=%.3e). Non-finite grads: "
                            "%s. Top-5 by |grad|: %s",
                            loss.item(),
                            gn,
                            total64,
                            [r[3] for r in stats if not r[2]][:5] or "none",
                            top,
                        )
                    optimizer.zero_grad(set_to_none=True)

            bs = target.size(0)
            tot_loss = tot_loss + loss.detach() * bs
            n += bs
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v * bs
            ps = getattr(loss_fn, "last_per_sample", None)
            if ps:
                # stratum of each row by |delta SBP| in mmHg (target column 0)
                sid = torch.bucketize(target[:, 0].detach().abs(), strata_edges, right=True)
                cnt = torch.bincount(sid, minlength=len(STRATA_NAMES)).double()
                strata_n = cnt if strata_n is None else strata_n + cnt
                for k, v in ps.items():
                    s_ = torch.bincount(sid, weights=v.double(), minlength=len(STRATA_NAMES))
                    strata_sum[k] = s_ if k not in strata_sum else strata_sum[k] + s_

            if keep_preds:
                # Kept on the GPU and concatenated once after the loop. Calling
                # .cpu() per batch here is a hard sync that stalls the pipeline
                # every step of every val pass; the values are identical either
                # way, the transfer just happens once instead of len(loader)
                # times. meta is already CPU (delta_collate builds it there).
                p = out["pred"] if isinstance(out, dict) else out
                prediction = p.detach() * target_std + target_mean
                if reference_bp is not None:
                    prediction = prediction - reference_bp
                preds.append(prediction)
                targets.append(target.detach())
                uids.append(meta["uid"].numpy())
                subjs.append(meta["subject_id"].numpy())
                dsets.append(meta["dataset_id"].numpy())

    if is_train and n_skipped:
        logging.warning(
            "[grad-guard] %d/%d steps skipped this epoch for a "
            "non-finite gradient norm. The model is diverging; "
            "the run survives but is not learning from those "
            "batches.",
            n_skipped,
            n_skipped + len(loader),
        )

    res = {
        "loss": float(tot_loss) / max(1, n),
        "parts": {k: float(v) / max(1, n) for k, v in parts_sum.items()},
    }
    if strata_n is not None:
        cnt = strata_n.cpu().numpy()
        for i, nm in enumerate(STRATA_NAMES):
            res["parts"][f"strata_n_{nm}"] = float(cnt[i])
            for k, v in strata_sum.items():
                res["parts"][f"strata_{k}_{nm}"] = float(v[i]) / cnt[i] if cnt[i] else float("nan")

    if keep_preds and preds:
        # One device->host transfer for the whole epoch (see the append site).
        preds_np = torch.cat(preds).cpu().numpy()
        targets_np = torch.cat(targets).cpu().numpy()
        err = preds_np - targets_np
        res.update(
            {
                "preds": preds_np,
                "targets": targets_np,
                "uids": np.concatenate(uids),
                "subjs": np.concatenate(subjs),
                "dataset_ids": np.concatenate(dsets),
                "mae": np.abs(err).mean(0),
                "me": err.mean(0),
                "sd": err.std(0, ddof=1) if len(err) > 1 else np.full(_N_OUT[0], np.nan),
            }
        )
    else:
        res.update(
            {
                "mae": np.full(_N_OUT[0], np.nan),
                "me": np.full(_N_OUT[0], np.nan),
                "sd": np.full(_N_OUT[0], np.nan),
            }
        )
    return res


# --------------------------------------------------------------------------- #
# Scheduler + early stopping
# --------------------------------------------------------------------------- #
def build_scheduler(optimizer, cfg, epochs, stage=None):
    """Builds the LR scheduler for `optimizer`, with a per-phase override via `stage`.

    `stage` is 'stage1' / 'stage2' for the phases of a staged recipe, so
    optim.stage1_scheduler / optim.stage2_scheduler can override
    optim.scheduler per phase (e.g. cosine_warm for RnC, plateau for the
    Huber probe). None, or an unset stage key, keeps optim.scheduler.
    """
    o = sec(cfg, "optim")
    kind = (o.get(f"{stage}_scheduler") if stage else None) or o.get("scheduler", "cosine")
    lr = o.get("lr", 1e-3)
    # One line per phase: run.log otherwise shows only the lr sequence, which
    # is how a per-epoch cosine got mistaken for plateau.
    detail = {
        "cosine": f"T_max={epochs} eta_min={lr * 0.01:g}",
        "cosine_warm": f"T_0={int(o.get('t_0') or max(1, epochs // 4))} "
        f"T_mult={int(o.get('t_mult') or 1)} eta_min={lr * 0.01:g}",
        "cosine_rnc": f"E={epochs} eta_min=lr*{o.get('lr_decay_rate', 0.1) ** 3:g}",
        "plateau": f"factor={o.get('lr_factor', 0.5)} patience={o.get('lr_patience', 5)} "
        f"min_lr={lr * 1e-3:g}",
    }.get(kind, "")
    logging.info(
        "[sched] %s%s | %d epochs %s", kind, f" ({stage})" if stage else "", epochs, detail
    )
    if kind == "none":
        return None, False
    if kind == "cosine":
        return (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01),
            False,
        )
    if kind == "cosine_warm":
        # optim.t_0 / optim.t_mult, defaulting to the previous hard-coded
        # epochs//4 with equal-length cycles, so an unset config is unchanged.
        # t_mult > 1 makes each cycle that many times longer than the last.
        return (
            torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=int(o.get("t_0") or max(1, epochs // 4)),
                T_mult=int(o.get("t_mult") or 1),
                eta_min=lr * 0.01,
            ),
            False,
        )
    if kind == "cosine_rnc":
        # Rank-N-Contrast's utils.adjust_learning_rate, set once per epoch:
        #   eta_min = lr * lr_decay_rate**3
        #   lr_e    = eta_min + (lr - eta_min) * (1 + cos(pi * e / E)) / 2
        # with e = 1..E. LambdaLR applies lambda(last_epoch) and last_epoch is 0
        # for the first epoch, hence e = last_epoch + 1. No restarts, and the
        # floor is reached at e = E. lr is each group's own base lr, so the
        # stage-1/stage-2 lr is what decays. optim.lr_decay_rate: config_fixed
        # < overlay < --lr_decay_rate.
        d = o.get("lr_decay_rate", 0.1) ** 3
        n_epochs = max(1, epochs)
        return (
            torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda t: d + (1 - d) * (1 + math.cos(math.pi * (t + 1) / n_epochs)) / 2
            ),
            False,
        )
    if kind == "plateau":
        return (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=o.get("lr_factor", 0.5),
                patience=o.get("lr_patience", 5),
                min_lr=lr * 1e-3,
            ),
            True,
        )
    raise ValueError(
        f"unknown scheduler {kind!r} (none, cosine, cosine_warm, " "cosine_rnc, plateau)"
    )


def _write_live(
    live_dir,
    history,
    model,
    optimizer,
    best_val,
    stem="last",
    scheduler=None,
    no_improve=0,
    best_state=None,
    epochs=None,
):
    """Per-epoch resume checkpoint, written to <out_dir>/<stem>.pt.

    One file PER PHASE (last_rnc.pt, last_predictor.pt, ...) rather than a
    single rolling one, so stage 1's final encoder survives once stage 2 has
    started.

    Written to a temp file and renamed, so a crash mid-write cannot leave a
    truncated checkpoint. Failures are logged, not raised: losing a monitoring
    artefact must not kill a run that is hours in.
    """
    if not live_dir or not history:
        return
    d, rec = Path(live_dir), history[-1]
    try:
        d.mkdir(parents=True, exist_ok=True)
        ck = d / f"{stem}.pt"
        tmp = ck.with_suffix(".pt.tmp")
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            # Without the scheduler a resumed cosine/plateau run replays the
            # schedule from epoch 0 and hands a late epoch a far too large lr.
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            # Batch order and dropout draws, so a resumed run continues the
            # same stream rather than re-sampling from the start.
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
            # Early stopping is stateful: without these the patience counter
            # restarts and the best-so-far weights are lost.
            "no_improve": no_improve,
            "best_state": best_state,
            "history": history,
            "epoch": rec.get("epoch"),
            "phase": rec.get("phase"),
            "epochs": epochs,
            "val_loss": rec.get("val_loss"),
            "best_val": best_val,
        }
        if torch.cuda.is_available():
            payload["rng_cuda"] = torch.cuda.get_rng_state_all()
        torch.save(payload, tmp)
        tmp.replace(ck)
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as e:
        logging.warning("[live] checkpoint write failed: %s", e)


# Modules a stage-1 checkpoint may lack or shape differently when a run reuses it
# with a new stage-2 head input (arch.stage2_fusion): the head and the stage-2 input
# module are rebuilt; every other weight must match exactly.
HEAD_SIDE_PREFIXES = ("head.", "extra_fusers.")


def _head_compatible_state(model, sd, what):
    """Returns the model's state dict overlaid with the entries of `sd` it accepts.

    Keys the model lacks, or whose shape differs, are only tolerated under HEAD_SIDE_PREFIXES; those
    keep the model's own (freshly initialised) values. Anything else raises, exactly as a strict
    load would.
    """
    own = model.state_dict()
    bad = [k for k in sd if k in own and own[k].shape != sd[k].shape]
    missing = [k for k in own if k not in sd]
    unexpected = [k for k in sd if k not in own]
    off = [k for k in bad + missing + unexpected if not k.startswith(HEAD_SIDE_PREFIXES)]
    if off:
        raise RuntimeError(f"{what}: incompatible non-head keys {off[:5]}")
    if bad or missing or unexpected:
        logging.info(
            "[resume] %s: head-side keys rebuilt for this run's head input "
            "(shape %d, new %d, dropped %d) - encoder weights restored as saved",
            what,
            len(bad),
            len(missing),
            len(unexpected),
        )
    merged = dict(own)
    merged.update({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape})
    return merged


def _load_resume(live_dir, stem, model, optimizer, scheduler):
    """Restore a phase from <out_dir>/<stem>.pt.

    Returns the state train_loop needs to carry on, or None when there is nothing to resume from.

    A corrupt or unreadable checkpoint is reported and ignored rather than
    raised: starting the phase over beats refusing to run at all.
    """
    if not live_dir:
        return None
    ck = Path(live_dir) / f"{stem}.pt"
    if not ck.exists():
        return None
    try:
        d = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(_head_compatible_state(model, d["state_dict"], ck.name))
        if d.get("best_state") is not None:
            d["best_state"] = _head_compatible_state(
                model, d["best_state"], ck.name + " best_state"
            )
        if d.get("optimizer"):
            # AdamW groups carry "betas", SGD groups do not. Loading one
            # family's state into the other raises, and the except below
            # would then report "starting from scratch" even though the
            # weights above were already restored. Keep weights + schedule,
            # and start only the optimizer state fresh.
            saved = (d["optimizer"].get("param_groups") or [{}])[0]

            def fam(g):
                return "adamw" if "betas" in g else "sgd"

            if fam(saved) != fam(optimizer.param_groups[0]):
                logging.warning(
                    "[resume] %s was written by %s but this phase uses %s; "
                    "weights and schedule restored, optimizer state reset",
                    ck.name,
                    fam(saved),
                    fam(optimizer.param_groups[0]),
                )
            else:
                try:
                    optimizer.load_state_dict(d["optimizer"])
                except (ValueError, KeyError) as e:  # parameter set differs (new head input)
                    logging.warning(
                        "[resume] %s: optimizer state not restored (%s); "
                        "weights and schedule restored",
                        ck.name,
                        e,
                    )
        if scheduler is not None and d.get("scheduler"):
            scheduler.load_state_dict(d["scheduler"])
        if d.get("rng_torch") is not None:
            torch.set_rng_state(d["rng_torch"].cpu().to(torch.uint8))
        if d.get("rng_numpy") is not None:
            np.random.set_state(d["rng_numpy"])
        if d.get("rng_cuda") and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(d["rng_cuda"])
            # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
            except Exception as e:  # different device count on resume
                logging.warning("[resume] cuda RNG not restored: %s", e)
        logging.info(
            "[resume] %s: continuing from epoch %s (best val %.4f)",
            ck.name,
            d.get("epoch"),
            d.get("best_val", float("nan")),
        )
        return d
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as e:
        logging.warning(
            "[resume] %s unusable (%s) — starting this phase from " "scratch", ck.name, e
        )
        return None


def _merge_history(path, history, phase=None):
    """--resume: keep epochs recorded by earlier processes.

    train_loop restores history from last_<stem>.pt, so this only matters when
    that checkpoint is gone or unreadable — the run then starts with an empty
    history and would otherwise persist just the final process's epochs. Keyed
    on (phase, epoch); the CURRENT run wins a collision, since it holds the
    newer values for that epoch.

    `phase` restricts the recovered records to one phase_prefix. train_loop
    passes it because _fit_staged calls this function per phase and then
    extends across phases: without the filter, phase 2 would recover phase 1's
    records and _fit_staged would hold them twice. fit() merges the assembled
    list at the end and passes phase=None, so a phase that did not run at all
    this time is still recovered there.
    """
    if not Path(path).exists():
        return history
    try:
        with open(path, encoding="utf-8") as f:
            old = (json.load(f) or {}).get("per_epoch") or []
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as e:
        logging.warning("[resume] could not read %s (%s) — not merging", path, e)
        return history
    if phase is not None:
        old = [r for r in old if r.get("phase") == phase]
    have = {(r.get("phase"), r.get("epoch")) for r in history}
    keep = [r for r in old if (r.get("phase"), r.get("epoch")) not in have]
    if keep:
        logging.info(
            "[resume] history%s: recovered %d earlier epoch(s), " "%d from this run",
            f" [{phase}]" if phase else "",
            len(keep),
            len(history),
        )
    return keep + history


def train_loop(
    model,
    optimizer,
    scheduler,
    loss_fn,
    train_loader,
    val_loader,
    target_mean,
    target_std,
    device,
    unpack_fn,
    epochs,
    patience,
    phase_prefix="train",
    min_delta=1e-4,
    needs_metric=False,
    grad_clip=None,
    warmup_epochs=0,
    base_lr=None,
    epoch_callback=None,
    patience_grace=0,
    rnc_warmup_epochs=0,
    ranksim_warmup_epochs=0,
    live_dir=None,
    ckpt_stem="last",
    resume=False,
    save_best_resume=False,
):
    """Runs the shared training loop and returns (best_state, best_val_result, history).

    With save_best_resume (runtime.save_best_resume, off by default) every new best epoch
    also writes <live_dir>/<best stem>.pt (best_resume_stem): the same resume checkpoint as
    last_<phase>.pt, taken at the best epoch, so a run can continue from its best epoch with
    that epoch's optimizer, scheduler, lr, RNG and history. fit() embeds it in best.pt.

    Early stopping is on val MAE when the phase has a regression term and on val loss
    otherwise (see `sel` below); best weights are kept in memory and returned (never left
    in the live model, so the caller controls when to load them).
    """
    best_val, best_state, best_val_result, no_improve = float("inf"), None, None, 0
    history = []
    base_lr = base_lr or optimizer.param_groups[0]["lr"]
    # RnC WARMUP (R6_stage phase 1). lambda_rnc ramps linearly to its target over
    # the first rnc_warmup_epochs epochs, so the reconstruction term shapes the
    # encoder before the ranking term takes over. The loss object outlives this
    # call, so the target is restored before returning.
    rnc_target = getattr(loss_fn, "lambda_rnc", 0.0)
    # RANKSIM WARMUP (R9, joint). Same ramp, for the same reason: applied at full
    # weight from step 1 the term sees a RANDOM encoder, where the feature
    # similarity ranking carries no signal, and it drives the features to the
    # tied-similarity fixed point (constant output, all-ones similarity matrix,
    # symmetric gradients, no escape). Measured on saved latents at batch 128:
    # Huber-trained encoder 16.11 +/- 0.84, random 20.68 +/- 0.27, collapsed
    # 21.09 +/- 0.58 — so the ranking only has signal once Huber has shaped the
    # encoder. 0 (the default) reproduces the published joint protocol exactly.
    ranksim_target = getattr(loss_fn, "lambda_ranksim", 0.0)

    start_epoch = 1
    if resume:
        d = _load_resume(live_dir, ckpt_stem, model, optimizer, scheduler)
        if d is not None:
            start_epoch = int(d.get("epoch") or 0) + 1
            best_val = d.get("best_val", best_val)
            best_state = d.get("best_state")
            no_improve = int(d.get("no_improve") or 0)
            history = list(d.get("history") or [])
        # Recover this phase's earlier epochs from history.json, so the
        # per-epoch last_<stem>.pt carries the full curve rather than only the
        # epochs this process ran. Restricted to phase_prefix (see
        # _merge_history) and idempotent, so it is safe whether or not the live
        # checkpoint above supplied a history. Before the early return below,
        # which hands this list straight back to the caller.
        if live_dir:
            history = _merge_history(Path(live_dir) / "history.json", history, phase=phase_prefix)
        if d is not None:
            saved_budget = d.get("epochs")
            if saved_budget is not None and saved_budget != epochs:
                # The scheduler state was fitted to the old budget (T_max), so
                # continuing under a new one replays the wrong lr curve.
                logging.warning(
                    "[resume] %s was written under a %s-epoch budget but this "
                    "phase is %s epochs; the restored scheduler no longer "
                    "matches. Keep the budget identical, or drop --resume.",
                    ckpt_stem,
                    saved_budget,
                    epochs,
                )
            if start_epoch <= epochs and no_improve and no_improve >= patience:
                # The earlier process stopped this phase on patience: it is finished,
                # even though the epoch budget was not used up.
                logging.info(
                    "[%s] resume: phase stopped on patience at epoch %d "
                    "(no improvement for %d epochs) - skipping",
                    phase_prefix,
                    start_epoch - 1,
                    no_improve,
                )
                start_epoch = epochs + 1
            if start_epoch > epochs:
                # This phase already finished. Its weights are loaded, so the
                # caller can move straight on to the next one.
                logging.info(
                    "[%s] resume: phase already complete at epoch %d " "of %d — skipping",
                    phase_prefix,
                    start_epoch - 1,
                    epochs,
                )
                if best_state is None:
                    best_state = _cpu_state(model)
                return best_state, best_val_result, history

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # Epoch rnc_warmup_epochs is the FIRST full-weight epoch; 1..N-1 are the
        # ramp. Train and val both score with the ramped weight, so the val curve
        # is the objective actually being minimised at that epoch.
        warming = (bool(rnc_warmup_epochs) and epoch < rnc_warmup_epochs) or (
            bool(ranksim_warmup_epochs) and epoch < ranksim_warmup_epochs
        )
        if rnc_warmup_epochs:
            loss_fn.lambda_rnc = rnc_target * min(1.0, epoch / rnc_warmup_epochs)
        if ranksim_warmup_epochs:
            loss_fn.lambda_ranksim = ranksim_target * min(1.0, epoch / ranksim_warmup_epochs)

        if warmup_epochs and epoch <= warmup_epochs:
            w = epoch / max(1, warmup_epochs)
            for g in optimizer.param_groups:
                g["lr"] = g.get("_base_lr", g["lr"]) * w

        if hasattr(train_loader, "batch_sampler") and hasattr(
            train_loader.batch_sampler, "set_epoch"
        ):
            train_loader.batch_sampler.set_epoch(epoch)

        tr = run_epoch(
            model,
            train_loader,
            device,
            loss_fn,
            target_mean,
            target_std,
            unpack_fn,
            optimizer=optimizer,
            keep_preds=False,
            grad_clip=grad_clip,
            desc=f"[{phase_prefix}] ep{epoch:3d} train",
        )
        va = run_epoch(
            model,
            val_loader,
            device,
            loss_fn,
            target_mean,
            target_std,
            unpack_fn,
            desc=f"[{phase_prefix}] ep{epoch:3d} val  ",
        )

        # SELECTION METRIC. A phase with a regression term is selected on val
        # MAE, so R1, R2 and a staged phase 2 all stop on the same quantity
        # instead of on their own composite loss — R2's loss is ~90% RnC at
        # step 0 (huber 0.40 vs rnc 3.87), which made its early stopping a
        # different criterion from R1's. A representation phase (staged phase 1,
        # loss_mode='rnc'/'rnc_recon') has no regression term and is NOT
        # optimised for MAE, so it keeps selecting on its own val loss.
        sel = float(np.sum(va["mae"])) if loss_fn.reg_term is not None else va["loss"]
        # --rnc_warmup_select_from N (loss.rnc_warmup_select_from): let selection and
        # patience run from epoch N on, inside the ramp. The ramped val loss would
        # then always favour the earliest epoch (smallest lambda), so a ramped
        # phase is selected on its FULL-WEIGHT objective, rnc_target*RnC +
        # lambda_recon*recon from the unweighted parts, at every epoch; after the
        # ramp that equals val_loss, so nothing changes there.
        sel_from = getattr(loss_fn, "rnc_warmup_select_from", None)
        if rnc_warmup_epochs and sel_from and loss_fn.reg_term is None:
            sel = float(
                rnc_target * va["parts"].get("rnc", 0.0) + va["parts"].get("recon_weighted", 0.0)
            )
        held = (
            warming
            if not (rnc_warmup_epochs and sel_from)
            else (bool(ranksim_warmup_epochs) and epoch < ranksim_warmup_epochs or epoch < sel_from)
        )
        # Per-|dSBP|-stratum val MAE (sum over channels, mmHg), logged with
        # --log_strata_losses / --strata_select. With --strata_select a phase
        # with a regression term is selected on the MACRO mean over the strata
        # present instead of the pooled sum above (stage 1 is unchanged).
        strata_mae = {}
        if (
            loss_fn.reg_term is not None
            and "targets" in va
            and (getattr(loss_fn, "strata_select", False) or getattr(loss_fn, "log_strata", False))
        ):
            sid = np.digitize(np.abs(va["targets"][:, 0]), STRATA_EDGES, right=True)
            err = np.abs(va["preds"] - va["targets"])
            for i, nm in enumerate(STRATA_NAMES):
                m = sid == i
                strata_mae[f"val_strata_mae_{nm}"] = (
                    float(err[m].mean(0).sum()) if m.any() else float("nan")
                )
            if getattr(loss_fn, "strata_select", False):
                sel = float(np.nanmean(list(strata_mae.values())))

        # `not warming`: a plateau scheduler reads `sel`, which RISES during the
        # ramp purely because lambda_rnc does, and would cut the lr for a
        # regression that never happened. Epoch-driven schedulers are held too,
        # so every scheduler sees the same number of steps; the phase builds its
        # scheduler over the post-ramp epochs (see _fit_staged).
        # `epoch > patience_grace`: an explicit freeze (--stage_patience_grace)
        # also holds the scheduler, so a plateau schedule only starts reducing
        # the lr once patience is active. Default grace is 0: unchanged.
        if (
            scheduler is not None
            and epoch > warmup_epochs
            and not warming
            and epoch > patience_grace
        ):
            if needs_metric:
                scheduler.step(sel)
            else:
                scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        # A resumed phase can have recovered this epoch from history.json (see
        # _merge_history) and then re-run it anyway, because start_epoch comes
        # from last_<stem>.pt and that is exactly the file that was missing.
        # The fresh record REPLACES the recovered one rather than doubling it,
        # so (phase, epoch) stays unique in history / last_<stem>.pt.
        history[:] = [
            r for r in history if (r.get("phase"), r.get("epoch")) != (phase_prefix, epoch)
        ]
        # Skill against the val ZERO predictor. Computed from the val targets
        # already in hand, so no baseline has to be threaded down the five
        # train_loop call sites, and it is the val baseline rather than train's.
        # REPORT ONLY -- `sel` above is unchanged, so checkpoint selection is
        # identical and every run recorded before this stays comparable. What
        # it buys: sum(mae) weights SBP ~0.69 / DBP ~0.31 purely by scale,
        # while the per-channel ratio weights them 50/50.
        zb = np.abs(va["targets"]).mean(0) if "targets" in va else None
        skill = (
            {f"val_skill_c{i}": float(1.0 - va["mae"][i] / zb[i]) for i in range(len(zb))}
            if zb is not None
            else {}
        )
        if zb is not None:
            skill["val_sel_ratio"] = float(np.sum(va["mae"] / zb))

        history.append(
            {
                "phase": phase_prefix,
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": tr["loss"],
                "val_loss": va["loss"],
                # The quantity early stopping actually minimises. history.json's
                # "best_epoch" argmins on val_loss, which is a DIFFERENT epoch for
                # any phase with a regression term; recording sel lets a reader
                # find the epoch the checkpoint was really taken at.
                "val_sel": float(sel),
                # Only while a ramp is running: a default (unflagged) run records
                # exactly the keys it always did.
                **(
                    {"lambda_ranksim": float(loss_fn.lambda_ranksim)}
                    if ranksim_warmup_epochs
                    else {}
                ),
                **({"lambda_rnc": float(loss_fn.lambda_rnc)} if rnc_warmup_epochs else {}),
                **skill,
                **strata_mae,
                **{
                    f"val_{m}_c{i}": float(va[m][i])
                    for m in ("mae", "me", "sd")
                    for i in range(len(va["mae"]))
                },
                "val_mae_sbp": float(va["mae"][0]),
                "val_mae_dbp": float(va["mae"][1]) if len(va["mae"]) > 1 else float("nan"),
                **{f"train_{k}": v for k, v in tr["parts"].items()},
                # Val side of the same breakdown. Additive: no existing key changes
                # meaning, so runs recorded before this stay comparable — they
                # simply have no val_<term> keys.
                **{f"val_{k}": v for k, v in va["parts"].items()},
            }
        )
        logging.info(
            "[%s] ep %3d | lr %.2e | train %.4f | val %.4f mae %s " "| %.1fs",
            phase_prefix,
            epoch,
            lr_now,
            tr["loss"],
            va["loss"],
            np.round(va["mae"], 2),
            time.time() - t0,
        )
        if rnc_warmup_epochs:
            logging.info(
                "[%s] ep %3d | RnC warmup: lambda_rnc %.4g of %.4g%s",
                phase_prefix,
                epoch,
                loss_fn.lambda_rnc,
                rnc_target,
                " (not selectable)" if warming else " — full weight",
            )
        if ranksim_warmup_epochs:
            logging.info(
                "[%s] ep %3d | RankSim warmup: lambda_ranksim %.4g of " "%.4g%s",
                phase_prefix,
                epoch,
                loss_fn.lambda_ranksim,
                ranksim_target,
                " (not selectable)" if warming else " — full weight",
            )

        if epoch_callback is not None:
            epoch_callback(
                epoch,
                float(sel),
                {"train_loss": float(tr["loss"]), "val_mae": [float(x) for x in va["mae"]]},
            )

        if held:
            # A ramp epoch is logged but can neither become the best checkpoint
            # nor advance the early-stop counter: its val loss is small only
            # because lambda_rnc is, so it would win every comparison and hand
            # stage 2 an encoder that was never trained at the full ranking
            # weight. (--rnc_warmup_select_from lifts this from epoch N, with
            # the full-weight objective as `sel`.)
            no_improve = 0
        elif sel < best_val - min_delta:
            best_val = sel
            best_state = _cpu_state(model)
            best_val_result, no_improve = va, 0
            if save_best_resume:
                _write_live(
                    live_dir,
                    history,
                    model,
                    optimizer,
                    best_val,
                    stem=best_resume_stem(ckpt_stem),
                    scheduler=scheduler,
                    no_improve=0,
                    best_state=best_state,
                    epochs=epochs,
                )
        elif epoch <= patience_grace:
            # Inside the grace window the counter is held at zero, so a metric
            # that plateaus immediately cannot end the phase early.
            no_improve = 0
        else:
            no_improve += 1

        # AFTER the bookkeeping above, not before it: written first, every
        # checkpoint carried the previous epoch's best_val/best_state/
        # no_improve, so a resume at epoch 1 restored best_val=inf and lost
        # the best weights found before the crash.
        _write_live(
            live_dir,
            history,
            model,
            optimizer,
            best_val,
            stem=ckpt_stem,
            scheduler=scheduler,
            no_improve=no_improve,
            best_state=best_state,
            epochs=epochs,
        )

        if no_improve and no_improve >= patience:
            logging.info(
                "[%s] early stop at epoch %d (best val %.4f)", phase_prefix, epoch, best_val
            )
            break

    loss_fn.lambda_rnc = rnc_target
    loss_fn.lambda_ranksim = ranksim_target
    if best_state is None:
        best_state = _cpu_state(model)
    return best_state, best_val_result, history


# --------------------------------------------------------------------------- #
# Model / loss / optimizer construction
# --------------------------------------------------------------------------- #
def build_model(cfg: dict) -> torch.nn.Module:
    """Builds the ResNet1DSiamese network from cfg.

    Pass cfg straight to the network — ResNet1DSiamese should read
    cfg["arch"], cfg["loss"] (for with_decoder / n_bins), and
    cfg["data"]["target_cols"] (for n_outputs). Mirror rce_model.RCE
    for the reading pattern.
    """
    model = ResNet1DSiamese(cfg)
    _N_OUT[0] = (
        model.head.out_features
        if hasattr(model.head, "out_features")
        else model.head.net[-1].out_features
    )
    a = sec(cfg, "arch")
    logging.info(
        "model: %s | fusion=%s head=%s | %s params",
        type(model).__name__,
        a.get("fusion"),
        a.get("head_type"),
        f"{count_parameters(model):,}",
    )
    return model


# RCELoss keyword arguments that cfg["loss"] supplies under the SAME
# name; a key absent from cfg keeps the constructor's default (the defaults
# of the two were verified equal on 2026-10-21). The rest are set explicitly.
_LOSS_KW = [
    k
    for k in inspect.signature(RCELoss.__init__).parameters
    if k not in ("self", "loss_mode", "bin_edges", "reg_weighting")
]


def build_loss(
    cfg: dict, device, loss_mode: Optional[str] = None, lambda_overrides: Optional[dict] = None
) -> RCELoss:
    """Builds the RCELoss for cfg, with optional per-phase overrides.

    `loss_mode` overrides cfg['loss']['loss_mode'] — used by the staged
    trainer, which builds one loss per phase from the same cfg. `lambda_
    overrides` does the same for the auxiliary weights, so a phase can switch
    a term off without mutating the shared cfg.

    huber_beta comes from configs/config_fixed.yaml (0.4, in standardised
    units); no overlay or CLI flag sets it, so every arm shares one value.
    """
    loss_cfg = dict(sec(cfg, "loss"))
    if loss_mode is not None:
        loss_cfg["loss_mode"] = loss_mode
    if lambda_overrides:
        loss_cfg.update(lambda_overrides)
    # Weighting applies to the regression term only, so a phase without one
    # (stage-1 modes) runs unweighted; LDS additionally needs the table fit()
    # computed on the phase's train split (none in zero-shot).
    rw = loss_cfg.get("reg_weighting", "none")
    has_reg = bool(terms_of(loss_cfg["loss_mode"]) & set(REGRESSION_TERMS))
    if rw != "none" and (not has_reg or (rw == "lds" and not loss_cfg.get("lds_table"))):
        rw = "none"
    loss = RCELoss(
        loss_mode=loss_cfg.get("loss_mode"),
        bin_edges=make_delta_bin_edges(
            loss_cfg.get("bin_width", 5.0),
            loss_cfg.get("bin_lo", -70.0),
            loss_cfg.get("bin_hi", 100.0),
        ),
        reg_weighting=rw,
        **{k: loss_cfg[k] for k in _LOSS_KW if k in loss_cfg},
    ).to(device)
    loss.log_strata = bool(loss_cfg.get("log_strata_losses", False))
    # --strata_select: read by train_loop (selection metric), not by the loss.
    loss.strata_select = bool(loss_cfg.get("strata_select", False))
    loss.rnc_warmup_select_from = loss_cfg.get("rnc_warmup_select_from")
    # --target (loss.target): read by run_epoch and train(), not by the loss terms.
    # Precedence: config_fixed < overlay < --target; unset = delta.
    target_scale = loss_cfg.get("target") or "delta"
    if target_scale not in ("delta", "abs"):
        raise ValueError(f"loss.target={target_scale!r}; expected delta or abs")
    loss.absolute_target = target_scale == "abs"
    return loss


def build_optimizer(model, cfg, ft_mode="full", loss_fn=None):
    """The model optimizer, plus any parameters the LOSS owns.

    Balanced MSE learns its noise_sigma, so that parameter has to be optimized
    alongside the model (as in the reference). It gets its own group: its own lr
    (optim.bmc_sigma_lr) and no weight decay, since decaying a scale parameter
    towards zero would blow the loss up. Every other loss returns no parameters,
    so call sites can pass loss_fn unconditionally.
    """
    opt = _build_optimizer_for_mode(model, cfg, ft_mode)
    extra = loss_fn.trainable_parameters() if loss_fn is not None else []
    if extra:
        lr = get_or(sec(cfg, "optim"), "bmc_sigma_lr", 1e-2)
        opt.add_param_group({"params": extra, "lr": lr, "_base_lr": lr, "weight_decay": 0.0})
        logging.info(
            "[optim] + %d loss parameter(s) (Balanced MSE sigma) " "at lr %.3g, weight_decay 0",
            len(extra),
            lr,
        )
    return opt


def _build_optimizer_for_mode(model, cfg, ft_mode="full"):
    o = sec(cfg, "optim")
    lr = get_or(o, "lr", 1e-3)
    wd = get_or(o, "weight_decay", 0.0)

    if ft_mode == "stage_encoder":
        # Staged recipe, stage 1: only what produces Δz is trainable. The
        # regression head is left out of the optimizer entirely rather than
        # merely receiving no gradient, so weight decay never touches it and
        # stage 2 starts from a genuinely untouched predictor.
        model.freeze_encoder(False)
        for p in model.predictor_parameters():  # head (+ stage-2 input module)
            p.requires_grad = False
        ps = model.encoder_parameters()
        if not ps:
            raise RuntimeError(
                "stage_encoder has no trainable parameters — check that "
                "freeze_encoder(False) and head.parameters() partition the "
                "model as encoder_parameters() assumes."
            )
        stage_lr = get_or(o, "stage1_lr", lr)
        stage_wd = get_or(o, "stage1_weight_decay", wd)
        params = [{"params": ps, "lr": stage_lr, "_base_lr": stage_lr}]
        return make_optimizer(params, o, stage_lr, stage_wd, stage="stage1")

    if ft_mode == "stage_predictor":
        # Staged recipe, stage 2: encoder (and fuser, and projector) frozen;
        # only the predictor trains.
        model.freeze_encoder(True)
        for p in model.predictor_parameters():  # head (+ stage-2 input module)
            p.requires_grad = True
        # + the attention pool when arch.pool_in_head (freeze_encoder released it)
        ps = model.predictor_parameters() + model.stage2_extra_parameters()
        if not ps:
            raise RuntimeError(
                "stage_predictor has no trainable parameters — "
                "predictor_parameters() returned nothing."
            )
        stage_lr = get_or(o, "stage2_lr", lr)
        # Default to ZERO, not to the encoder's wd: stage 2 is a linear probe
        # on frozen features, and the reference's predictor search includes 0.
        stage_wd = get_or(o, "stage2_weight_decay", 0.0)
        params = [{"params": ps, "lr": stage_lr, "_base_lr": stage_lr}]
        return make_optimizer(params, o, stage_lr, stage_wd, stage="stage2")

    if ft_mode in PEFT_MODES:
        # The trunk was frozen at injection time (inject_peft), because the
        # freeze has to happen in the same step that adds the new parameters.
        # This only builds the groups; it must not re-freeze anything, or the
        # staged phase-1 case (head deliberately frozen) would be undone.
        peft = adapter_parameters(model) if ft_mode == "adapter" else lora_parameters(model)
        peft_lr = get_or(o, f"{ft_mode}_lr", lr)
        params = [{"params": peft, "lr": peft_lr, "_base_lr": peft_lr}]
        head = [p for p in model.head_parameters() if p.requires_grad]
        if head:
            head_lr = get_or(o, "head_lr", lr)
            params.append({"params": head, "lr": head_lr, "_base_lr": head_lr})
        return make_optimizer(params, o, peft_lr, wd)

    if ft_mode == "lp":
        model.freeze_backbone(True)
        params = [{"params": model.head_parameters(), "lr": lr, "_base_lr": lr}]
    else:
        model.freeze_backbone(False)
        params = [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "_base_lr": lr}
        ]
    return make_optimizer(params, o, lr, wd)


# --------------------------------------------------------------------------- #
# lp_gradual_ft
# --------------------------------------------------------------------------- #
def _lp_gradual_ft(
    cfg, model, train_loader, val_loader, target_mean, target_std, device, loss_fn, phase_prefix
):
    """Runs a linear probe, then gradually unfreezes the backbone deepest-first.

    The backbone is unfrozen DEEPEST-FIRST in chunks of optim.block_chunk, running a
    short training stage after each unfreeze.
    """
    o = sec(cfg, "optim")
    lr = o.get("lr", 1e-3)
    wd = o.get("weight_decay", 0.0)
    epochs = o.get("epochs", 100)
    patience = o.get("patience", 15)
    grad_clip = o.get("grad_clip", None)
    ft_lr = o.get("ft_lr") or (lr / 10.0)
    gradual_lr_decay = o.get("gradual_lr_decay", 0.5)
    gradual_head_lr_scale = o.get("gradual_head_lr_scale", 1.0)

    blocks = model.backbone_blocks()  # shallow -> deep
    chunk = max(1, o.get("block_chunk", 1))
    stages = [
        blocks[max(0, len(blocks) - (i + 1) * chunk) : len(blocks) - i * chunk]
        for i in range(-(-len(blocks) // chunk))
    ]

    lp_epochs = o.get("lp_epochs") or max(1, epochs // 3)
    remaining = max(1, epochs - lp_epochs)
    per_stage = max(1, remaining // max(1, len(stages)))
    stage_patience = max(2, patience // 2)

    logging.info(
        "[%s] lp_gradual_ft | %d backbone blocks -> %d stages of %d " "| lp=%d ep, %d ep/stage",
        phase_prefix,
        len(blocks),
        len(stages),
        chunk,
        lp_epochs,
        per_stage,
    )

    # --- Stage 0: linear probe ---
    opt = build_optimizer(model, cfg, "lp", loss_fn)
    sch, needs = build_scheduler(opt, cfg, lp_epochs)
    best_state, best_val, history = train_loop(
        model,
        opt,
        sch,
        loss_fn,
        train_loader,
        val_loader,
        target_mean,
        target_std,
        device,
        unpack_delta_batch,
        lp_epochs,
        patience,
        f"{phase_prefix}/lp",
        needs_metric=needs,
        grad_clip=grad_clip,
    )
    model.load_state_dict(best_state)

    # --- Stages 1..N: progressively unfreeze, deepest first ---
    model.freeze_backbone(True)
    unfrozen = []

    for i, stage_blocks in enumerate(stages):
        for blk in stage_blocks:
            for p in blk.parameters():
                p.requires_grad = True
        unfrozen.extend(stage_blocks)

        stage_lr = ft_lr * (gradual_lr_decay**i)
        groups = [
            {
                "params": [p for b in unfrozen for p in b.parameters() if p.requires_grad],
                "lr": stage_lr,
                "_base_lr": stage_lr,
            },
            {
                "params": model.head_parameters(),
                "lr": stage_lr * gradual_head_lr_scale,
                "_base_lr": stage_lr * gradual_head_lr_scale,
            },
        ]
        opt = make_optimizer(groups, o, stage_lr, wd)
        sch, needs = build_scheduler(opt, cfg, per_stage)

        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(
            "[%s/stage%d] unfroze %d block(s) (%d/%d total) | lr=%.2e " "| %s trainable params",
            phase_prefix,
            i + 1,
            len(stage_blocks),
            len(unfrozen),
            len(blocks),
            stage_lr,
            f"{n_train:,}",
        )

        st, vr, h = train_loop(
            model,
            opt,
            sch,
            loss_fn,
            train_loader,
            val_loader,
            target_mean,
            target_std,
            device,
            unpack_delta_batch,
            per_stage,
            stage_patience,
            f"{phase_prefix}/stage{i + 1}",
            needs_metric=needs,
            grad_clip=grad_clip,
        )
        history.extend(h)

        if vr is not None and (best_val is None or vr["loss"] < best_val["loss"]):
            best_state, best_val = st, vr
            logging.info("[%s/stage%d] improved -> val %.4f", phase_prefix, i + 1, vr["loss"])
        else:
            logging.info("[%s/stage%d] no improvement; keeping earlier best", phase_prefix, i + 1)
        model.load_state_dict(best_state)

    for p in model.parameters():
        p.requires_grad = True
    return best_state, best_val, history


# --------------------------------------------------------------------------- #
# Parameter-efficient fine-tuning (adapters / LoRA)
# --------------------------------------------------------------------------- #
def peft_cfg(cfg, ft_mode):
    """Returns the injection knobs for one PEFT mode as a dict.

    The dict is also written into the checkpoint so a fresh model can be rebuilt to the
    same shape.
    """
    a = sec(cfg, "arch")
    if ft_mode == "adapter":
        return {
            "bottleneck": get_or(a, "adapter_bottleneck", 32),
            "last_n_blocks": a.get("adapter_last_n_blocks"),
            "dropout": get_or(a, "adapter_dropout", 0.0),
        }
    return {
        "r": get_or(a, "lora_r", 8),
        "alpha": get_or(a, "lora_alpha", 16.0),
        "dropout": get_or(a, "lora_dropout", 0.05),
        "target": get_or(a, "lora_target", "linears"),
    }


def inject_peft(cfg, model, ft_mode, train_head=True):
    """Add the adapters / LoRA branches and freeze everything else.

    MUST run after any init_from checkpoint load: LoRA wrapping renames
    state-dict keys (conv1.weight -> conv1.base.weight), so injecting first
    would make the pretrained weights land nowhere.

    train_head=False is used by a staged recipe's phase 1, where the recipe
    says the regression head takes no gradient at all.

    transfer.keep_peft (set only by main.py's two-stage stage 2, default
    False): the model already carries the stage-1 adapters/LoRA, restored by
    align_model_to_ckpt, and they keep training instead of being replaced.
    """
    a = sec(cfg, "arch")
    kw = peft_cfg(cfg, ft_mode)
    keep = bool(_g(cfg, "transfer", "keep_peft", False))
    if ft_mode == "adapter":
        if keep and has_adapters(model):
            logging.info("keep_peft: training the checkpoint's adapters")
        else:
            remove_adapters(model)
            inject_adapters(model, **kw)
        return freeze_for_adapter_training(
            model,
            train_head=train_head,
            train_bn_stats=bool(a.get("adapter_train_bn_stats", False)),
        )
    if keep and has_lora(model):
        logging.info("keep_peft: training the checkpoint's LoRA branches")
    else:
        remove_lora(model)
        inject_lora(model, **kw)
    return freeze_for_lora_training(
        model, train_head=train_head, train_bn_stats=bool(a.get("lora_train_bn_stats", False))
    )


def align_model_to_ckpt(model, ck):
    """Give `model` the same shape as a checkpoint before loading it.

    A checkpoint written by an adapter/LoRA run carries extra (and, for LoRA,
    renamed) keys. Injecting the recorded configuration first is what lets those
    weights land; without it every adapter tensor would silently show up as
    'missing' and the run would restart from an identity-initialised branch.
    Plain checkpoints carry neither key and are unaffected.
    """
    for ft_mode, key in (("adapter", "adapter_cfg"), ("lora", "lora_cfg")):
        saved = ck.get(key)
        if saved is None:
            continue
        logging.info("checkpoint carries %s=%s — injecting before load", key, saved)
        if ft_mode == "adapter":
            remove_adapters(model)
            inject_adapters(model, **saved)
        else:
            remove_lora(model)
            inject_lora(model, **saved)

    # Δz WIDTH. Every load below is strict=False, so a checkpoint whose fuser
    # concatenated (arch.xattn_superset=False, Δz = 2*embed_dim) loaded into a
    # model whose fuser does not would drop the head and the RnC projector as
    # 'missing' and silently train a randomly-initialised head on top of the
    # transferred encoder. Caught here instead, by name.
    want = getattr(model, "dz_dim", None)
    sd = ck.get("state_dict", {})
    w = sd.get("head.net.0.weight", sd.get("head.gates.0.0.weight"))
    if want is not None and w is not None and w.dim() == 2 and w.shape[1] != want:
        raise ValueError(
            f"checkpoint head expects Δz of width {w.shape[1]} but this model "
            f"builds {want}. The two runs disagree on arch.xattn_superset "
            f"(False concatenates, giving 2*embed_dim). Rebuild with the same "
            f"setting, or start from a checkpoint written by a matching arm."
        )


# --------------------------------------------------------------------------- #
# Staged training (Rank-N-Contrast, Zha et al.)
# --------------------------------------------------------------------------- #
def staged_spec(cfg):
    """The phase list for this run, or None for a single-objective run.

    cfg["loss"]["staged"] holds the recipe name (e.g. 'R2_stage'); the recipe
    itself lives in losses.STAGED_LOSS_MODES so the objective definition stays
    in the losses module with every other objective.
    """
    name = _g(cfg, "loss", "staged", None)
    if not name:
        return None
    if name not in STAGED_LOSS_MODES:
        raise ValueError(
            f'cfg["loss"]["staged"]={name!r} is not a known '
            f"staged recipe; known: {sorted(STAGED_LOSS_MODES)}"
        )
    spec = STAGED_LOSS_MODES[name]

    # cfg["loss"]["stage_limit"] = N runs only the FIRST N phases. Truncating
    # here rather than in _fit_staged is deliberate: eval_loss_mode() calls
    # staged_spec() independently, so a run stopped after the RnC stage is
    # scored under the RnC loss instead of under a stage-2 objective that never
    # ran. _phase_epochs then gives the surviving phase(s) the whole budget.
    limit = _g(cfg, "loss", "stage_limit", None)
    if limit is not None:
        limit = int(limit)
        if not 1 <= limit <= len(spec):
            raise ValueError(
                f"loss.stage_limit={limit} is out of range for the "
                f"{len(spec)}-phase recipe {name!r} (expected 1..{len(spec)})."
            )
        spec = spec[:limit]
    return spec


def eval_loss_mode(cfg):
    """Which loss the reported train/val/test numbers are computed under.

    For a staged run this must be the LAST phase's objective: the model that
    gets evaluated is the stage-2 model, and scoring it under stage 1's ranking
    loss would report a number that has nothing to do with its predictions.
    """
    spec = staged_spec(cfg)
    if spec is None:
        return _g(cfg, "loss", "loss_mode")
    return spec[-1]["loss_mode"]


def eval_lambda_overrides(cfg):
    """Auxiliary weights the eval loss must be built with, or None.

    build_loss(cfg, ...) takes its lambdas from cfg["loss"], where lambda_rnc
    defaults to 0.0 — fine while every recipe's FINAL phase is a regression
    phase carrying no lambda_* keys. It stops being fine as soon as the final
    phase is a representation phase (loss.stage_limit, or a recipe ending in
    'rnc'): RCELoss rejects a term its mode names with a non-positive
    weight, so eval would raise instead of scoring the model it just trained.

    Precedence matches _fit_staged's per-phase resolution: cfg wins, the
    recipe's value is only the default for a weight cfg leaves at zero/unset.
    """
    spec = staged_spec(cfg)
    if spec is None:
        return None
    return _phase_lambdas(cfg, spec[-1], zero_unnamed=False)


def _phase_epochs(cfg, spec):
    """Epoch/patience budget per phase.

    optim.stage_epochs / optim.stage_patience, when given, are per-phase lists
    aligned with the recipe. Otherwise the total optim.epochs budget is split
    with 60% to the representation stage: stage 1 is where the hard problem is
    (it has to build the ordering from scratch), while stage 2 fits a small
    head on frozen features and converges quickly.
    """
    o = sec(cfg, "optim")
    epochs = o.get("epochs", 100)
    patience = o.get("patience", 15)
    per_phase = o.get("stage_epochs")
    per_pat = o.get("stage_patience")
    n = len(spec)

    if per_phase is None:
        if n == 2:
            e1 = max(1, int(round(0.6 * epochs)))
            per_phase = [e1, max(1, epochs - e1)]
        else:
            per_phase = [max(1, epochs // n)] * n
    # A scalar, or a single value from `--stage_epochs 400` (nargs="+" always
    # yields a list, so a lone value arrives as [400]), means the same budget
    # for every phase.
    if isinstance(per_phase, (int, float)):
        per_phase = [per_phase] * n
    elif len(per_phase) == 1:
        per_phase = list(per_phase) * n
        logging.warning(
            "optim.stage_epochs had one value; using %s for all %d "
            "phases. Pass one per phase (--stage_epochs 400 100) "
            "to split them.",
            per_phase,
            n,
        )
    if len(per_phase) != n:
        raise ValueError(
            f"optim.stage_epochs={list(per_phase)} has {len(per_phase)} entries "
            f"for a {n}-phase recipe. Pass one value per phase "
            f"(--stage_epochs 400 100), a single value for all phases, or "
            f"fractions of --epochs (--stage_epochs 0.8 0.2)."
        )

    # Float entries are FRACTIONS of optim.epochs, so --epochs sets the budget
    # and the config only fixes the split ([0.8, 0.2] tracks --epochs). Ints
    # stay absolute, so an existing [50, 50] means what it always did.
    if per_phase and all(isinstance(x, float) for x in per_phase):
        total = sum(per_phase) or 1.0
        per_phase = [max(1, int(round(epochs * x / total))) for x in per_phase]

    if per_pat is None:
        per_pat = [patience] * n
    if isinstance(per_pat, (int, float)):
        per_pat = [per_pat] * n
    elif len(per_pat) == 1:
        per_pat = list(per_pat) * n
    if len(per_pat) != n:
        # Unchecked before, so a short list only surfaced later as an
        # IndexError on patience_per[i] partway through the run.
        raise ValueError(
            f"optim.stage_patience={list(per_pat)} has {len(per_pat)} entries "
            f"for a {n}-phase recipe."
        )

    # optim.stage_patience_grace (--stage_patience_grace, advanced), one value
    # per phase: the early-stop counter is held at 0 up to and including that
    # epoch, while checkpoint selection and the scheduler run normally. Unset
    # = no grace in any phase.
    grace = [0] * n
    per_grace = o.get("stage_patience_grace")
    if per_grace is not None:
        if isinstance(per_grace, (int, float)):
            per_grace = [per_grace] * n
        elif len(per_grace) == 1:
            per_grace = list(per_grace) * n
        if len(per_grace) != n:
            raise ValueError(
                f"optim.stage_patience_grace={list(per_grace)} has "
                f"{len(per_grace)} entries for a {n}-phase recipe."
            )
        grace = [int(g) for g in per_grace]
    return list(per_phase), list(per_pat), grace


def _ranksim_warmup(cfg, epochs):
    """Epochs over which lambda_ranksim ramps to its target, or 0 (off).

    loss.ranksim_warmup_epochs; precedence config_fixed < overlay < CLI, the same
    chain _rnc_warmup uses. R9 is joint (one phase), so unlike the RnC ramp there
    is no phase to inspect: the term is either in the loss or it is not.
    """
    n = _g(cfg, "loss", "ranksim_warmup_epochs", None)
    if not n:
        return 0
    n = int(n)
    if n >= epochs:
        raise ValueError(
            f"loss.ranksim_warmup_epochs={n} is out of range for a {epochs}-epoch "
            f"phase: the ramp would never reach full weight."
        )
    return n


def _rnc_warmup(cfg, phase, epochs):
    """Epochs over which lambda_rnc ramps to its target in `phase`, or 0 (off).

    loss.rnc_warmup_epochs; precedence config_fixed < overlay < --rnc_warmup_epochs.

    Only a phase whose mode names 'rnc' ALONGSIDE another term can warm up. In an
    rnc-only phase (R2_stage stage 1) lambda_rnc multiplies the entire loss, so
    ramping it is a plain lr rescale and would mean something quite different
    from what it means in R6_stage's 'rnc_recon'.
    """
    n = _g(cfg, "loss", "rnc_warmup_epochs", None)
    if not n:
        return 0
    n = int(n)
    terms = terms_of(phase["loss_mode"])
    if "rnc" not in terms:
        return 0  # e.g. the predictor phase — nothing to ramp, and a
        # warning there would fire on every staged run
    if len(terms) == 1:
        logging.warning(
            "loss.rnc_warmup_epochs=%d IGNORED for phase %r (loss_mode=%r): the "
            "ramp needs 'rnc' next to another term, as in R6_stage's "
            "'rnc_recon'.",
            n,
            phase["name"],
            phase["loss_mode"],
        )
        return 0
    if not 1 <= n <= epochs:
        raise ValueError(
            f"loss.rnc_warmup_epochs={n} is out of range for phase "
            f"{phase['name']!r}, which runs {epochs} epochs: lambda_rnc reaches "
            f"its target at epoch {n}, so no full-weight epoch would run and the "
            "phase would have no eligible best checkpoint."
        )
    return n


def _phase_batch_sizes(cfg, spec):
    """Per-phase batch size from optim.stage_batch_size, or None if unset.

    None means every phase uses optim.batch_size — no loader is rebuilt and the
    run is identical to one recorded before this option existed.

    Worth having its own knob because in RnC the batch IS the contrastive set:
    n fixes both the number of negatives per anchor and the loss scale (the
    no-information value grows like log(n/2)), so the representation stage and
    the predictor stage have genuinely different optima. Zha et al. train the
    representation at 256 and the predictor at 64.

    Accepts a scalar or one value per phase, like optim.stage_epochs.
    """
    o = sec(cfg, "optim")
    per = o.get("stage_batch_size")
    if per is None:
        return None
    n = len(spec)
    if isinstance(per, (int, float)):
        per = [per] * n
    per = [int(x) for x in per]
    # As with stage_epochs, `--stage_batch_size 256` arrives as [256] and means
    # the same batch size for every phase.
    if len(per) == 1:
        per = per * n
    if len(per) != n:
        raise ValueError(
            f"optim.stage_batch_size={per} has {len(per)} entries for a "
            f"{n}-phase recipe. Pass one value per phase "
            f"(--stage_batch_size 256 64) or a single value for all phases."
        )
    # rnc_loss returns exactly 0.0 below n=3, so such a phase would train on
    # nothing at all rather than merely training badly.
    if any(x < 3 for x in per):
        raise ValueError(
            f"optim.stage_batch_size={per} contains a batch size below 3; the "
            "RnC term is identically zero there, so the phase would have no "
            "gradient."
        )
    return per


def _phase_lambdas(cfg, phase, zero_unnamed=True):
    """Auxiliary weights for one recipe phase.

    PRECEDENCE: cfg["loss"]["lambda_*"] (YAML / CLI / a tuner trial) wins; the
    recipe's own value is only the DEFAULT for a weight the config leaves at
    zero/unset (0/unset means "not chosen here": RCELoss rejects a term its
    mode names with a non-positive weight, so it cannot mean "off"). With
    zero_unnamed, a term this phase does not name never inherits a weight from
    cfg. eval_lambda_overrides passes zero_unnamed=False, as it always did.
    """
    loss_cfg = sec(cfg, "loss")
    lam = {k: loss_cfg.get(k) or v for k, v in phase.items() if k.startswith("lambda_")}
    if zero_unnamed:
        lam.update({k: 0.0 for k in ("lambda_rnc", "lambda_recon") if k not in lam})
    return lam or None


_TRAINABLE_FT = {"encoder": "stage_encoder", "predictor": "stage_predictor", "full": "full"}
_TRAINABLE_STAGE = {"encoder": "stage1", "predictor": "stage2"}


def _phase_optimizer(cfg, model, mode, phase, loss_fn):
    """Freeze / unfreeze for one recipe phase and build its optimizer.

    mode 'full' / 'auto_rgn_ft': the recipe's own trainable set
    (stage_encoder / stage_predictor / full). RGN builds its own per-tensor
    optimizer afterwards, so the one returned here is only the freeze side
    effect for that mode.
    mode adapter / lora: phase 1 injects the branches and trains ONLY those
    (+ the reconstruction path of a recon phase, since inject_peft freezes the
    decoder too) under the ranking loss; the head stays frozen, which is the
    recipe's rule for its representation stage. Phase 2 is the ordinary
    predictor stage: freeze_encoder() sweeps up the injected parameters with
    the trunk, so the head probes a fixed representation exactly as in a plain
    staged run.
    """
    name, trainable = phase["name"], phase["trainable"]
    if mode in PEFT_MODES:
        if trainable == "encoder":
            inject_peft(cfg, model, mode, train_head=False)
            opt = build_optimizer(model, cfg, mode, loss_fn)
            if "recon" in terms_of(phase["loss_mode"]) and model.with_decoder:
                dec = list(model.decoder.parameters()) + list(model.recon_proj.parameters())
                for prm in dec:
                    prm.requires_grad = True
                lr = opt.param_groups[0]["lr"]
                opt.add_param_group({"params": dec, "lr": lr, "_base_lr": lr})
            return opt
        if trainable == "predictor":
            return build_optimizer(model, cfg, "stage_predictor", loss_fn)
        raise ValueError(
            f"phase {name!r}: trainable={trainable!r} is not supported with "
            f"ft_mode={mode!r} (expected 'encoder' or 'predictor'). A "
            "'full' phase would retrain the trunk the PEFT mode exists to "
            "keep frozen."
        )
    ft = _TRAINABLE_FT.get(trainable)
    if ft is None:
        raise ValueError(
            f"phase {name!r}: trainable={trainable!r} "
            "(expected 'encoder', 'predictor' or 'full')"
        )
    opt = build_optimizer(model, cfg, ft, None if mode == "auto_rgn_ft" else loss_fn)
    # A stage-2 phase whose loss names recon keeps the decoder trainable
    # (R6_stage_dec, 26 Oct 2026); stage_predictor froze it together with the
    # encoder. Plain full mode only, as in the original full-mode staged fit.
    if (
        mode == "full"
        and trainable == "predictor"
        and "recon" in terms_of(phase["loss_mode"])
        and model.with_decoder
    ):
        dec = list(model.decoder.parameters()) + list(model.recon_proj.parameters())
        for prm in dec:
            prm.requires_grad = True
        lr = opt.param_groups[0]["lr"]
        opt.add_param_group({"params": dec, "lr": lr, "_base_lr": lr})
    return opt


def _run_phases(
    cfg,
    model,
    loaders,
    target_mean,
    target_std,
    device,
    phase_prefix,
    mode="full",
    epoch_callback=None,
    out_dir=None,
):
    """Runs the ordered phases of a staged recipe (Rank-N-Contrast, Zha et al.) under `mode`.

    The fine-tuning mode `mode` is 'full' (pretraining / full transfer),
    'adapter' / 'lora' (PEFT, see _phase_optimizer) or 'auto_rgn_ft' (RGN once
    per phase, restricted to that phase's trainable set and loss).

    Each phase has its OWN loss and its own trainable set. The best state of a
    phase is loaded before the next one starts, so stage 2 always probes the
    best representation stage 1 found rather than whatever the last epoch left.

    Early stopping is per phase and on that phase's own validation loss:
    stage 1's val loss is the RnC loss, NOT comparable to stage 2's L1, so a
    single global 'best val' over both phases would be meaningless. The
    (best_state, best_val, history) triple returned is the FINAL phase's; its
    best_val is the one comparable to every other run's reported val loss.
    """
    spec = staged_spec(cfg)
    o, r = sec(cfg, "optim"), sec(cfg, "rgn")
    rgn = mode == "auto_rgn_ft"
    grad_clip = o.get("grad_clip", None)
    warmup_epochs = o.get("warmup_epochs", 0)
    epochs_per, patience_per, grace_per = _phase_epochs(cfg, spec)
    # RGN has its own epoch loop (surgical.run_auto_rgn_ft): no per-phase
    # batch size, scheduler, grace or live checkpoint there.
    bs_per = None if rgn else _phase_batch_sizes(cfg, spec)
    base_bs = get_or(o, "batch_size", 128)

    def _bs(i):
        return bs_per[i] if bs_per else base_bs

    logging.info(
        "[%s] STAGED %s | %d phases: %s",
        phase_prefix,
        "training" if mode == "full" else mode,
        len(spec),
        " -> ".join(
            f"{p['name']}({p['loss_mode']}, trains {p['trainable']}, "
            f"{e} ep" + ("" if rgn else f", bs {_bs(i)}") + ")"
            for i, (p, e) in enumerate(zip(spec, epochs_per))
        ),
    )

    history, best_state, best_val = [], None, None

    # The Optuna-style callback is driven ONLY from the final phase, because
    # stage 1's val loss is a ranking loss on a different scale. The epoch is
    # offset by the earlier phases' budget so two trials report at the same
    # step even if their stage-1 stopped early.
    offset = sum(epochs_per[:-1])

    def _final_phase_cb(epoch, val_loss, metrics=None):
        if epoch_callback is not None:
            epoch_callback(offset + epoch, val_loss, metrics)

    for i, phase in enumerate(spec):
        name, trainable = phase["name"], phase["trainable"]
        loss_fn = build_loss(
            cfg, device, loss_mode=phase["loss_mode"], lambda_overrides=_phase_lambdas(cfg, phase)
        )
        loss_fn.set_target_stats(target_mean, target_std)
        if rgn and getattr(loss_fn, "rnc_views", 1) >= 2:
            # run_auto_rgn_ft's loop never builds the two-view batch that RnC with
            # rnc_views >= 2 needs (every 2-view run crashed on "no 'z_views'", 25 Sep
            # 2026). RGN is view-agnostic: the RnC phase of an auto_rgn_ft TRANSFER
            # uses the single-view RnC.
            logging.info(
                "[%s/%s] auto_rgn_ft: RnC rnc_views %d -> 1 for this transfer "
                "(the RGN loop builds no two-view batch)",
                phase_prefix,
                name,
                loss_fn.rnc_views,
            )
            loss_fn.rnc_views = 1

        opt = _phase_optimizer(cfg, model, mode, phase, loss_fn)
        stage = _TRAINABLE_STAGE.get(trainable)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        warm = _rnc_warmup(cfg, phase, epochs_per[i])

        if rgn:
            logging.info(
                "[%s/%s] auto_rgn_ft | loss=%s | trainable=%s (%s params) "
                "| %d epochs, patience %d",
                phase_prefix,
                name,
                phase["loss_mode"],
                trainable,
                f"{n_train:,}",
                epochs_per[i],
                patience_per[i],
            )
            st, vr, h = run_auto_rgn_ft(
                model,
                loaders["train"],
                loaders["val"],
                device,
                loss_fn,
                unpack_delta_batch,
                target_mean,
                target_std,
                epochs=epochs_per[i],
                base_lr=o.get("lr"),
                weight_decay=o.get("weight_decay", 0.0),
                patience=patience_per[i],
                n_batches=r.get("rgn_n_batches", 5),
                bn_lr_scale=r.get("rgn_bn_lr_scale", 1.0),
                head_lr_scale=r.get("rgn_head_lr_scale", 1.0),
                run_epoch_fn=run_epoch,
                phase_prefix=f"{phase_prefix}/{name}",
                log_report=(trainable != "encoder"),
                optim_cfg=o,
                optim_stage=stage,
                rnc_warmup_epochs=warm,
            )
            steps = None
        else:
            # Per-phase batch size. The VAL loader is rebuilt too, not just
            # train: a ranking loss is measured on batch composition, so scoring
            # stage 1 at the base batch size while training it at another would
            # report a number on a different scale (the no-information value
            # alone moves like log(n/2)).
            ldrs = loaders
            if bs_per is not None and _bs(i) != base_bs:
                ldrs = rebuild_loaders_for_batch_size(cfg, loaders, _bs(i), device)
            # The scheduler spans the POST-ramp epochs: it is held while
            # lambda_rnc ramps (see train_loop), so a cosine built over the full
            # budget would stop short of its floor. warm=0 leaves the budget as is.
            sch, needs = build_scheduler(opt, cfg, max(1, epochs_per[i] - warm), stage=stage)
            # steps/epoch is logged because SubjectIIDBatchSampler sets
            # num_batches = n_segments // batch_size: raising the batch size buys
            # proportionally FEWER optimizer steps at a fixed epoch budget. That
            # confound has to be visible when comparing batch sizes.
            steps = getattr(ldrs["sampler"], "num_batches", None)
            logging.info(
                "[%s/%s] %sloss=%s | trainable=%s (%s params) | lr=%.2e "
                "| %d epochs, patience %d | bs %d, %s steps/epoch",
                phase_prefix,
                name,
                "" if mode == "full" else f"{mode} | ",
                phase["loss_mode"],
                trainable,
                f"{n_train:,}",
                opt.param_groups[0]["lr"],
                epochs_per[i],
                patience_per[i],
                _bs(i),
                f"{steps:,}" if steps else "?",
            )
            if warm:
                logging.info(
                    "[%s/%s] RnC warmup: lambda_rnc ramps to %.4g over the "
                    "first %d epochs; patience and checkpoint selection "
                    "start at epoch %d",
                    phase_prefix,
                    name,
                    loss_fn.lambda_rnc,
                    warm,
                    warm,
                )
            st, vr, h = train_loop(
                model,
                opt,
                sch,
                loss_fn,
                ldrs["train"],
                ldrs["val"],
                target_mean,
                target_std,
                device,
                unpack_delta_batch,
                epochs_per[i],
                patience_per[i],
                f"{phase_prefix}/{name}",
                needs_metric=needs,
                grad_clip=grad_clip,
                warmup_epochs=warmup_epochs if i == 0 else 0,
                patience_grace=grace_per[i],
                rnc_warmup_epochs=warm,
                epoch_callback=(
                    _final_phase_cb if i == len(spec) - 1 and epoch_callback is not None else None
                ),
                live_dir=out_dir,
                ckpt_stem=f"last_{name}",
                resume=_g(cfg, "runtime", "resume", False),
                save_best_resume=_g(cfg, "runtime", "save_best_resume", False),
            )

        for rec in h:
            rec["stage"] = name
            rec["stage_index"] = i
            rec["stage_loss_mode"] = phase["loss_mode"]
            if not rgn:
                # Recorded so an RnC curve can be read against its own log(n/2)
                # baseline without re-deriving n from the config.
                rec["stage_batch_size"] = _bs(i)
                rec["steps_per_epoch"] = steps
        history.extend(h)

        # EVERY phase, representation ones included, hands over the weights of
        # its BEST epoch to the next one.
        model.load_state_dict(st)
        best_state, best_val = st, vr

    if mode not in PEFT_MODES:
        # Leave the model unfrozen so downstream (checkpoint reload, transfer)
        # behaves like any other run. A PEFT run is deliberately NOT unfrozen:
        # its trunk is meant to stay exactly as pretrained, and the saved state
        # dict is read back by eval on this same model object.
        for p in model.parameters():
            p.requires_grad = True
    return best_state, best_val, history


def _fit_staged_lp(
    cfg,
    model,
    loaders,
    target_mean,
    target_std,
    device,
    phase_prefix,
    epoch_callback=None,
    out_dir=None,
):
    """Runs the linear probe of a staged recipe's checkpoint.

    Freeze/train exactly as the recipe's own final (predictor) phase does, so a
    learned fuser stays frozen with the encoder rather than leaking into the
    'probe' as it would under the generic lp path. Runs the full
    optim.epochs/patience budget: there is only one phase here, not the recipe's
    split.
    """
    phase = staged_spec(cfg)[-1]
    o = sec(cfg, "optim")
    epochs = o.get("epochs", 100)
    patience = o.get("patience", 15)
    loss_fn = build_loss(
        cfg, device, loss_mode=phase["loss_mode"], lambda_overrides=_phase_lambdas(cfg, phase)
    )
    loss_fn.set_target_stats(target_mean, target_std)

    opt = build_optimizer(model, cfg, "stage_predictor", loss_fn)
    sch, needs = build_scheduler(opt, cfg, epochs, stage="stage2")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(
        "[%s] staged lp | loss=%s | trainable=predictor (%s params) " "| %d epochs, patience %d",
        phase_prefix,
        phase["loss_mode"],
        f"{n_train:,}",
        epochs,
        patience,
    )

    best_state, best_val, history = train_loop(
        model,
        opt,
        sch,
        loss_fn,
        loaders["train"],
        loaders["val"],
        target_mean,
        target_std,
        device,
        unpack_delta_batch,
        epochs,
        patience,
        phase_prefix,
        needs_metric=needs,
        grad_clip=o.get("grad_clip", None),
        epoch_callback=epoch_callback,
        live_dir=out_dir,
        resume=_g(cfg, "runtime", "resume", False),
        save_best_resume=_g(cfg, "runtime", "save_best_resume", False),
    )

    for p in model.parameters():
        p.requires_grad = True
    return best_state, best_val, history


# --------------------------------------------------------------------------- #
# Phase dispatch (incl. RGN)
# --------------------------------------------------------------------------- #
def run_phase(
    cfg,
    model,
    loaders,
    target_mean,
    target_std,
    device,
    loss_fn,
    ft_mode,
    phase_prefix,
    epoch_callback=None,
    out_dir=None,
):
    """Route to the right fine-tuning strategy.

    All branches return the same (best_state, best_val_result, history) triple. Zero-shot never
    reaches here (train() dispatches it to _fit_zeroshot).
    """
    tl, vl = loaders["train"], loaders["val"]
    o, r = sec(cfg, "optim"), sec(cfg, "rgn")
    epochs = o.get("epochs", 100)
    patience = o.get("patience", 15)

    # A staged recipe replaces the whole single-objective training run: the
    # phases ARE the schedule, so this is checked before the generic ft_mode
    # branches below. 'lp' probes the recipe's own final phase; 'auto_rgn_ft'
    # and the PEFT modes run the recipe phase by phase (_run_phases).
    # 'lp_gradual_ft' has no such mapping: progressive unfreezing is a
    # transfer-time schedule and R2_stage's phase 1 already IS a from-scratch
    # full-encoder stage, so the two don't compose.
    if staged_spec(cfg) is not None:
        if ft_mode == "lp":
            return _fit_staged_lp(
                cfg,
                model,
                loaders,
                target_mean,
                target_std,
                device,
                phase_prefix,
                epoch_callback=epoch_callback,
                out_dir=out_dir,
            )
        if ft_mode in ("full", "auto_rgn_ft") or ft_mode in PEFT_MODES:
            return _run_phases(
                cfg,
                model,
                loaders,
                target_mean,
                target_std,
                device,
                phase_prefix,
                mode=ft_mode,
                epoch_callback=epoch_callback,
                out_dir=out_dir,
            )
        raise ValueError(
            f'staged recipe cfg["loss"]["staged"]='
            f'{_g(cfg, "loss", "staged")!r} is incompatible with '
            f"ft_mode={ft_mode!r}: the recipe already decides what is "
            f'frozen in each phase. Use ft_mode="full" for pretraining, '
            f"or drop the staged recipe for this transfer mode."
        )

    if ft_mode == "auto_rgn_ft":
        return run_auto_rgn_ft(
            model,
            tl,
            vl,
            device,
            loss_fn,
            unpack_delta_batch,
            target_mean,
            target_std,
            epochs=epochs,
            base_lr=o.get("lr"),
            weight_decay=o.get("weight_decay", 0.0),
            patience=patience,
            n_batches=r.get("rgn_n_batches", 5),
            bn_lr_scale=r.get("rgn_bn_lr_scale", 1.0),
            head_lr_scale=r.get("rgn_head_lr_scale", 1.0),
            run_epoch_fn=run_epoch,
            phase_prefix=phase_prefix,
            optim_cfg=o,
        )
    if ft_mode == "lp_gradual_ft":
        return _lp_gradual_ft(
            cfg, model, tl, vl, target_mean, target_std, device, loss_fn, phase_prefix
        )

    ranksim_warm = 0
    rnc_warm = 0
    if ft_mode == "lp":
        terms = terms_of(eval_loss_mode(cfg))
        probe_mode = next((t for t in REGRESSION_TERMS if t in terms), "huber")
        if probe_mode != getattr(loss_fn, "loss_mode", None):
            logging.info(
                "[%s] linear probe: loss %s -> %s (auxiliary terms "
                "dropped; the encoder is frozen, so they have no "
                "parameters to shape)",
                phase_prefix,
                loss_fn.loss_mode,
                probe_mode,
            )
            loss_fn = build_loss(
                cfg,
                device,
                loss_mode=probe_mode,
                lambda_overrides={"lambda_rnc": 0.0, "lambda_dist": 0.0, "lambda_recon": 0.0},
            )
            loss_fn.set_target_stats(target_mean, target_std)
        opt = build_optimizer(model, cfg, "lp", loss_fn)
    elif ft_mode in PEFT_MODES:
        # Injection happens here, not in fit(), so it is guaranteed to run
        # after the init_from checkpoint has been loaded.
        inject_peft(cfg, model, ft_mode, train_head=True)
        opt = build_optimizer(model, cfg, ft_mode, loss_fn)
    elif ft_mode == "full":
        opt = build_optimizer(model, cfg, "full", loss_fn)
        ranksim_warm = _ranksim_warmup(cfg, epochs)
        # RnC WARMUP in a JOINT phase (R6 = huber_rnc_recon), the same ramp as
        # the staged phases: train_loop holds selection, patience and the
        # scheduler while lambda_rnc ramps, so the scheduler spans the post-ramp
        # epochs only. 0 (flag unset, or no 'rnc' next to another term) leaves
        # the budget exactly as before. Precedence as in _rnc_warmup:
        # config_fixed < overlay < --rnc_warmup_epochs.
        rnc_warm = _rnc_warmup(
            cfg, {"name": phase_prefix, "loss_mode": getattr(loss_fn, "loss_mode", None)}, epochs
        )
        if rnc_warm:
            logging.info(
                "[%s] RnC warmup: lambda_rnc ramps to %.4g over the first %d "
                "epochs; patience and checkpoint selection start at epoch %d",
                phase_prefix,
                loss_fn.lambda_rnc,
                rnc_warm,
                rnc_warm,
            )
    else:
        raise ValueError(
            f"unknown ft_mode {ft_mode!r} (full, lp, lp_gradual_ft, "
            f"auto_rgn_ft, adapter, lora, zeroshot)"
        )
    sch, needs = build_scheduler(opt, cfg, max(1, epochs - rnc_warm) if rnc_warm else epochs)
    return train_loop(
        model,
        opt,
        sch,
        loss_fn,
        tl,
        vl,
        target_mean,
        target_std,
        device,
        unpack_delta_batch,
        epochs,
        patience,
        phase_prefix,
        needs_metric=needs,
        grad_clip=o.get("grad_clip", None),
        warmup_epochs=o.get("warmup_epochs", 0),
        ranksim_warmup_epochs=ranksim_warm,
        rnc_warmup_epochs=rnc_warm,
        epoch_callback=epoch_callback,
        live_dir=out_dir,
        resume=_g(cfg, "runtime", "resume", False),
        save_best_resume=_g(cfg, "runtime", "save_best_resume", False),
    )


# --------------------------------------------------------------------------- #
# Fit variants
# --------------------------------------------------------------------------- #
def _save_predictions(path, res, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {k: res[k] for k in ("preds", "targets", "uids", "subjs", "dataset_ids") if k in res}
    if extra:
        payload.update(extra)
    np.savez(path, **payload)


def _target_cols(cfg, base):
    return tuple(
        getattr(base, "target_cols", _g(cfg, "data", "target_cols", ("delta_sbp", "delta_dbp")))
    )


def _pred_extras(train_baselines, target_cols):
    """The baseline arrays written next to every predictions .npz."""
    return {
        "train_target_mean": np.asarray(train_baselines["train_target_mean"]),
        "train_target_median": np.asarray(train_baselines["train_target_median"]),
        "target_cols": np.asarray(target_cols),
    }


def _load_init(model, path, tag, device=None):
    """Loads a checkpoint into `model` and returns the checkpoint dict.

    The load is strict=False after aligning adapter / LoRA shapes. `device` moves the
    model after the alignment, which zero-shot needs because injection creates modules
    on the CPU.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    align_model_to_ckpt(model, ck)
    if device is not None:
        model.to(device)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    logging.info(
        "[%s] loaded %s (missing=%d unexpected=%d)", tag, path, len(missing), len(unexpected)
    )
    return ck


def compute_train_baselines(train_ds, target_cols=("delta_sbp", "delta_dbp"), targets=None):
    """Train-set zero / mean / median baselines and their MAEs, as written to summary.json."""
    t = _targets_of(train_ds) if targets is None else np.asarray(targets)
    mean, median = t.mean(0), np.median(t, 0)
    stats = {
        "target_cols": list(target_cols),
        "n_train": int(len(t)),
        "n_subjects": int(len(np.unique(train_ds.packed_subject_ids[train_ds.rows]))),
        "train_target_mean": mean.tolist(),
        "train_target_median": median.tolist(),
        "train_target_std": t.std(0).tolist(),
        "train_target_abs_mean": np.abs(t).mean(0).tolist(),
        "train_target_abs_median": np.median(np.abs(t), 0).tolist(),
        "mae_zero_train": np.abs(t).mean(0).tolist(),
        "mae_mean_train": np.abs(t - mean).mean(0).tolist(),
        "mae_median_train": np.abs(t - median).mean(0).tolist(),
    }
    for i, c in enumerate(target_cols):
        logging.info(
            "  %-14s train baseline MAE | zero=%.2f mean=%.2f median=%.2f",
            c,
            stats["mae_zero_train"][i],
            stats["mae_mean_train"][i],
            stats["mae_median_train"][i],
        )
    return stats


def fit(
    cfg,
    base,
    train_rows,
    val_rows,
    test_rows,
    out_dir,
    device,
    init_from=None,
    ft_mode="full",
    tag="R1",
    epoch_callback=None,
):
    """Single stratified subject-disjoint holdout."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_cols = _target_cols(cfg, base)

    train_rows, val_rows, test_rows = apply_baseline_exclusion(
        cfg, base, train_rows, val_rows, test_rows
    )

    loaders = build_loaders(cfg, base, train_rows, val_rows, test_rows, device)
    train_ds = loaders["datasets"]["train"]
    t_train = train_ds.targets()  # gathered once; used five times below

    model = build_model(cfg).to(device)
    # For a staged run this is the FINAL phase's objective (see eval_loss_mode):
    # the per-phase losses are built inside _fit_staged, and this one only ever
    # scores the finished model, so train/val/test losses stay comparable with
    # every other run's.
    loss_fn = build_loss(
        cfg, device, loss_mode=eval_loss_mode(cfg), lambda_overrides=eval_lambda_overrides(cfg)
    )

    if init_from:
        _load_init(model, init_from, tag)

    # --target abs: the head is standardised with the absolute [SBP, DBP] it is trained
    # on; t_train stays delta for the baselines and summaries below.
    if loss_fn.absolute_target:
        if not hasattr(train_ds, "reference_bp"):
            raise ValueError(f"[{tag}] --target abs is implemented for the 10 s dataset only")
        stats_targets = t_train + train_ds.reference_bp()
    else:
        stats_targets = t_train
    target_mean, target_std = compute_target_stats(stats_targets, device)
    logging.info("[%s] target mean=%s std=%s", tag, target_mean.tolist(), target_std.tolist())

    # The dist term histograms in mmHg, so it needs the standardization it must
    # undo. Harmless for R1/R2, required for R3/R4.
    loss_fn.set_target_stats(target_mean, target_std)
    # After the init_from load above, so a source run's stats cannot overwrite
    # this run's. No-op outside anchor mode.
    model.set_target_stats(target_mean, target_std)
    # Same treatment for UFusion's 'sbp_b' term: whole-split stats from THIS
    # run's train set, mirroring target_mean/std. No-op for every other fusion.
    if getattr(model, "needs_sbp_b", False):
        sm, ss = train_ds.baseline_sbp_stats()
        model.set_sbp_b_stats(sm, ss)
        logging.info("[%s] sbp_b (baseline SBP) mean=%.2f sd=%.2f", tag, sm, ss)
    if getattr(model, "needs_dbp_b", False):
        dm, dsd = train_ds.baseline_dbp_stats()
        model.set_dbp_b_stats(dm, dsd)
        logging.info("[%s] dbp_b (baseline DBP) mean=%.2f sd=%.2f", tag, dm, dsd)
    if "dist" in loss_fn.terms:
        rc = _g(cfg, "loss", "rank_channel", 0)
        loss_fn.fit_dist(t_train[:, rc], batch_size=_g(cfg, "optim", "batch_size"))

    # LDS: the weights describe THIS phase's training labels (source split when
    # pretraining, the target's split when fine-tuning), so they are refitted
    # per fit() call. Written into cfg as well, because the staged trainer
    # builds its per-phase losses from cfg, not from this loss_fn.
    if _g(cfg, "loss", "reg_weighting", "none") == "lds":
        ld, rc = sec(cfg, "loss"), _g(cfg, "loss", "rank_channel", 0)
        kw = dict(
            bin_width=ld.get("lds_bin_width", 1.0),
            ks=ld.get("lds_ks", 5),
            sigma=ld.get("lds_sigma", 2.0),
            reweight=ld.get("lds_reweight", "inv"),
            max_weight=ld.get("lds_max_weight"),
        )
        edges, w = lds_weight_table(t_train[:, rc], **kw)
        cfg.setdefault("loss", {})["lds_table"] = [edges.tolist(), w.tolist()]
        loss_fn.fit_lds(t_train[:, rc], **kw)
        loss_fn.to(device)  # the freshly fitted table must follow the loss

    train_baselines = compute_train_baselines(train_ds, target_cols=target_cols, targets=t_train)

    if _g(cfg, "runtime", "diagnose_rgn", False):
        diagnose_rgn(
            model,
            loaders["train"],
            device,
            loss_fn,
            unpack_delta_batch,
            target_mean,
            target_std,
            n_batches=_g(cfg, "rgn", "rgn_n_batches", 5),
        )
        return None

    best_state, best_val, history = run_phase(
        cfg,
        model,
        loaders,
        target_mean,
        target_std,
        device,
        loss_fn,
        ft_mode,
        tag,
        epoch_callback=epoch_callback,
        out_dir=out_dir,
    )

    model.load_state_dict(best_state)

    # Train predictions ALWAYS written — report derives baselines from these.
    tr = run_epoch(
        model,
        loaders["train_eval"],
        device,
        loss_fn,
        target_mean,
        target_std,
        unpack_delta_batch,
        desc=f"[{tag}] train eval",
    )
    _save_predictions(
        out_dir / "train_predictions.npz", tr, _pred_extras(train_baselines, target_cols)
    )

    te = run_epoch(
        model,
        loaders["test"],
        device,
        loss_fn,
        target_mean,
        target_std,
        unpack_delta_batch,
        desc=f"[{tag}] test eval",
    )
    _save_predictions(
        out_dir / "test_predictions.npz", te, _pred_extras(train_baselines, target_cols)
    )

    if best_val is not None:
        _save_predictions(out_dir / "val_predictions.npz", best_val)

    # Only when resuming: a fresh run into the same out_dir is a rerun and
    # SHOULD replace history.json. phase=None here (train_loop already merged
    # per phase), so a phase that did not run at all this time is recovered too.
    if history and _g(cfg, "runtime", "resume", False):
        history = _merge_history(out_dir / "history.json", history)

    ckpt = {
        "state_dict": best_state,
        "target_mean": target_mean.cpu(),
        "target_std": target_std.cpu(),
        "cfg": cfg,
    }
    # Record the injection shape so align_model_to_ckpt can rebuild it on load;
    # without it the extra (and, for LoRA, renamed) tensors would come back as
    # 'missing' and silently reset to their identity initialisation.
    if ft_mode in PEFT_MODES:
        ckpt[f"{ft_mode}_cfg"] = peft_cfg(cfg, ft_mode)
    # --save_best_resume: everything needed to continue from the best epoch (optimizer,
    # scheduler, lr, RNG, early-stop state, history), taken from the final phase.
    if _g(cfg, "runtime", "save_best_resume", False):
        resume_state = latest_best_resume(out_dir)
        if resume_state is not None:
            ckpt["resume"] = resume_state
    torch.save(ckpt, out_dir / "best.pt")

    if history:
        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "phase_tag": tag,
                    "best_epoch": min(range(len(history)), key=lambda i: history[i]["val_loss"])
                    + 1,
                    "per_epoch": history,
                },
                f,
                indent=2,
                default=_json_default,
            )

    summary = _make_summary(
        tag,
        te,
        train_ds,
        cv_slug="stratified",
        target_cols=target_cols,
        train_baselines=train_baselines,
    )
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    logging.info(
        "[%s] TEST mae | %s",
        tag,
        " ".join(f"{c}={v:.2f}" for c, v in zip(channel_keys(target_cols), te["mae"])),
    )
    return {
        "best_val_loss": float(best_val["loss"]) if best_val else float("nan"),
        "best_val_mae": [float(x) for x in (best_val["mae"] if best_val else [np.nan, np.nan])],
        "test_mae": [float(x) for x in te["mae"]],
        "test_loss": float(te["loss"]),
        "ckpt": str(out_dir / "best.pt"),
        "summary": summary,
    }


def fit_kfold(cfg, base, rows, out_dir, device, k=5, init_from=None, ft_mode="full", tag="R1"):
    """Subject-disjoint k-fold. Each fold: (k-2)/k train, 1/k val, 1/k test."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subj = np.asarray(base.packed_subject_ids[rows])
    folds = kfold_subject_folds(subj, k, _g(cfg, "runtime", "seed", 42))
    logging.info(
        "[%s] %d-fold subject-disjoint CV | %d subjects, %d rows",
        tag,
        k,
        sum(len(f) for f in folds),
        len(rows),
    )

    pooled, fold_metrics = [], []
    for i in range(k):
        test_subj = folds[i]
        val_subj = folds[(i + 1) % k]
        train_subj = np.concatenate([folds[j] for j in range(k) if j not in (i, (i + 1) % k)])

        tr_rows = rows[np.isin(subj, train_subj)]
        va_rows = rows[np.isin(subj, val_subj)]
        te_rows = rows[np.isin(subj, test_subj)]
        logging.info(
            "[%s] fold %d/%d | train=%d val=%d test=%d rows",
            tag,
            i + 1,
            k,
            len(tr_rows),
            len(va_rows),
            len(te_rows),
        )

        res = fit(
            cfg,
            base,
            tr_rows,
            va_rows,
            te_rows,
            out_dir / f"fold{i}",
            device,
            init_from=init_from,
            ft_mode=ft_mode,
            tag=f"{tag}/fold{i}",
        )
        if res is None:
            continue
        fold_metrics.append(res)
        d = np.load(out_dir / f"fold{i}" / "test_predictions.npz")
        pooled.append({kk: d[kk] for kk in d.files})

    if not pooled:
        return None

    merged = {
        kk: np.concatenate([p[kk] for p in pooled])
        for kk in pooled[0]
        if pooled[0][kk].ndim >= 1 and all(kk in p for p in pooled)
    }
    np.savez(out_dir / "test_predictions.npz", **merged)

    te = {
        "preds": merged["preds"],
        "targets": merged["targets"],
        "subjs": merged.get("subjs"),
        "uids": merged.get("uids"),
        "loss": float(np.mean([m["test_loss"] for m in fold_metrics])),
    }
    err = te["preds"] - te["targets"]
    te.update({"mae": np.abs(err).mean(0), "me": err.mean(0), "sd": err.std(0, ddof=1)})

    target_cols = _target_cols(cfg, base)
    summary = _make_summary(tag, te, None, cv_slug=f"kfold{k}", target_cols=target_cols)
    summary["per_fold"] = [
        {"fold": i, "test_mae": m["test_mae"], "best_val_mae": m["best_val_mae"]}
        for i, m in enumerate(fold_metrics)
    ]
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    logging.info(
        "[%s] %d-fold POOLED mae | %s",
        tag,
        k,
        " ".join(f"{c}={v:.2f}" for c, v in zip(channel_keys(target_cols), te["mae"])),
    )
    return {
        "test_mae": [float(x) for x in te["mae"]],
        "test_loss": te["loss"],
        "best_val_mae": list(np.mean([m["best_val_mae"] for m in fold_metrics], 0)),
        "best_val_loss": float(np.mean([m["best_val_loss"] for m in fold_metrics])),
        "summary": summary,
    }


def fit_loso(cfg, base, rows, out_dir, device, init_from=None, ft_mode="full", tag="R1"):
    """Leave-one-subject-out."""
    subj = np.asarray(base.packed_subject_ids[rows])
    uniq = np.unique(subj)
    logging.info("[%s] LOSO over %d subjects", tag, len(uniq))
    return fit_kfold(
        cfg, base, rows, out_dir, device, k=len(uniq), init_from=init_from, ft_mode=ft_mode, tag=tag
    )


def _fit_zeroshot(cfg, base, test_rows, out_dir, device, init_from, tag):
    """Load a pretrained checkpoint and evaluate on `test_rows`.

    No training, no train/val splits, no loss fitting. target_mean/std come from the checkpoint
    (using target stats would leak label info).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_cols = _target_cols(cfg, base)

    if not init_from:
        raise ValueError(f"[{tag}] zeroshot requires init_from")
    model = build_model(cfg).to(device)
    # A PEFT checkpoint (e.g. a two-stage stage-1 adapter run) needs its
    # branches injected first, or they load as 'unexpected' and are dropped.
    ck = _load_init(model, init_from, tag, device=device)
    if ck.get("target_mean") is None or ck.get("target_std") is None:
        raise ValueError(
            f"[{tag}] zeroshot checkpoint {init_from} has no " f"target_mean/target_std"
        )

    target_mean = ck["target_mean"].to(device)
    target_std = ck["target_std"].to(device)
    logging.info(
        "[%s] target mean=%s std=%s (from ckpt)", tag, target_mean.tolist(), target_std.tolist()
    )

    loss_fn = build_loss(
        cfg, device, loss_mode=eval_loss_mode(cfg), lambda_overrides=eval_lambda_overrides(cfg)
    )
    loss_fn.set_target_stats(target_mean, target_std)
    model.set_target_stats(target_mean, target_std)
    if "dist" in loss_fn.terms:
        logging.info(
            "[%s] zeroshot: Dist term inactive (no train split to " "fit histogram from)", tag
        )

    test_ds = base.subset(test_rows)
    test_loader = DataLoader(
        test_ds,
        batch_size=_g(cfg, "optim", "batch_size"),
        shuffle=False,
        num_workers=_g(cfg, "runtime", "num_workers", 0),
        pin_memory=(device.type == "cuda"),
        collate_fn=delta_collate,
    )

    te = run_epoch(
        model,
        test_loader,
        device,
        loss_fn,
        target_mean,
        target_std,
        unpack_delta_batch,
        desc=f"[{tag}] test eval",
    )

    # Baseline for reporting: checkpoint's target_mean stands in for the
    # (nonexistent) train mean. Reports that divide by baseline error still
    # get a meaningful number rather than NaN.
    tm = target_mean.detach().cpu().numpy()
    train_baselines = {"train_target_mean": tm, "train_target_median": tm}

    _save_predictions(
        out_dir / "test_predictions.npz", te, _pred_extras(train_baselines, target_cols)
    )

    summary = _make_summary(
        tag, te, None, cv_slug="zeroshot", target_cols=target_cols, train_baselines=train_baselines
    )
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    logging.info(
        "[%s] ZEROSHOT TEST mae | %s",
        tag,
        " ".join(f"{c}={v:.2f}" for c, v in zip(channel_keys(target_cols), te["mae"])),
    )

    return {
        "best_val_loss": float("nan"),
        "best_val_mae": [float("nan")] * len(target_cols),
        "test_mae": [float(x) for x in te["mae"]],
        "test_loss": float(te["loss"]),
        "ckpt": init_from,  # no new ckpt written
        "summary": summary,
    }


def channel_keys(target_cols):
    """Returns the bare channel names of `target_cols`, e.g. 'delta_sbp' -> 'sbp'.

    report_after_run.py keys stratum blocks on 'sbp'/'dbp', so the summary uses the
    bare channel name ('baseline_*' becomes 'base_*').
    """
    return [c.replace("delta_", "").replace("baseline_", "base_") for c in target_cols]


def _make_summary(
    tag,
    te,
    train_ds,
    cv_slug="stratified",
    target_cols=("delta_sbp", "delta_dbp"),
    train_baselines=None,
):
    del train_ds  # kept for call symmetry with the fit_* callers
    err = te["preds"] - te["targets"]
    subjs = te.get("subjs")
    block = {}
    for name, col in zip(channel_keys(target_cols), range(err.shape[1])):
        e = err[:, col]
        block[name] = {
            "mae": float(np.abs(e).mean()),
            "me": float(e.mean()),
            "sd": float(e.std(ddof=1)) if len(e) > 1 else float("nan"),
            "rmse": float(np.sqrt((e**2).mean())),
        }
    out = {
        "train_name": tag,
        "cv_slug": cv_slug,
        "target_cols": list(target_cols),
        "n_subjects": int(np.unique(subjs).size) if subjs is not None else 0,
        "pooled_test": {"all": {"n": int(len(err)), **block}},
    }
    if train_baselines is not None:
        out["train_baselines"] = train_baselines
    return out


def _json_default(x):
    return x.tolist() if hasattr(x, "tolist") else float(x)


# --------------------------------------------------------------------------- #
# Top-level dispatcher
# --------------------------------------------------------------------------- #
def train(
    cfg,
    base,
    rows,
    out_dir,
    device,
    init_from=None,
    ft_mode="full",
    tag="R1",
    split_fn=None,
    epoch_callback=None,
):
    """Picks the evaluation protocol by subject count.

    N <  loso_thr   → LOSO
    N <  kfold_thr  → k-fold
    else            → single stratified holdout
    """
    if ft_mode == "zeroshot":
        return _fit_zeroshot(cfg, base, rows, out_dir, device, init_from, tag)

    n_subj = len(np.unique(base.packed_subject_ids[rows]))
    sp = sec(cfg, "split")
    protocol = protocol_for(cfg, n_subj)
    if protocol == "loso":
        logging.info("[%s] N=%d < %d → LOSO", tag, n_subj, sp.get("n_min_subj_loso", 10))
        return fit_loso(cfg, base, rows, out_dir, device, init_from, ft_mode, tag)
    if protocol == "kfold":
        n_kfold = sp.get("n_kfold", 5)
        logging.info(
            "[%s] N=%d < %d → %d-fold CV", tag, n_subj, sp.get("n_min_subj_holdout", 25), n_kfold
        )
        return fit_kfold(
            cfg,
            base,
            rows,
            out_dir,
            device,
            k=n_kfold,
            init_from=init_from,
            ft_mode=ft_mode,
            tag=tag,
        )

    if split_fn is None:
        raise ValueError(
            "holdout path needs a split_fn " "(stratify_by_subjects / stratify_by_datasets)"
        )

    tr_rows, va_rows, te_rows = split_fn(rows)
    return fit(
        cfg,
        base,
        tr_rows,
        va_rows,
        te_rows,
        out_dir,
        device,
        init_from=init_from,
        ft_mode=ft_mode,
        tag=tag,
        epoch_callback=epoch_callback,
    )
