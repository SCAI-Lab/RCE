"""Entry point for RCE-BP (formerly main_rce.py).

Three INDEPENDENT axes, swept as a product:
  --loss_modes   R1..R5   which loss terms are active
  --fusion       how g(z_e, z_b) combines the branches

--exclude_baseline_rows {none,train,all} drops each subject's own baseline
template from the event rows; it lands in cfg["data"] and is applied per split
by train.apply_baseline_exclusion.

CONFIG MODEL
------------
config_fixed.yaml is NESTED (data:/split:/arch:/loss:/optim:/transfer:/runtime:
/rgn:). It is the single source of construction/run defaults. Assembly order,
lowest -> highest precedence:

    config_fixed.yaml  <  --config file(s)  <  encoder_type preset (papagei, tang)
      <  --resnet_depth preset  <  explicit CLI flags

The assembled NESTED cfg is the source of truth. Because train.py and
the dataset loaders still read FLAT args (args.epochs, args.lr, args.split_mode, ...),
main FLATTENS every cfg leaf back onto the args Namespace after assembly, so
both the nested-cfg consumers (build_model/build_loss) and the flat consumers
see the same values. Remove the flatten step once train.py is fully on cfg.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

# Module globals rebound by prepare_args -> use_dataset (training/datasets.py);
# the default binding keeps `import main` working for callers that set them
# themselves (MorVaDE_extended, latent_eval).
from rce.training.dataset_10sec import RCE10sDataset
from rce.training.dataset_10sec import make_split_fn as window_split_fn
from rce.training.dataset_new import ID_BITS, RCEDataset, make_split_fn
from rce.training.datasets import resolve_dataset
from rce.training.losses import (
    EXPERIMENT_TO_LOSS,
    LAMBDA_KEYS,
    LOSS_DEFAULT_LAMBDAS,
    STAGED_LOSS_MODES,
    recipe_terms,
)
from rce.training.train import protocol_for
from rce.training.train import train as train_fn
from rce.utils import (
    DEPTH_PRESETS,
    ENCODER_PRESETS,
    FIXED_CONFIG,
    assemble_cfg,
    flatten_cfg_onto_args,
    is_pooled_store,
    list_config_sections,
)

# lr schedulers build_scheduler knows (train.py). cosine_updown, cosine_plateau,
# onecycle, step, exp and poly were removed on 2026-10-21: no finished run used them.
SCHEDULERS = ["none", "cosine", "cosine_warm", "cosine_rnc", "plateau"]
# '<label>_<suffix>' selects how the regression term is weighted (losses.RCELoss)
_SUFFIX_WEIGHTING = (("_lds", "lds"), ("_focal", "focal_r"), ("_macro", "macro_strata"))


# --------------------------------------------------------------------------- #
def _apply_loss_mode(args, loss_mode):
    """Set ONLY the loss configuration. Fusion and transfer_mode untouched."""
    args.loss_mode = EXPERIMENT_TO_LOSS[loss_mode]
    defaults = LOSS_DEFAULT_LAMBDAS[args.loss_mode]
    # A lambda set by a tuned OVERLAY counts as explicit too, but only for a
    # term the mode actually names. Without the first half the table silently
    # replaced the tuning (_parse_with_explicit only scans sys.argv, so a yaml
    # value was never "explicit"); without the second half a mode would inherit
    # a stray weight for a term it does not run, e.g. R1 carrying the overlay's
    # lambda_rnc. assemble_cfg records which keys the overlay actually set.
    from_overlay = getattr(args, "overlay_loss_keys", None) or set()
    # Every phase's terms count as named: a staged recipe's args.loss_mode is
    # only its FIRST phase, so a weight for a LATER phase (R3_stage's stage-2
    # lambda_dist) used to be reset even when passed as --lambda_dist.
    terms = recipe_terms(args.loss_mode, loss_mode)
    for k, v in defaults.items():
        named = k[len("lambda_") :] in terms
        if named and (getattr(args, f"_{k}_explicit", False) or k in from_overlay):
            continue
        setattr(args, k, v)

    # Staged recipes (R2_stage) are not a term list — they are an ordered pair
    # of phases, so the R-label selects a recipe NAME that train.staged_spec
    # looks up. Written on EVERY label, not just the staged ones: sweeping
    # R2_stage then R3 in one process must not leave the recipe set, or R3
    # would silently train as two phases.
    args.staged = loss_mode if loss_mode in STAGED_LOSS_MODES else None

    # '<label>_lds' turns on LDS sample weighting of the regression term
    # (Yang et al. 2021) in place of the Dist term. Written on EVERY label, like
    # the staged recipe above, so sweeping R5_lds and then R5 in one process
    # cannot leave the weighting on.
    args.reg_weighting = next(
        (w for suf, w in _SUFFIX_WEIGHTING if loss_mode.endswith(suf)), "none"
    )

    # keep the nested cfg's loss section in sync so build_loss(cfg) sees it
    loss_cfg = args.cfg.setdefault("loss", {})
    loss_cfg["loss_mode"] = args.loss_mode
    loss_cfg["staged"] = args.staged
    for k in LAMBDA_KEYS:
        loss_cfg[k] = getattr(args, k)
    loss_cfg["reg_weighting"] = args.reg_weighting
    if args.staged:
        spec = STAGED_LOSS_MODES[args.staged]
        logging.info(
            "[%s] STAGED recipe | %s",
            loss_mode,
            " -> ".join(f"{p['name']}({p['loss_mode']}, trains {p['trainable']})" for p in spec),
        )
        limit = getattr(args, "stage_limit", None)
        if limit is not None and limit < len(spec):
            logging.warning(
                "[%s] stage_limit=%d: only %s will run; %s never runs, so the "
                "reported val/test loss is phase %r's objective, NOT a "
                "regression metric.",
                loss_mode,
                limit,
                [p["name"] for p in spec[:limit]],
                [p["name"] for p in spec[limit:]],
                spec[limit - 1]["loss_mode"],
            )
    logging.info(
        "[%s] loss_mode=%s | lambda_R=%.3g lambda_D=%.3g lambda_M=%.3g",
        loss_mode,
        args.loss_mode,
        args.lambda_rnc,
        args.lambda_dist,
        args.lambda_recon,
    )
    return args


# Per-cohort facts for TRANSFER loads, in one place.
#   prepr      the only store the cohort exists as (a postpr store,
#              utils.setup_dataset_paths prefix branch "znorm_subj_padded_*"); a cohort
#              listed with it always loads that store, whatever --target_prepr_mode says.
#              Every other cohort (pulseDB, aurora_*, vitalDB) keeps --target_prepr_mode.
#   batch_size overrides optim.batch_size for transfers INTO the cohort (restored after).
#              32: 12 subjects -> 11 train per fold keeps the one-segment-per-subject sampler.
#   read_from / minus   a "reduced" stage-1 cohort = `read_from`'s store with every subject
#              of `minus` removed. Aurora subject ids name the same person in aurora_lab and
#              aurora_amb (all 479 shared ids agree on age/gender/BMI). Never pair stores
#              from different cohorts: several ship dataset_id 0, so raw ids collide.
COHORTS = {
    "aurora_lab_reduced": dict(read_from="aurora_lab", minus="aurora_amb"),
}
PREPR_BY_DATASET = {k: v["prepr"] for k, v in COHORTS.items() if "prepr" in v}
BATCH_SIZE_BY_DATASET = {k: v["batch_size"] for k, v in COHORTS.items() if "batch_size" in v}
REDUCED_TARGETS = {k: (v["read_from"], v["minus"]) for k, v in COHORTS.items() if "minus" in v}


def load_base(args, dataset, out_dir):
    """The dataset `dataset` is loaded as for args.stage.

    Inside main() the object is cached on args.base_cache (per dataset / stage / window root) and
    reused by every transfer mode and loss mode, then closed at the end; external callers
    (MorVaDE_extended, latent_eval) get a fresh object.
    """
    cache = getattr(args, "base_cache", None)
    key = (dataset, args.stage, getattr(args, "window_root", None))
    if cache is not None and key in cache:
        return cache[key]
    a = argparse.Namespace(**vars(args))
    a.dataset = dataset
    a.source_dataset = dataset
    a.out_dir = out_dir

    if args.stage == "pretraining":
        a.prepr_mode = args.source_prepr_mode
        holdout_datasets = args.source_holdout if is_pooled_store(a.prepr_mode) else []
    else:  # transfer
        a.prepr_mode = PREPR_BY_DATASET.get(dataset, args.target_prepr_mode)
        holdout_datasets = (
            list(dict.fromkeys(args.target_holdout + [args.source_dataset]))
            if is_pooled_store(a.prepr_mode)
            else []
        )
        # --target_modalities (23 Oct 2026): the target cohorts' input channels when they
        # differ from the source's (e.g. vitalDB ABP -> PPG). Unset = --modalities.
        if getattr(args, "target_modalities", None):
            a.modalities = list(args.target_modalities)

    # --window_root switches to the 10 s windows. The template dataset is still
    # built inside and supplies the split, the baselines and the subject ids.
    cls = RCE10sDataset if getattr(args, "window_root", None) else RCEDataset
    ds = cls(
        args=a,
        root_dir=args.root_dir,
        label_filter=args.label_filter,
        target_cols=tuple(args.target_cols),
        holdout_datasets=holdout_datasets,
    )
    ds.describe()
    if cache is not None:
        cache[key] = ds
    return ds


def _release_base(args, base):
    """Close `base` unless main() caches it (then main() closes it at the end)."""
    if getattr(args, "base_cache", None) is None:
        base.close()


def resolve_split_fn(args, base):
    """Returns the split function matching the store `args` selects.

    The 10 s window splitter (dataset_10sec.make_split_fn) when `args.window_root` is set,
    otherwise the module-level `make_split_fn` bound by use_dataset.
    """
    if getattr(args, "window_root", None):
        return window_split_fn(args, base)
    return make_split_fn(args, base)


def resolve_init_from(args, source, loss_mode):
    """Locate the source checkpoint for a transfer run.

    --stage transfer requires --source_dataset and --source_prepr_mode: a
    transfer result is defined by which source model it came from, and both
    are needed to name that model. --init_from stays as an escape hatch for a
    checkpoint outside this layout.
    """
    if getattr(args, "init_from", None):
        return Path(args.init_from), "explicit --init_from"

    missing = [
        f"--{n}" for n in ("source_dataset", "source_prepr_mode") if not getattr(args, n, None)
    ]
    if missing:
        raise SystemExit(f"--stage transfer requires {' and '.join(missing)}.")

    ckpt = Path(f"{args.out_dir}/a_pretraining/best.pt")
    if not ckpt.exists():
        raise SystemExit(
            f"no source checkpoint at {ckpt}\n"
            f"  loss_mode={loss_mode} source={source} "
            f"source_prepr_mode={args.source_prepr_mode}\n"
            f"Run --stage pretraining with the same --out_dir, "
            f"--source_dataset and --source_prepr_mode first."
        )
    return ckpt, f"{loss_mode}/{source}"


# --------------------------------------------------------------------------- #
def run_pretrain(args, loss_mode, source, device):
    """Pretrain one loss mode on `source` into <out_dir>/a_pretraining; returns its results dict."""
    out_dir = f"{args.out_dir}/a_pretraining"
    logging.info("=" * 72)
    logging.info(
        " PRETRAIN | loss=%s fusion=%s source=%s prepr_mode=%s holdout=%s",
        loss_mode,
        args.fusion,
        source,
        args.source_prepr_mode,
        args.source_holdout,
    )
    logging.info("=" * 72)

    # A reduced source (24 Oct 2026, user: aurora_lab-source pretraining must be
    # subject-disjoint from aurora_amb): read the full store, split it exactly as
    # the direct source run does, then drop every subject of the other store from
    # train/val/test -- the same rule as the two-stage --stage1_target
    # aurora_lab_reduced. The in-domain test is therefore a subset of the full-lab test.
    store, drop_from = REDUCED_TARGETS.get(source, (source, None))
    base = load_base(args, store, out_dir)
    split_fn = resolve_split_fn(args, base)
    if drop_from:
        exclude = _subjects_of(args, drop_from, out_dir)
        logging.info(
            "[%s] pretraining on %s minus the %d subjects of %s",
            source,
            store,
            len(exclude[1]),
            drop_from,
        )
        split_fn = _drop_subjects_after_split(split_fn, base, exclude, source)
    if getattr(args, "source_split", None):
        split_fn = _reassign_subjects_after_split(split_fn, base, args.source_split, source)
    if getattr(args, "source_oracle_split", False):
        split_fn = _oracle_split_after_split(split_fn, base, args.seed, source)
    if getattr(args, "source_subjects", None):
        split_fn = _keep_subjects_after_split(split_fn, base, args.source_subjects, source)
    # train.py is cfg-native: it takes the NESTED cfg, not the flat Namespace.
    # The dataset and split_fn are still flat-args, so they get `args`.
    res = train_fn(
        args.cfg,
        base,
        base.rows,
        out_dir,
        device,
        init_from=None,
        ft_mode="full",
        tag=f"{loss_mode}/{args.fusion}/{source}",
        split_fn=split_fn,
    )
    _release_base(args, base)
    if res:
        res["ckpt"] = res.get("ckpt") or f"{out_dir}/best.pt"
    return res


def run_transfer(
    args,
    loss_mode,
    source,
    target,
    transfer_mode,
    ckpt,
    device,
    out_dir=None,
    exclude_subjects=None,
):
    """Runs one transfer of the source checkpoint `ckpt` to `target` under `transfer_mode`.

    `out_dir` / `exclude_subjects` are used by run_two_stage only; the defaults
    give the plain b_transfer run.
    """
    out_dir = out_dir or f"{args.out_dir}/b_transfer/{target}/{transfer_mode}"

    logging.info("-" * 72)
    logging.info(
        " TRANSFER | loss=%s fusion=%s | %s -> %s | transfer_mode=%s",
        loss_mode,
        args.fusion,
        source,
        target,
        transfer_mode,
    )
    logging.info("-" * 72)

    # FINE-TUNING BUDGET. transfer.transfer_epochs / transfer_patience replace
    # optim.epochs / optim.patience for THIS phase only: a transfer starts from
    # a trained encoder and rarely needs the pretraining budget. null (the
    # config_fixed default) keeps optim.epochs, so every run recorded before
    # this option existed is unchanged. Precedence: config_fixed < overlay <
    # --transfer_epochs / --transfer_patience.
    #
    # Scoped (cfg_scope): the same cfg object is reused by the next transfer
    # mode, the next target and the next loss_mode's pretraining.
    with cfg_scope(args.cfg, "optim", "epochs", "patience", "stage_epochs", "batch_size") as (
        o,
        saved,
    ), cfg_scope(args.cfg, "data", "train_sampler"):
        return _run_transfer(
            args,
            loss_mode,
            source,
            target,
            transfer_mode,
            ckpt,
            device,
            out_dir,
            exclude_subjects,
            o,
            saved,
        )


def _run_transfer(
    args,
    loss_mode,
    source,
    target,
    transfer_mode,
    ckpt,
    device,
    out_dir,
    exclude_subjects,
    o,
    saved,
):
    t = args.cfg.get("transfer", {})
    if target in BATCH_SIZE_BY_DATASET:
        o["batch_size"] = BATCH_SIZE_BY_DATASET[target]
        logging.info(
            "[%s->%s] optim.batch_size %s -> %s for this transfer",
            source,
            target,
            saved["batch_size"],
            o["batch_size"],
        )

    for key, src in (("epochs", "transfer_epochs"), ("patience", "transfer_patience")):
        v = t.get(src)
        if v is None:
            continue
        # A value BELOW 1 is a fraction of the pretraining budget, the same
        # convention optim.stage_epochs uses: 0.5 (the default) gives transfer
        # half of --epochs and keeps tracking it. 1 or more is an absolute
        # count.
        v = max(1, int(round(saved[key] * v))) if 0 < v < 1 else int(v)
        logging.info(
            "[%s->%s] %s: optim.%s %s -> %s for this transfer",
            source,
            target,
            src,
            key,
            saved[key],
            v,
        )
        o[key] = v

    # STAGE SPLIT. A staged recipe divides the budget with optim.stage_epochs.
    # Absolute values ([32, 8]) would ignore the shorter transfer budget and
    # replay the pretraining schedule, so they are scaled by the same factor:
    # what carries over to transfer is the RATIO between the phases, not the
    # epoch counts. Fractions ([0.8, 0.2]) already track optim.epochs and are
    # left alone.
    se, e_old, e_new = saved["stage_epochs"], saved["epochs"], o.get("epochs")
    if se is not None and e_old and e_new and e_new != e_old:
        f = e_new / e_old
        if isinstance(se, (list, tuple)) and all(isinstance(x, int) for x in se):
            o["stage_epochs"] = [max(1, int(round(x * f))) for x in se]
        if o.get("stage_epochs") != se:
            logging.info(
                "[%s->%s] stage_epochs %s -> %s (same ratio, %d-epoch " "transfer budget)",
                source,
                target,
                se,
                o["stage_epochs"],
                e_new,
            )

    base = load_base(args, REDUCED_TARGETS.get(target, (target,))[0], out_dir)
    split_fn = resolve_split_fn(args, base)
    if exclude_subjects is not None:
        split_fn = _drop_subjects_after_split(split_fn, base, exclude_subjects, target)
    if getattr(args, "target_oracle_split", False):
        # Calibrated Aurora control: the target's fine-tuning split shares
        # subjects across train / val / test, as --source_oracle_split does for the source.
        split_fn = _oracle_split_after_split(
            split_fn, base, args.seed, target, flag="--target_oracle_split"
        )
    # A TRAIN split with FEWER SUBJECTS THAN THE BATCH SIZE cannot fill a
    # one-segment-per-subject batch, so it trains with a plain
    # shuffled loader (train.py _train_loader) and is saved as
    # <mode>_non_iid, never mixed with subject-IID runs. Zero-shot trains
    # nothing and keeps its name. The protocol mirrors train.train(): CV
    # below split.n_min_subj_holdout (at most n-1 train subjects), else the
    # holdout split's own train subjects.
    n_subj = len(np.unique(base.packed_subject_ids[base.rows]))
    if protocol_for(args.cfg, n_subj) != "holdout":
        n_train = n_subj - 1
    else:
        n_train = len(np.unique(base.packed_subject_ids[split_fn(base.rows)[0]]))
    # A train_sampler set by a --config overlay (train_shuffle) is kept across
    # the transfers; only the small-cohort override below is scoped to this
    # run (cfg_scope in run_transfer).
    if transfer_mode != "zeroshot" and n_train < o.get("batch_size", 128):
        out_dir = f"{out_dir}_non_iid"
        args.cfg.setdefault("data", {})["train_sampler"] = "shuffle"
        logging.info(
            "[%s->%s] %d train subjects < batch_size %d: plain " "shuffled train loader -> %s",
            source,
            target,
            n_train,
            o.get("batch_size", 128),
            out_dir,
        )
    res = train_fn(
        args.cfg,
        base,
        base.rows,
        out_dir,
        device,
        init_from=ckpt,
        ft_mode=transfer_mode,
        tag=f"{loss_mode}/{target}/{transfer_mode}",
        split_fn=split_fn,
    )
    _release_base(args, base)
    return res


@contextmanager
def cfg_scope(cfg, section, *keys):
    """Yield (cfg[section], {key: value before}) and put every key back on exit.

    the old value where it existed, nothing where it did not. Replaces the
    hand-written save / try / finally blocks around per-transfer overrides.
    """
    blk = cfg.setdefault(section, {})
    saved = {k: blk.get(k) for k in keys}
    present = {k for k in keys if k in blk}
    try:
        yield blk, saved
    finally:
        for k in keys:
            if k in present:
                blk[k] = saved[k]
            else:
                blk.pop(k, None)


# --------------------------------------------------------------------------- #
# Two-stage transfer (--stage1_target): source -> stage-1 cohort -> target
# --------------------------------------------------------------------------- #
def _raw_subjects(base, rows):
    """Returns (dataset_id, raw subject_id) per row.

    A packed id is dataset_id << ID_BITS | subject_id.
    """
    p = np.asarray(base.packed_subject_ids[rows], dtype=np.int64)
    return p >> ID_BITS, p & ((1 << ID_BITS) - 1)


def _subjects_of(args, dataset, out_dir):
    """Returns the (dataset_ids, raw subject ids) sets of every row `dataset` keeps.

    Kept rows are those that survive the dataset's usual filters.
    """
    base = load_base(args, dataset, out_dir)
    ds, sid = _raw_subjects(base, base.rows)
    _release_base(args, base)
    return set(np.unique(ds).tolist()), set(np.unique(sid).tolist())


def _drop_subjects_after_split(split_fn, base, exclude, name):
    """Wraps `split_fn` to split as usual, THEN drop the excluded subjects from each part.

    This way the reduced cohort keeps the full store's split (its test is a subset of the
    direct run's test).
    """
    ex_ds, ex_sid = exclude
    ex_sid = np.fromiter(ex_sid, dtype=np.int64)

    def wrapped(rows):
        ds, _ = _raw_subjects(base, rows)
        if set(np.unique(ds).tolist()) != ex_ds:
            raise SystemExit(
                f"[{name}] dataset ids {sorted(set(ds.tolist()))} "
                f"differ from the excluded store's {sorted(ex_ds)}"
            )
        out = []
        for part, r in zip(("train", "val", "test"), split_fn(rows)):
            r = np.asarray(r)
            drop = np.isin(_raw_subjects(base, r)[1], ex_sid)
            kept = r[~drop]
            logging.info(
                "[%s] %s: dropped %d/%d subjects (%d/%d rows) shared "
                "with the stage-2 target -> %d subjects remain",
                name,
                part,
                len(np.unique(base.packed_subject_ids[r[drop]])),
                len(np.unique(base.packed_subject_ids[r])),
                int(drop.sum()),
                len(r),
                len(np.unique(base.packed_subject_ids[kept])),
            )
            out.append(kept)
        return tuple(out)

    return wrapped


def _reassign_subjects_after_split(split_fn, base, split_file: str, name: str):
    """Wraps `split_fn` to split as usual, THEN re-assign rows by a saved subject split.

    --source_split (31 Oct 2026: PulseDB split A, where every vitalDB subject is in
    train or val). Every row moves to the part its subject holds in the file; each
    subject's delta baseline is unchanged. Rows of drawn subjects the file does not
    list are dropped and logged (8 Nov 2026: the split-A export misses one PulseDB
    MIMIC subject that today's loader keeps; the baselines' row files miss it too).

    Args:
        split_fn: The source split, rows -> (train, val, test).
        base: Source dataset (supplies packed_subject_ids).
        split_file: export_rce_rows.py .npz with <part>_subject (the raw-id
            encoding of --source_subjects), e.g.
            all_splits/seed_42/pulseDB_vitaltrainval/pulseDB_10s.npz.
        name: Source name for the log.

    Returns:
        The wrapped split function.

    Raises:
        SystemExit: A subject sits in two parts of the file.
    """
    z = np.load(split_file, allow_pickle=True)
    part_of: dict[int, int] = {}
    for k, part in enumerate(("train", "val", "test")):
        for s in np.unique(np.asarray(z[f"{part}_subject"], dtype=np.int64)).tolist():
            if s in part_of:
                raise SystemExit(f"[{name}] --source_split {split_file}: subject {s} in two parts")
            part_of[s] = k

    def wrapped(rows):
        drawn = np.concatenate([np.asarray(r) for r in split_fn(rows)])
        _, sid = _raw_subjects(base, drawn)
        missing = sorted(set(np.unique(sid).tolist()) - set(part_of))
        if missing:
            logging.warning(
                "[%s] --source_split %s: dropping %d drawn subjects not in the file "
                "(%d rows; ids %s)",
                name,
                Path(split_file).name,
                len(missing),
                int(np.isin(sid, missing).sum()),
                missing[:10],
            )
        part = np.fromiter(
            (part_of.get(s, -1) for s in sid.tolist()), dtype=np.int64, count=len(sid)
        )
        out = tuple(drawn[part == k] for k in range(3))
        for k, part_name in enumerate(("train", "val", "test")):
            logging.info(
                "[%s] --source_split %s: %s = %d subjects, %d rows",
                name,
                Path(split_file).name,
                part_name,
                len(np.unique(base.packed_subject_ids[out[k]])),
                len(out[k]),
            )
        return out

    return wrapped


def _oracle_split_after_split(
    split_fn, base, seed: int, name: str, flag: str = "--source_oracle_split"
):
    """Wraps `split_fn` to split as usual, THEN pool the rows and split each subject's rows.

    --source_oracle_split (8 Nov 2026, subject-oracle control): every subject's rows are
    shuffled (seeded by `seed`) and cut into train / val / test in the drawn split's row
    fractions, so every subject with at least three rows sits in all three parts. The row
    set is unchanged; only the subject-disjointness of the source split is given up.

    Args:
        split_fn: The source split, rows -> (train, val, test).
        base: Source dataset (supplies packed_subject_ids).
        seed: Run seed; the per-subject shuffle is drawn from it.
        name: Source name for the log.
        flag: The CLI flag named in the log (--target_oracle_split for the target split).

    Returns:
        The wrapped split function.
    """

    def wrapped(rows):
        drawn = [np.asarray(r) for r in split_fn(rows)]
        sizes = np.array([len(r) for r in drawn], dtype=np.float64)
        frac = np.cumsum(sizes / sizes.sum())[:2]
        pooled = np.concatenate(drawn)
        subj = np.asarray(base.packed_subject_ids[pooled], dtype=np.int64)
        rng = np.random.default_rng(seed)
        parts = ([], [], [])
        for s in np.unique(subj):
            r = rng.permutation(pooled[subj == s])
            cut = np.rint(frac * len(r)).astype(int)
            for k, chunk in enumerate(np.split(r, cut)):
                parts[k].append(chunk)
        out = tuple(np.sort(np.concatenate(p)) for p in parts)
        for k, part_name in enumerate(("train", "val", "test")):
            logging.info(
                "[%s] %s: %s = %d subjects, %d rows",
                name,
                flag,
                part_name,
                len(np.unique(base.packed_subject_ids[out[k]])),
                len(out[k]),
            )
        return out

    return wrapped


def _keep_subjects_after_split(split_fn, base, ids_file: str, name: str):
    """Wraps `split_fn` to split as usual, THEN keep only the listed subjects in each part.

    --source_subjects (26 Oct 2026: PulseDB source-size sweep). The subset's train/val/test
    are therefore subsets of the full run's.

    Args:
        split_fn: The source split, rows -> (train, val, test).
        base: Source dataset (supplies packed_subject_ids).
        ids_file: .npy of raw subject ids (the <split>_subject encoding of
            export_rce_rows.py), e.g. all_splits/seed_42/pulseDB_subjects/.
        name: Source name for the log.

    Returns:
        The wrapped split function.
    """
    keep = np.load(ids_file).astype(np.int64)

    def wrapped(rows):
        out = []
        for part, r in zip(("train", "val", "test"), split_fn(rows)):
            r = np.asarray(r)
            kept = r[np.isin(_raw_subjects(base, r)[1], keep)]
            logging.info(
                "[%s] --source_subjects %s: %s keeps %d/%d subjects (%d/%d rows)",
                name,
                Path(ids_file).name,
                part,
                len(np.unique(base.packed_subject_ids[kept])),
                len(np.unique(base.packed_subject_ids[r])),
                len(kept),
                len(r),
            )
            out.append(kept)
        return tuple(out)

    return wrapped


def run_two_stage(args, loss_mode, source, ckpt, device):
    """Per transfer mode m.

      stage 1   m on args.stage1_target, from the source checkpoint
                -> c_transfer/<stage1>/<m>/  (reused if best.pt exists)
      stage 2   per target: m from the stage-1 model (adapters/LoRA of stage
                1 keep training) -> c_transfer/<stage1>/<target>/<m>/
                and the stage-1 model zero-shot
                -> c_transfer/<stage1>/<target>/zeroshot_<m>/
    Each stage gets the usual transfer budget (transfer.transfer_epochs).
    """
    s1 = args.stage1_target
    root = Path(args.out_dir) / "c_transfer" / s1
    exclude = None
    targets = list(args.target_datasets)
    if s1 in REDUCED_TARGETS:
        drop_from = REDUCED_TARGETS[s1][1]
        # A reduced stage-1 cohort only feeds the store whose subjects it lost;
        # any other target (aurora_lab itself) is covered by the direct
        # b_transfer runs, so it is skipped here instead of failing the run.
        other = [t for t in targets if t != drop_from]
        if other:
            logging.info(
                "[%s] feeds only %s; skipping %s (direct b_transfer " "covers them)",
                s1,
                drop_from,
                other,
            )
        targets = [t for t in targets if t == drop_from]
        if not targets:
            raise SystemExit(
                f"--stage1_target {s1} only feeds {drop_from}; "
                f"got --target_datasets {args.target_datasets}"
            )
        exclude = _subjects_of(args, drop_from, str(root))
        logging.info("[%s] excluding the %d subjects of %s", s1, len(exclude[1]), drop_from)

    def done(d):
        # test_predictions.npz is written after the last epoch and the test
        # pass; best.pt alone also exists in an interrupted run. A small cohort
        # trains into <d>_non_iid (run_transfer).
        return any((Path(f"{d}{s}") / "test_predictions.npz").exists() for s in ("", "_non_iid"))

    # --stage1_mode fixes the stage-1 mode (e.g. full) for every stage-2 mode, as in
    # CNN_BiLSTM; unset = the original recipe, stage 1 in the same mode as stage 2.
    s1_fixed = getattr(args, "stage1_mode", None)
    # The finished DIRECT run b_transfer/<s1>/<m> is stage 1 whenever it exists, except
    # aurora_lab -> aurora_amb: every amb subject is in lab, so that model has seen the
    # stage-2 test subjects. Precedence: b_transfer/<s1>/<m> > c_transfer/<s1>/<m> > train.
    reuse_direct = not (s1 == "aurora_lab" and "aurora_amb" in targets)
    out = {}
    for tmode in args.transfer_modes:
        if tmode == "zeroshot":
            logging.info(
                "[%s] zeroshot trains nothing in stage 1; skipped "
                "(stage 2 zero-shots every stage-1 model)",
                s1,
            )
            continue
        m1 = s1_fixed or tmode
        s1_dir = root / m1
        s1_ckpt = s1_dir / "best.pt"
        direct = Path(args.out_dir) / "b_transfer" / s1 / m1
        if not (direct / "best.pt").exists():
            # a direct run into a cohort with few train subjects lives in <m1>_non_iid
            direct = Path(f"{direct}_non_iid")
        if reuse_direct and done(direct) and (direct / "best.pt").exists():
            s1_ckpt = direct / "best.pt"
            logging.info("[%s/%s] reusing the direct transfer as stage 1: %s", s1, m1, s1_ckpt)
            out.setdefault(s1, {})[m1] = {"ckpt": str(s1_ckpt), "reused": "b_transfer"}
        elif done(s1_dir) and s1_ckpt.exists():
            logging.info("[%s/%s] reusing finished stage-1 checkpoint %s", s1, m1, s1_ckpt)
            out.setdefault(s1, {})[m1] = {"ckpt": str(s1_ckpt), "reused": True}
        else:
            if s1_ckpt.exists():
                logging.info(
                    "[%s/%s] stage 1 was interrupted (best.pt but no "
                    "test predictions): training it again",
                    s1,
                    m1,
                )
            out.setdefault(s1, {})[m1] = run_transfer(
                args,
                loss_mode,
                source,
                s1,
                m1,
                ckpt,
                device,
                out_dir=str(s1_dir),
                exclude_subjects=exclude,
            )
        if not s1_ckpt.exists():
            raise SystemExit(
                f"[{s1}/{m1}] stage 1 wrote no {s1_ckpt}; stage 2 " f"would start from nothing"
            )
        for target in targets:
            # zero-shot of the stage-1 model is named after ITS mode (as CNN_BiLSTM), so a
            # fixed --stage1_mode is zero-shot once, not once per stage-2 mode
            d2, dz = root / target / tmode, root / target / f"zeroshot_{m1}"
            if done(d2):
                logging.info("[%s->%s/%s] stage 2 already finished: %s", s1, target, tmode, d2)
                r2 = {"skipped": str(d2)}
            else:
                with cfg_scope(args.cfg, "transfer", "keep_peft") as (t, _):
                    t["keep_peft"] = True
                    r2 = run_transfer(
                        args, loss_mode, s1, target, tmode, s1_ckpt, device, out_dir=str(d2)
                    )
            if getattr(args, "skip_zeroshot", False):
                out.setdefault(target, {})[tmode] = r2
                continue
            if done(dz):
                rz = {"skipped": str(dz)}
            else:
                rz = run_transfer(
                    args, loss_mode, s1, target, "zeroshot", s1_ckpt, device, out_dir=str(dz)
                )
            out.setdefault(target, {}).update({tmode: r2, f"zeroshot_{m1}": rz})
    return out


# Settings whose code was removed on 2026-10-21 (0 finished runs used them). config_fixed.yaml
# still lists them at these values, which reproduce what the code does now; any other value
# would be silently ignored, so _reject_removed_settings raises instead.
_REMOVED_SETTINGS = {
    ("arch", "stage1_fusion"): (None,),
    ("arch", "rnc_proj_dim"): (None,),
    ("arch", "rnc_normalize"): (None, False),
    ("arch", "morvade_style"): (None, False),
    ("arch", "xattn_superset"): (None, True),
    ("arch", "xattn_thin"): (None, False),
    ("arch", "xattn_token_width"): (None, "embed"),
    ("optim", "val_batch_sampler"): (None, "none"),
    ("optim", "sched_switch"): (None,),
}


def _reject_removed_settings(cfg: dict) -> None:
    """Raises SystemExit if cfg sets a removed setting to anything but its inert value."""
    bad = [
        f"{sec_name}.{key}={cfg[sec_name][key]!r}"
        for (sec_name, key), inert in _REMOVED_SETTINGS.items()
        if key in (cfg.get(sec_name) or {}) and cfg[sec_name][key] not in inert
    ]
    if bad:
        raise SystemExit(
            "removed settings (code deleted 2026-10-21) set in the config: "
            + ", ".join(bad)
            + ". Drop them, or run the pre-refactor RCE tree."
        )


# --------------------------------------------------------------------------- #
def prepare_args(
    args: argparse.Namespace, explicit_cli: Optional[set] = None
) -> argparse.Namespace:
    """Assembles the nested cfg and flattens it onto `args`.

    Both cfg-native consumers (train.py via args.cfg) and flat consumers (dataset_new.py,
    make_split_fn, load_base) then see consistent values. Flags the user typed on
    the CLI win over cfg, whether or not they're wired into CLI_OVERRIDE_MAP.
    """
    explicit_cli = explicit_cli or set()
    cfg = assemble_cfg(args, explicit_cli)
    _reject_removed_settings(cfg)
    flatten_cfg_onto_args(args, cfg, explicit_cli)
    use_dataset(args)
    return args


def use_dataset(args):
    """Binds main.RCEDataset / main.make_split_fn to the implementation the flags select.

    The implementation comes from training.datasets.resolve_dataset. Callers that rebind the
    two names afterwards (MorVaDE_extended, latent_eval) still win.
    """
    global RCEDataset, make_split_fn
    RCEDataset, make_split_fn, _ = resolve_dataset(args)


def _run_modes(args, device, results, do_pretrain, do_transfer):
    """Pretraining and/or transfers for every --loss_modes label, into `results`."""
    for loss_mode in args.loss_modes:
        _apply_loss_mode(args, loss_mode)
        results[loss_mode] = {}
        source = args.source_dataset[0]
        results[loss_mode][source] = {"pretrain": None, "transfer": {}}

        if do_pretrain:
            pre = run_pretrain(args, loss_mode, source, device)
            ckpt = pre.get("ckpt") if pre else None
            results[loss_mode][source]["pretrain"] = pre
        else:
            ckpt, how = resolve_init_from(args, source, loss_mode)
            logging.info("[%s] loading source checkpoint: %s (%s)", loss_mode, ckpt, how)
            logging.info(
                "[%s] source dataset %s (holdout: %s)", loss_mode, source, args.source_holdout
            )
            results[loss_mode][source]["init_from"] = str(ckpt)

        if do_transfer:
            args.stage = "transfer"
            if ckpt is None:
                raise SystemExit(
                    f"[{loss_mode}] no source checkpoint: pretraining returned none. "
                    f"Transfer from a randomly initialised encoder is not a transfer result."
                )
            if getattr(args, "stage1_target", None):
                results[loss_mode][source]["two_stage"] = run_two_stage(
                    args, loss_mode, source, ckpt, device
                )
            for target in ([] if getattr(args, "stage1_target", None) else args.target_datasets):
                for tmode in args.transfer_modes:
                    r = run_transfer(args, loss_mode, source, target, tmode, ckpt, device)
                    results[loss_mode][source]["transfer"].setdefault(target, {})[tmode] = r


def main(args: argparse.Namespace) -> None:
    # normalise list-valued run-identity that may arrive as scalars
    """Runs the whole experiment described by `args`.

    Pretraining and/or transfers run for every --loss_modes label; results.json is written
    under args.out_dir.
    """
    for name in (
        "source_dataset",
        "loss_modes",
        "transfer_modes",
        "target_datasets",
        "source_holdout",
        "target_holdout",
    ):
        v = getattr(args, name, None)
        if v is None:
            setattr(args, name, [])
        elif isinstance(v, str):
            setattr(args, name, [v])
    os.makedirs(args.out_dir, exist_ok=True)

    # reconfigure logging with the file handler now that out_dir is known
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(Path(args.out_dir) / "run.log"), logging.StreamHandler()],
    )

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_device}")
        torch.cuda.set_device(args.gpu_device)
    else:
        device = torch.device("cpu")
        logging.warning("CUDA unavailable — running on CPU")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    logging.info("device=%s", device)

    do_pretrain = bool(args.source_dataset) and args.stage == "pretraining"
    do_transfer = bool(args.target_datasets) and bool(args.transfer_modes)
    if not (do_pretrain or do_transfer):
        raise SystemExit("Give --source_dataset and/or --target_datasets.")

    # rank channel
    rank_col = getattr(args, "rank_col", None)
    if rank_col is None:
        args.rank_channel = 0
    else:
        if rank_col not in args.target_cols:
            raise SystemExit(f"rank_col {rank_col!r} not in target_cols " f"{args.target_cols}")
        args.rank_channel = args.target_cols.index(rank_col)
    args.n_outputs = len(args.target_cols)
    # keep cfg in sync for build_loss(cfg)
    args.cfg.setdefault("loss", {})["rank_channel"] = args.rank_channel
    args.cfg.setdefault("data", {})["target_cols"] = list(args.target_cols)
    # recompute_delta / anchor_mode / baseline_select / exclude_baseline_rows
    # reach cfg["data"] through CLI_OVERRIDE_MAP (typed) or config_fixed.yaml.
    ebr = args.cfg["data"]["exclude_baseline_rows"]
    if ebr != "none":
        logging.info("exclude_baseline_rows=%s", ebr)
    logging.info(
        "targets=%s | n_outputs=%d | rank_channel=%d (%s)",
        args.target_cols,
        args.n_outputs,
        args.rank_channel,
        args.target_cols[args.rank_channel],
    )
    # assemble_cfg ran before this run.log handler existed, so its [config]
    # lines only reached the terminal. Repeat where the config came from and
    # what the optimizer / scheduler / RnC settings resolved to, so run.log
    # alone answers "which config did this run load?".
    src = getattr(args, "config_sources", None) or {}
    logging.info("[config] fixed base: %s", src.get("fixed"))
    for ov, label in zip(
        src.get("overlays", []), src.get("overlay_sections", src.get("overlays", []))
    ):
        logging.info("[config] overlay: %s (= %s)", ov, label)
    if src.get("preset"):
        logging.info(
            "[config] encoder_type=%s preset: %s", src["preset"], ENCODER_PRESETS[src["preset"]]
        )
    if src.get("resnet_depth"):
        logging.info(
            "[config] resnet_depth=%s: %s", src["resnet_depth"], DEPTH_PRESETS[src["resnet_depth"]]
        )
    if src.get("missing_overlay"):
        logging.warning(
            "[config] NO TUNED OVERLAY (looked for %s); "
            "only config_fixed and any --config files apply",
            Path(src["missing_overlay"]).name,
        )
    logging.info(
        "[config] CLI overrides: %s",
        ", ".join(getattr(args, "cli_overrides", None) or []) or "none",
    )
    o, lo, ar = (args.cfg.get(k, {}) for k in ("optim", "loss", "arch"))
    logging.info(
        "[config] resolved | fusion=%s stage1_fusion=%s "
        "stage2_fusion=%s | optimizer=%s stage1=%s stage2=%s | "
        "scheduler=%s stage1=%s stage2=%s lr_patience=%s lr_factor=%s "
        "warmup_epochs=%s | lr=%s stage1_lr=%s "
        "stage2_lr=%s | weight_decay=%s grad_clip=%s | tau=%s "
        "rnc_proj_dim=%s rnc_normalize=%s | exclude_baseline_rows=%s",
        ar.get("fusion"),
        ar.get("stage1_fusion"),
        ar.get("stage2_fusion"),
        o.get("optimizer"),
        o.get("stage1_optimizer"),
        o.get("stage2_optimizer"),
        o.get("scheduler"),
        o.get("stage1_scheduler"),
        o.get("stage2_scheduler"),
        o.get("lr_patience"),
        o.get("lr_factor"),
        o.get("warmup_epochs"),
        o.get("lr"),
        o.get("stage1_lr"),
        o.get("stage2_lr"),
        o.get("weight_decay"),
        o.get("grad_clip"),
        lo.get("tau"),
        ar.get("rnc_proj_dim"),
        ar.get("rnc_normalize"),
        args.cfg["data"]["exclude_baseline_rows"],
    )
    # The full resolved config next to run.log (additive, 2026-10-21). Before
    # this, best.pt["cfg"] was the only complete record, and overlays passed by
    # process substitution (/dev/fd/N) could not be recovered at all.
    resolved = {
        "cfg": args.cfg,
        "config_sources": src,
        "cli_overrides": list(getattr(args, "cli_overrides", None) or []),
        "loss_modes": list(args.loss_modes),
    }
    with open(Path(args.out_dir) / "config_resolved.yaml", "w", encoding="utf-8") as f:
        # Path objects (e.g. runtime.out_dir) become strings; the cfg itself is untouched.
        yaml.safe_dump(
            json.loads(json.dumps(resolved, default=str)),
            f,
            sort_keys=False,
            default_flow_style=False,
        )

    results = {}
    # Each cohort's store is loaded once per invocation and shared by every
    # transfer mode and loss mode (load_base); closed before results are written.
    args.base_cache = {}
    try:
        _run_modes(args, device, results, do_pretrain, do_transfer)
    finally:
        for ds in args.base_cache.values():
            ds.close()
        del args.base_cache

    # a two-stage invocation writes next to its own outputs, so it never
    # overwrites the direct runs' results.json in the same out_dir
    out = (
        f"{args.out_dir}/c_transfer/{args.stage1_target}/results.json"
        if getattr(args, "stage1_target", None) and do_transfer
        else f"{args.out_dir}/results.json"
    )
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logging.info("wrote %s", out)

    logging.info("=" * 72)
    logging.info(" HEADLINE")
    logging.info("=" * 72)
    for loss_mode, per_key in results.items():
        for key, blk in per_key.items():
            if not isinstance(blk, dict):
                continue
            pre = blk.get("pretrain")
            if pre:
                logging.info(
                    "  %-3s %-24s pretrain  MAE sbp=%.2f dbp=%.2f", loss_mode, key, *pre["test_mae"]
                )
            for section, arrow in (("transfer", "->"), ("two_stage", "=>")):
                for tgt, modes in blk.get(section, {}).items():
                    for mode, r in modes.items():
                        if r and "test_mae" in r:
                            logging.info(
                                "  %-3s %-24s %s %-8s %-12s MAE sbp=%.2f " "dbp=%.2f",
                                loss_mode,
                                key,
                                arrow,
                                tgt,
                                mode,
                                *r["test_mae"],
                            )


# --------------------------------------------------------------------------- #
def parse_with_explicit(parser, argv=None):
    """Parses argv AND returns the set of dests the user actually typed.

    The CLI-override layer then only fires for flags genuinely passed (a flag sitting at
    its argparse default must not clobber a yaml value).

    One parser, parsed twice: the second pass with every default set to
    argparse.SUPPRESS leaves exactly the typed dests in the namespace. argv
    defaults to sys.argv[1:] (the exports used to rewrite sys.argv for this).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    actions = parser._actions  # pylint: disable=protected-access  # argparse has no public list
    saved = [(a, a.default) for a in actions]
    for a in actions:
        a.default = argparse.SUPPRESS
    try:
        explicit = set(vars(parser.parse_args(argv)))
    finally:
        for a, d in saved:
            a.default = d
    # per-loss-mode lambda defaults must not overwrite an explicitly set lambda
    for k in LAMBDA_KEYS:
        setattr(args, f"_{k}_explicit", k in explicit)
    return args, explicit


def build_parser() -> argparse.ArgumentParser:
    """The argparse parser of `python main.py`; every flag is documented in README.md."""
    p = argparse.ArgumentParser()
    # config plumbing
    p.add_argument("--fixed_config", default=FIXED_CONFIG)
    p.add_argument(
        "--config",
        nargs="+",
        default=None,
        help="Overlay sections of configs/overlays.yaml or configs/advanced.yaml "
        "(e.g. R2c_orig dist), or yaml files; applied in order after the "
        "auto arm overlay. 'config_<name>.yaml' still selects section <name>.",
    )
    p.add_argument(
        "--list_configs",
        action="store_true",
        help="Print every selectable --config section with its comment and exit.",
    )

    # Rare / legacy options. Presets for them live in configs/advanced.yaml
    # (python main.py --list_configs); the flags keep their historical names.
    adv = p.add_argument_group(
        "advanced options",
        "rarely needed; each has a preset in configs/advanced.yaml (--config <preset>)",
    )
    adv.add_argument(
        "--prepr_mode",
        type=str,
        default="all_merged",
        help="store of the pooled-source era; overwritten per cohort by "
        "--source_prepr_mode / --target_prepr_mode",
    )
    adv.add_argument(
        "--downsample_pulse",
        type=int,
        default=None,
        help="on-the-fly per-subject stratified downsampling of PulseDB "
        "(preset pulse_downsample_50); the ds50 store is the normal route",
    )
    adv.add_argument(
        "--source_holdout",
        nargs="*",
        default=["aurora", "ptt_ppg"],
        help="cohorts held out of a POOLED (merged) source store",
    )
    adv.add_argument(
        "--target_holdout",
        nargs="*",
        default=["pulseDB"],
        help="cohorts held out of a POOLED (merged) target store",
    )

    # run identity — consumed by main's loops, NOT routed through cfg
    p.add_argument("--source_dataset", type=str, default="all_merged")
    p.add_argument("--source_prepr_mode", type=str, default="all_merged")
    p.add_argument(
        "--source_split",
        default=None,
        help="Pretraining only: saved rows split (.npz of export_rce_rows.py, e.g. "
        "all_splits/seed_42/pulseDB_vitaltrainval/pulseDB_10s.npz); rows are re-assigned "
        "to train/val/test by their subject's part in the file, after the usual split "
        "and before --source_subjects. Unset = the drawn split.",
    )
    p.add_argument(
        "--target_oracle_split",
        action="store_true",
        help="Transfers only (calibrated target control, 25 Nov 2026): every target subject's "
        "rows are shuffled with --seed and cut into the target's train/val/test in the drawn "
        "split's row fractions, so the test subjects also contribute fine-tuning rows. Unset = "
        "subject-disjoint target parts.",
    )
    p.add_argument(
        "--source_oracle_split",
        action="store_true",
        help="Pretraining only (subject-oracle control): after the usual split and "
        "--source_split, every subject's rows are shuffled with --seed and cut into "
        "train/val/test in the drawn split's row fractions, so subjects overlap the "
        "parts; before --source_subjects. Unset = subject-disjoint parts.",
    )
    p.add_argument(
        "--source_subjects",
        default=None,
        help="Pretraining only: .npy of source subject ids (the "
        "<split>_subject encoding of export_rce_rows.py); "
        "train, val and test keep only these subjects, after "
        "the usual split. Unset = the full source.",
    )
    p.add_argument("--target_datasets", nargs="*", default="aurora_lab")
    p.add_argument("--target_prepr_mode", type=str, default="downsampled_50_per_subj")
    p.add_argument("--init_from", default=None)
    p.add_argument(
        "--skip_zeroshot",
        action="store_true",
        help="Two-stage transfer: skip the zero-shot evaluation of each "
        "stage-1 model on the target (zeroshot_<mode>). Default off.",
    )
    p.add_argument(
        "--stage1_target",
        default=None,
        help="Two-stage transfer: fine-tune each --transfer_modes "
        "mode on this cohort first, then on every "
        "--target_datasets entry (same mode, plus zero-shot of "
        "the stage-1 model), under <out_dir>/c_transfer/. "
        "Any cohort, or a reduced one: aurora_lab_reduced = "
        "aurora_lab with its usual split minus every aurora_amb "
        "subject. A finished direct b_transfer/<cohort>/<mode> "
        "run is reused as stage 1, except aurora_lab -> "
        "aurora_amb. Replaces the direct b_transfer runs for "
        "this invocation.",
    )
    p.add_argument(
        "--stage1_mode",
        default=None,
        help="Two-stage transfer: fix the stage-1 mode (e.g. full) "
        "for every --transfer_modes entry of stage 2, as in "
        "CNN_BiLSTM. Unset = stage 1 in the same mode as "
        "stage 2 (the original recipe).",
    )
    # 10 s windows (training/dataset_10sec.py). CLI only, not cfg keys; with
    # --window_root unset the run uses the templates, unchanged.
    p.add_argument(
        "--window_root",
        default=None,
        help="Train on the 10 s windows under this root, e.g. "
        "data/ppg_10sec_segments. The "
        "split and each subject's baseline still come from "
        "the template store (--source/target_prepr_mode, e.g. "
        "downsampled_50_per_subj or "
        "vitaldb_znorm_subj_padded_aligned). Needs "
        "--input_length 1250.",
    )
    p.add_argument(
        "--vital_window_segments",
        default="segments_znorm_subj_aligned",
        help="10 s store under <window_root>/vitalDB/",
    )
    p.add_argument(
        "--pulse_window_segments",
        default="segments_znorm_subj_pulse_downsampled_50",
        help="10 s store under <window_root>/pulseDB/",
    )
    p.add_argument(
        "--aurora_window_segments",
        default="segments_znorm_subj_3peak_matched",
        help="10 s store under <window_root>/aurora_{lab,amb}/",
    )
    p.add_argument(
        "--modalities",
        nargs="+",
        default=["ppg"],
        help="Input channels, one per entry (ppg, vpg, apg, "
        "integral; 'int' = integral). 10 s windows: read as "
        "<store>/<name>.npy from a segments_multimodal_* "
        "store. 3-peak templates: <prefix>_<name>_templates_"
        "p2p_with_id.npy next to the PPG file (pulseDB/aurora "
        "downsampled_50, znorm_subj_padded_aurora_*_filt). "
        "Default ppg = the single-channel behaviour of every "
        "saved run. With more than one entry set "
        "arch.in_channels to match (config_mm3/mm4.yaml).",
    )
    p.add_argument(
        "--target_modalities",
        nargs="+",
        default=None,
        help="Input channels of the TRANSFER cohorts when they differ "
        "from the source's (e.g. --modalities abp "
        "--target_modalities ppg). Unset = --modalities. Same "
        "channel count required.",
    )

    # cfg-value flags (routed via CLI_OVERRIDE_MAP; None => use config value)
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument(
        "--n_seeds",
        type=int,
        default=1,
        help="Repeat the whole run at seeds --seed .. --seed+N-1, "
        "each under <out_dir>/seed_<s>/, and write mean/sd to "
        "<out_dir>/seeds_summary.json. The seed also re-draws "
        "the split, so the spread covers split+init together. "
        "N=1 (default) behaves exactly as before.",
    )
    p.add_argument("--stage", default=None)
    p.add_argument("--transfer_modes", nargs="+", default=None)
    p.add_argument(
        "--transfer_epochs",
        type=float,
        default=None,
        help="epoch budget for each TRANSFER run, replacing --epochs "
        "there (pretraining keeps --epochs). Below 1 it is a "
        "FRACTION of --epochs, as with --stage_epochs; 1 or "
        "more is an absolute count. Unset => "
        "transfer.transfer_epochs (0.5 in config_fixed.yaml, "
        "i.e. half the pretraining budget). Under a staged "
        "recipe the phases still split it via --stage_epochs; "
        "pass fractions (0.8 0.2) for the split to follow.",
    )
    p.add_argument(
        "--transfer_patience",
        type=float,
        default=None,
        help="early-stop patience for each TRANSFER run; below 1 a "
        "fraction of --patience. Unset => "
        "transfer.transfer_patience (null => optim.patience).",
    )
    p.add_argument("--loss_modes", type=str, default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument(
        "--optimizer",
        default=None,
        choices=["adamw", "sgd"],
        help="optimizer family for every phase. weight_decay is "
        "decoupled under adamw and L2 under sgd.",
    )
    p.add_argument(
        "--momentum", type=float, default=None, help="sgd momentum (default 0.9); ignored by adamw"
    )
    p.add_argument(
        "--nesterov",
        action="store_true",
        default=None,
        help="sgd Nesterov momentum; ignored by adamw",
    )
    p.add_argument(
        "--scheduler",
        default=None,
        choices=SCHEDULERS,
        help="cosine_warm's cycle length defaults to epochs//4 "
        "(--t_0 overrides); plateau uses --lr_factor/--lr_patience; "
        "cosine_rnc is Rank-N-Contrast's cosine (--lr_decay_rate).",
    )
    p.add_argument(
        "--stage1_scheduler",
        default=None,
        choices=SCHEDULERS,
        help="scheduler for the RnC stage (defaults to --scheduler)",
    )
    p.add_argument(
        "--stage2_scheduler",
        default=None,
        choices=SCHEDULERS,
        help="scheduler for the predictor (Huber) stage (defaults " "to --scheduler)",
    )
    p.add_argument(
        "--lr_patience",
        type=int,
        default=None,
        help="plateau: epochs without improvement before the lr is "
        "cut. Must be below that stage's early-stop patience, "
        "or early stopping fires first and the cut never happens.",
    )
    p.add_argument(
        "--lr_factor", type=float, default=None, help="plateau: multiply the lr by this on each cut"
    )
    p.add_argument(
        "--lr_decay_rate",
        type=float,
        default=None,
        help="cosine_rnc: the lr decays to lr * lr_decay_rate**3 "
        "(Rank-N-Contrast: 0.1 for the encoder, 0.2 for the "
        "linear probe)",
    )
    p.add_argument("--warmup_epochs", type=int, default=None)
    p.add_argument(
        "--t_0",
        type=int,
        default=None,
        help="cosine_warm cycle length / step size (default epochs//4)",
    )
    p.add_argument(
        "--t_mult",
        type=int,
        default=None,
        help="cosine_warm cycle growth factor (default 1 = equal cycles)",
    )
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument(
        "--rnc_channels",
        type=int,
        nargs="+",
        default=None,
        help="Target-column indices RnC ranks on (label distance "
        "summed over them). Overrides loss.rnc_channels; "
        "unset => the yaml value, null there => [rank_channel]. "
        "Dist always stays on rank_channel.",
    )
    p.add_argument("--bin_lo", type=float, default=-120)
    p.add_argument("--bin_hi", type=float, default=250)
    p.add_argument(
        "--remove_bp_outliers",
        action="store_true",
        default=None,
        help="Drop rows whose SBP/DBP lie outside data.bp_range "
        "(config_fixed.yaml: SBP 60-220 / DBP 30-130 mmHg), "
        "before baseline selection and the split. Unset => "
        "data.remove_bp_outliers (false in config_fixed.yaml).",
    )
    p.add_argument(
        "--exclude_baseline_rows",
        default="all",
        choices=["none", "train", "all"],
        help="Drop each subject's own baseline template from the " "EVENT rows.",
    )
    p.add_argument("--embed_dim", type=int, default=None)
    p.add_argument("--fc_hidden", type=int, default=None)
    p.add_argument("--fusion", type=str, default=None)
    p.add_argument(
        "--stage2_fusion",
        type=str,
        default=None,
        help="what the regression head reads (stage 2): subtract | concat | "
        "attention | u:/ul:/ur:<spec>, incl. token terms such as "
        "ur:diff.flat. A spec different from the stage-1 fusion gets "
        "its own module, trained with the head in stage 2. Unset => --fusion.",
    )
    adv.add_argument(
        "--recompute_delta",
        dest="recompute_delta",
        action="store_true",
        default=True,
        help="Compute Δ targets as (event BP - SELECTED baseline "
        "template BP) instead of using the stored delta "
        "column, which is relative to the preprocessing "
        "reference. Default ON.",
    )
    adv.add_argument(
        "--no_recompute_delta",
        dest="recompute_delta",
        action="store_false",
        help="Keep the stored delta column (relative to the preprocessing "
        "reference) instead of recomputing it; required by, and only "
        "meaningful with, --anchor_mode anchor. The pre-September loader "
        "that served it alone is archived (archive/dataset_old.py).",
    )
    p.add_argument(
        "--anchor_mode",
        type=str,
        default="reference",
        choices=("reference", "anchor"),
        help="How each subject's second waveform is chosen. "
        "'reference' (default): the row whose own BP matches "
        "the preprocessing reference, within --baseline_bp_tol. "
        "'anchor': the subject's first row in source order, "
        "chosen without reading BP, whose measured delta is fed "
        "to the model as an additive offset. 'anchor' requires "
        "--no_recompute_delta.",
    )
    adv.add_argument(
        "--baseline_select",
        type=str,
        default="reference",
        choices=("reference", "first", "mean"),
        help="Which row is each subject's baseline when --anchor_mode "
        "reference. 'reference' (default): the row closest to the "
        "preprocessing reference BP (within --baseline_bp_tol). "
        "'first': the subject's first valid row in acquisition "
        "order, AFTER --remove_bp_outliers; Δ is recomputed against "
        "it as usual (works with --recompute_delta). 'mean': the "
        "subject's row nearest its mean (SBP, DBP), joint distance, "
        "after --remove_bp_outliers; Δ recomputed against it.",
    )

    # --- encoder choice ---------------------------------------------------- #
    # NOTE: these are cfg leaves. For the CLI value to survive assemble_cfg /
    # flatten_cfg_onto_args they must also exist in config_fixed.yaml under
    # arch: (encoder_type, d_model, depth, n_heads, mlp_ratio, patch_size,
    # patch_stride, attn_dropout, transformer_pool, pos_encoding,
    # rnc_proj_dim, rnc_normalize) and optim: (stage_epochs, stage_patience,
    # stage1_lr, stage2_lr, stage1_weight_decay, stage2_weight_decay).
    p.add_argument(
        "--input_length",
        type=int,
        default=None,
        help="samples per template. Precedence: config_fixed.yaml "
        "(arch.input_length: 250) < --config file < this flag. "
        "Must match the cohort: 250 for the p2p templates, "
        "500 for both vitalDB prefixes on disk "
        "(vitaldb_znorm_subj_padded_aligned, "
        "vitaldb_unnorm_padded_aligned). "
        "Ragged (object-dtype) cohorts cannot be used at all.",
    )
    p.add_argument(
        "--encoder_type",
        choices=["resnet", "resnet24", "papagei", "tang"],
        default=None,
        help="papagei / resnet24 are presets on the resnet trunk, tang the "
        "transformer trunk (utils.ENCODER_PRESETS), with arm "
        "codes of their own (PG.. / TG..). Precedence: "
        "config_fixed.yaml < tuned arm overlay < --config < "
        "preset < explicit flags such as --embed_dim.",
    )
    p.add_argument(
        "--resnet_depth",
        choices=["deep", "shallow"],
        default=None,
        help="conv-trunk layout for resnet/papagei (utils.DEPTH_PRESETS): "
        "deep = PaPaGei-S (base 32, blocks 4-4-4-4-2, 5 stages), "
        "shallow = ResNet-18 (base 64, blocks 2-2-2-2, 4 stages). "
        "Applied after the encoder_type preset; unset = unchanged.",
    )
    # --- conv-trunk layout + PaPaGei block internals (component ablation) --- #
    # Each defaults to None/False = "leave the preset alone", so a run that does
    # not pass them is identical to one from before these flags existed.
    p.add_argument("--base_channels", type=int, default=None)
    p.add_argument(
        "--blocks_per_stage",
        type=int,
        nargs="+",
        default=None,
        help="blocks per stage, one count per stage, e.g. "
        "--blocks_per_stage 2 2 2 2. Must have --n_stages "
        "entries.",
    )
    p.add_argument("--n_stages", type=int, default=None)
    p.add_argument(
        "--stem_kernel",
        type=int,
        default=None,
        help="conv stem kernel (RCE resnet: 7, PaPaGei-S: 3)",
    )
    p.add_argument(
        "--papagei_block_dropout",
        type=float,
        default=None,
        help="encoder_type=papagei only: dropout inside every block. "
        "Unset => PaPaGei-S's 0.5 (networks.PAPAGEI_BLOCK_DROPOUT). "
        "0 removes it, which is the RCE resnet block.",
    )
    p.add_argument(
        "--no_papagei_halving",
        dest="papagei_halving",
        action="store_false",
        default=None,
        help="encoder_type=papagei only: halve once per stage (the "
        "RCE schedule) instead of at every second block. "
        "Changes the token count, e.g. 1 -> 16 at 500 samples.",
    )
    p.add_argument(
        "--no_papagei_skip",
        dest="papagei_skip",
        action="store_false",
        default=None,
        help="encoder_type=papagei only: use the learned 1x1-conv "
        "shortcut instead of PaPaGei's weight-free maxpool / "
        "zero-pad one.",
    )
    p.add_argument(
        "--papagei_preact0",
        action="store_true",
        default=None,
        help="encoder_type=papagei only: apply BN-ReLU before block "
        "0's first conv (the RCE block). PaPaGei-S omits "
        "it because the stem just applied one. Needed, with the "
        "other three reverts, to reproduce the resnet trunk.",
    )
    p.add_argument(
        "--final_bn_relu",
        action="store_true",
        default=None,
        help="BN-ReLU after the last block, before pooling, as in "
        "PaPaGei-S. Off in both trunks by default.",
    )
    p.add_argument(
        "--conv_bias",
        action="store_true",
        default=None,
        help="biases on the stem and every block conv, as in "
        "PaPaGei-S. Off in both trunks by default.",
    )
    p.add_argument(
        "--head_type",
        choices=["fc", "moe"],
        default=None,
        help="regression head. moe = PaPaGei-S's mixture-of-experts "
        "heads, one per output (--moe_experts each). Unset => config.",
    )
    p.add_argument(
        "--moe_experts", type=int, default=None, help="experts per MoE head (PaPaGei-S: 3)."
    )
    p.add_argument(
        "--d_model",
        type=int,
        default=None,
        help="transformer width; embed_dim stays the width of Δz",
    )
    p.add_argument("--depth", type=int, default=None, help="number of transformer blocks")
    p.add_argument("--n_heads", type=int, default=None)
    p.add_argument("--mlp_ratio", type=float, default=None)
    p.add_argument(
        "--patch_size",
        type=int,
        default=None,
        help="samples per token; 250/patch_stride tokens result",
    )
    p.add_argument(
        "--patch_stride",
        type=int,
        default=None,
        help="< patch_size gives overlapping patches (default: "
        "= patch_size, i.e. non-overlapping)",
    )
    p.add_argument("--attn_dropout", type=float, default=None)
    p.add_argument(
        "--transformer_pool",
        choices=["cls", "mean", "attention"],
        default=None,
        help="attention: Tang's learned-query pooling over the "
        "projected patch tokens (CLS excluded)",
    )
    p.add_argument("--pos_encoding", choices=["sinusoidal", "learned", "none"], default=None)
    # Tang component switches (transformer / tang encoders). Unset => config;
    # the defaults reproduce every saved run. See Appendix E of the block report.

    def _bool(v):
        return str(v).lower() not in ("false", "0", "no")

    p.add_argument(
        "--token_proj",
        type=_bool,
        default=None,
        metavar="BOOL",
        help="false: no per-token Linear before pooling (Tang); " "needs --embed_dim == --d_model",
    )
    p.add_argument(
        "--head_dropout",
        type=float,
        default=None,
        help="dropout inside the regression head (arch.dropout; "
        "Tang's head has none). Unset => config.",
    )
    p.add_argument(
        "--pool_in_head",
        action="store_true",
        default=None,
        help="train the attention pool with the head: it stays "
        "trainable in lp / stage 2 / LoRA (Tang)",
    )
    p.add_argument(
        "--cls_token",
        type=_bool,
        default=None,
        metavar="BOOL",
        help="false: drop the CLS token Tang always carries",
    )
    p.add_argument(
        "--norm_first",
        type=_bool,
        default=None,
        metavar="BOOL",
        help="false: post-LN blocks (Tang and TG are pre-LN)",
    )
    p.add_argument(
        "--final_norm_affine",
        type=_bool,
        default=None,
        metavar="BOOL",
        help="learnable scale/shift on the final LayerNorm (Tang: false)",
    )
    p.add_argument(
        "--tang_init",
        type=_bool,
        default=None,
        metavar="BOOL",
        help="false: PyTorch default initialisation instead of Tang's",
    )
    # --- staged (Rank-N-Contrast) recipe ---------------------------------- #
    p.add_argument(
        "--stage_epochs",
        type=int,
        nargs="+",
        default=None,
        help="R2_stage: epochs per phase, e.g. --stage_epochs 60 40. "
        "Default splits --epochs 60/40 in favour of stage 1.",
    )
    p.add_argument("--stage_patience", type=int, nargs="+", default=None)
    adv.add_argument(
        "--stage_patience_grace",
        type=int,
        nargs="+",
        default=None,
        help="staged recipes: per phase, a freeze of N epochs: early "
        "stopping cannot fire and the lr scheduler is held "
        "(checkpoint selection still runs), e.g. "
        "--stage_patience_grace 100 0 (preset stage_grace_2)",
    )
    p.add_argument(
        "--stage_batch_size",
        type=int,
        nargs="+",
        default=None,
        help="R2_stage: batch size per phase, e.g. "
        "--stage_batch_size 256 64. In RnC the batch IS the "
        "contrastive set, so n sets both the negatives per "
        "anchor and the loss scale (~log(n/2)). A single value "
        "applies to every phase. Unset => optim.batch_size.",
    )
    adv.add_argument(
        "--stage_limit",
        type=int,
        default=None,
        help="run only the first N phases of the staged recipe "
        "(--stage_limit 1 = the RnC stage alone). The reported "
        "val/test loss is then that phase's objective, not a "
        "regression metric.",
    )
    p.add_argument(
        "--rnc_warmup_epochs",
        type=int,
        default=None,
        help="R6_stage stage 1 and joint R6: ramp lambda_rnc linearly from "
        "target/N to its full value over the first N epochs, so "
        "the reconstruction term shapes the encoder before the "
        "ranking term takes over. During the ramp the val loss "
        "is logged at the ramped weight but the lr scheduler, "
        "the early-stop counter and best-epoch selection are all "
        "held, so stage 2 always receives a full-weight epoch. "
        "Ignored (with a warning) for a phase whose loss_mode is "
        "'rnc' alone, e.g. R2_stage. Unset => "
        "loss.rnc_warmup_epochs (null = off).",
    )
    p.add_argument(
        "--log_strata_losses",
        action="store_true",
        default=None,
        help="Diagnostics only: also log every loss term (Huber, RnC "
        "per anchor, reconstruction MSE) averaged within the "
        "|delta SBP| strata <20, 20-40, 40-60, >60 mmHg, as "
        "history keys <split>_strata_<term>_<stratum> plus "
        "<split>_strata_n_<stratum>. Does not change the "
        "optimised loss. Unset => loss.log_strata_losses.",
    )
    p.add_argument(
        "--strata_select",
        action="store_true",
        default=None,
        help="Select the kept epoch of every phase with a regression "
        "term (and the transfers) on the MACRO mean over the "
        "|delta SBP| strata (<20, 20-40, 40-60, >60 mmHg) of the "
        "per-stratum val MAE (sum over channels), instead of the "
        "pooled val MAE. Stage-1 selection is unchanged. The "
        "optimised loss is unchanged. Logs val_strata_mae_*. "
        "Unset => loss.strata_select (off).",
    )
    p.add_argument(
        "--target",
        choices=["delta", "abs"],
        default=None,
        help="What the model is trained to predict. delta: delta SBP / "
        "delta DBP against the baseline window. abs: the row's "
        "own SBP / DBP (delta + the baseline window's BP) in "
        "every loss term, 10 s windows only; rows, splits and "
        "input are unchanged, and predictions are stored and "
        "scored on the delta scale (baseline BP subtracted "
        "again), so MAE, strata and --strata_select stay "
        "comparable with a delta run. Unset => loss.target "
        "(delta).",
    )
    p.add_argument(
        "--rnc_warmup_select_from",
        type=int,
        default=None,
        help="With --rnc_warmup_epochs N: start checkpoint selection "
        "and the patience counter at epoch M (< N) instead of "
        "at the end of the ramp; the ramped phase is then "
        "selected on its full-weight objective (lambda_rnc "
        "target * RnC + lambda_recon * recon) at every epoch. "
        "The lr schedule stays held until the ramp ends. Unset "
        "=> loss.rnc_warmup_select_from (off).",
    )
    p.add_argument(
        "--ranksim_warmup_epochs",
        type=int,
        default=None,
        help="R9 (joint): ramp lambda_ranksim linearly from target/N "
        "to its full value over the first N epochs, so Huber "
        "shapes the encoder before the ranking term takes over. "
        "Without it RankSim is applied at full weight to a random "
        "encoder and collapses the features to a constant (see "
        "irrelevant/ranksim_joint_collapsed). Held epochs are not "
        "selectable, as in the RnC ramp. Unset => "
        "loss.ranksim_warmup_epochs (null = off, which reproduces "
        "the published joint protocol).",
    )
    p.add_argument(
        "--recon_baseline",
        action="store_true",
        default=None,
        help="'recon' modes (R6_stage, R7_stage, R4): reconstruct the "
        "event AND the baseline waveform, BOTH FROM dz ALONE "
        "(two projections into the same decoder). Without it the "
        "decoder is handed cat(dz, z_b) and only x_event is a "
        "target, so dz need not carry the baseline at all. "
        "The two halves are averaged so lambda_recon keeps its "
        "scale; both are logged (recon_e / recon_b). Unset => "
        "arch.recon_baseline (false = the single-target behaviour "
        "every saved run has).",
    )
    p.add_argument(
        "--stage1_lr",
        type=float,
        default=None,
        help="encoder lr in the RnC stage (defaults to optim.lr)",
    )
    p.add_argument(
        "--stage2_lr", type=float, default=None, help="predictor lr in the frozen-encoder stage"
    )
    p.add_argument(
        "--stage1_optimizer",
        default=None,
        choices=["adamw", "sgd"],
        help="optimizer in the RnC stage (defaults to optim.optimizer)",
    )
    p.add_argument(
        "--stage2_optimizer",
        default=None,
        choices=["adamw", "sgd"],
        help="optimizer in the frozen-encoder stage (defaults to " "optim.optimizer)",
    )

    # --- parameter-efficient transfer (adapter / lora) ---------------------
    p.add_argument(
        "--adapter_bottleneck",
        type=int,
        default=None,
        help="adapter: bottleneck width. 8-16 for tiny target sets, "
        "32 default, 64 if the domain shift is severe.",
    )
    p.add_argument(
        "--adapter_dropout", type=float, default=None, help="adapter: dropout inside the bottleneck"
    )
    p.add_argument(
        "--adapter_last_n_blocks",
        type=int,
        default=None,
        help="adapter: inject only into the last N encoder blocks " "(unset => all blocks)",
    )
    p.add_argument(
        "--adapter_lr",
        type=float,
        default=None,
        help="adapter: lr for the adapter params (defaults to optim.lr)",
    )
    p.add_argument(
        "--adapter_train_bn_stats",
        action="store_true",
        default=None,
        help="adapter: let BatchNorm running stats track the target. "
        "Off matches the standard Houlsby recipe.",
    )
    p.add_argument("--lora_r", type=int, default=None, help="lora: rank of the low-rank branch")
    p.add_argument(
        "--lora_alpha",
        type=float,
        default=None,
        help="lora: scaling numerator; the branch is scaled alpha/r",
    )
    p.add_argument("--lora_dropout", type=float, default=None)
    p.add_argument(
        "--lora_lr",
        type=float,
        default=None,
        help="lora: lr for the LoRA params (defaults to optim.lr)",
    )
    p.add_argument(
        "--lora_target",
        type=str,
        default=None,
        choices=["linears", "qv", "qv_only"],
        help="lora, transformer encoder only: 'linears' adapts the "
        "MLP linears (+ encoder.proj); 'qv' also adapts the fused "
        "in_proj's Q/V slices, at the cost of torch's fused "
        "attention kernel; 'qv_only' adapts Q/V alone, which is "
        "what Tang's LoRA model does. Ignored by the resnet encoder.",
    )
    p.add_argument("--lora_train_bn_stats", action="store_true", default=None)
    p.add_argument(
        "--head_lr",
        type=float,
        default=None,
        help="adapter/lora: lr for the regression head (defaults to " "optim.lr)",
    )

    p.add_argument(
        "--resume",
        action="store_true",
        help="continue each phase from <out_dir>/last_<phase>.pt: "
        "weights, optimizer, scheduler, RNG and the early-stop "
        "counter. Completed phases are skipped.",
    )
    p.add_argument(
        "--save_best_resume",
        action="store_true",
        help="also keep a resume checkpoint of each phase's BEST epoch "
        "(<out_dir>/best_resume_<phase>.pt: weights, optimizer, scheduler, "
        "lr, RNG, early-stop state, history) and embed the final phase's "
        'in best.pt under "resume". Off by default; training is unchanged.',
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu_device", type=int, default=0)

    # explicit lambda overrides (optional)
    p.add_argument(
        "--lambda_ranksim",
        type=float,
        default=None,
        help="R9: RankSim regularisation weight (gamma). " "Reference default 100.0.",
    )
    p.add_argument(
        "--ranksim_lambda_val",
        type=float,
        default=None,
        help="R9: RankSim interpolation strength (lambda) for the "
        "blackbox ranking backward. Reference default 2.0.",
    )
    p.add_argument(
        "--ranksim_sim",
        type=str,
        default=None,
        choices=["cosine", "l2"],
        help="R9: similarity RankSim ranks. 'cosine' is the "
        "reference; 'l2' ranks by negative L2 distance, which "
        "is translation-invariant and so immune to the common "
        "mode concat fusion feeds it.",
    )
    p.add_argument(
        "--ranksim_center",
        action="store_true",
        default=None,
        help="R9: subtract the batch mean from the features before "
        "the similarity. Off in the reference.",
    )
    p.add_argument(
        "--lambda_conr",
        type=float,
        default=None,
        help="R10: ConR regularisation weight (beta). " "Reference default 4.0.",
    )
    p.add_argument(
        "--conr_w",
        type=float,
        default=None,
        help="R10: ConR similarity window in mmHg. Reference 1.",
    )
    p.add_argument(
        "--conr_e",
        type=float,
        default=None,
        help="R10: ConR pushing-weight coefficient. Reference 0.01.",
    )
    p.add_argument(
        "--lambda_sicl",
        type=float,
        default=None,
        help="R11_stage: SICL weight. It is the ENTIRE stage-1 loss, "
        "so 1.0 (the default) and the lr are the same axis.",
    )
    p.add_argument(
        "--sicl_tau",
        type=float,
        default=None,
        help="R11_stage: SICL hard-negative strength. Reference 0.2.",
    )
    p.add_argument(
        "--sicl_beta",
        type=float,
        default=None,
        help="R11_stage: SICL importance-weight exponent. Reference 0.5.",
    )
    p.add_argument(
        "--view_jitter_sigma",
        type=float,
        default=None,
        help="view augmentation: Gaussian jitter sigma on "
        "z-normalised PPG (the reference's inertial sigma=1 does "
        "not transfer; 0.05 is this project's PPG value).",
    )
    p.add_argument(
        "--view_wander_sigma",
        type=float,
        default=None,
        help="view augmentation: baseline-wander amplitude (z units), "
        "a 0.5-2 cycle drift across the window.",
    )
    p.add_argument(
        "--view_crop_max",
        type=int,
        default=None,
        help="view augmentation: crop up to this many samples off the "
        "END of the real segment, extending the trailing EDGE "
        "padding to keep the length. Amplitude scaling is "
        "deliberately absent (see train._view_augment).",
    )
    p.add_argument(
        "--dist_kde_path",
        type=str,
        default=None,
        help="frozen ΔSBP prior for the Dist term. Unset => "
        "losses.DIST_KDE_DEFAULT (the 1 mmHg grid).",
    )
    p.add_argument(
        "--rnc_views",
        type=int,
        default=None,
        help="views RnC contrasts. 1 (default) = the single-view "
        "form every saved R2_stage run used; 2 = the "
        "Rank-N-Contrast REFERENCE form, where the second "
        "augmented view is a label-distance-0 positive. At >=2 "
        "run_epoch builds the views with --view_jitter_sigma / "
        "--view_wander_sigma / --view_crop_max.",
    )
    p.add_argument("--lambda_rnc", type=float, default=1.0)
    p.add_argument("--lambda_dist", type=float, default=None)
    p.add_argument("--lambda_recon", type=float, default=None)
    # LDS ('<label>_lds'): 'inv' is the paper's 1/p; 'sqrt_inv' is its softer
    # 1/sqrt(p). On vitalDB, inv gives the 3.6% of rows with |dSBP|>40 58% of
    # the total weight, sqrt_inv 15%.
    p.add_argument("--lds_reweight", choices=["inv", "sqrt_inv"], default=None)
    p.add_argument(
        "--lds_max_weight",
        type=float,
        default=None,
        help="cap the per-bin weight at N x the median (null = off)",
    )
    return p


def run_seeds(args: argparse.Namespace) -> None:
    """Runs the whole thing N times at seeds args.seed .. +N-1 (--n_seeds N).

    The seed also drives stratify_by_subjects, so each repeat re-draws the
    train/val/test split. The spread therefore covers split, init and batch
    order together — which is what makes it usable as an error bar when two
    arms differ by less than a within-run epoch-to-epoch wobble.

    Each repeat is a normal run under <out_dir>/seed_<s>/, so nothing about a
    single run changes; the aggregate lands in <out_dir>/seeds_summary.json.
    """
    base_out = Path(args.out_dir)
    seeds = [args.seed + i for i in range(args.n_seeds)]
    logging.info("=" * 72)
    logging.info(" %d SEEDS: %s (each re-draws the split)", len(seeds), seeds)
    logging.info("=" * 72)

    per_seed = {}
    for s in seeds:
        a = copy.deepcopy(args)
        a.seed, a.out_dir = s, base_out / f"seed_{s}"
        a.cfg.setdefault("runtime", {})["seed"] = s
        main(a)
        per_seed[s] = _seed_metrics(a.out_dir)

    summary = {"seeds": seeds, "per_seed": per_seed, "aggregate": _aggregate(per_seed)}
    out = base_out / "seeds_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    logging.info("=" * 72)
    for k, v in summary["aggregate"].items():
        logging.info(" %-22s %.3f +/- %.3f  (n=%d)", k, v["mean"], v["sd"], v["n"])
    logging.info(" wrote %s", out)
    return summary


def _seed_metrics(out_dir):
    """Best-epoch val MAE and pooled test MAE of one repeat's pretraining."""
    m = {}
    p = Path(out_dir) / "a_pretraining"
    try:
        h = json.load(open(p / "history.json", encoding="utf-8"))
        # Pick the epoch the CHECKPOINT was taken at, not h["best_epoch"].
        # train_loop selects on val MAE sum (train.py `sel`) whenever the phase
        # has a regression term, while h["best_epoch"] argmins on val_loss --
        # so for every R1/R2 run the two disagree and the val MAE reported here
        # was not the val MAE of the model that produced test_mae_*. Falls back
        # to h["best_epoch"] for a representation phase, which has no val MAE.
        per = h["per_epoch"]
        sel = [r.get("val_sel") for r in per]
        if all(v is not None for v in sel) and sel:
            e = per[min(range(len(sel)), key=lambda i: sel[i])]
        else:
            e = per[h["best_epoch"] - 1]
        m["val_mae_sbp"] = e["val_mae_sbp"]
        m["val_mae_dbp"] = e["val_mae_dbp"]
        m["val_epoch"] = e["epoch"]
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as ex:  # a repeat may have failed
        logging.warning("no history for %s (%s)", p, ex)
    try:
        s = json.load(open(p / "summary.json", encoding="utf-8"))["pooled_test"]["all"]
        for ch, v in s.items():
            if isinstance(v, dict):
                m[f"test_mae_{ch}"] = v["mae"]
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as ex:
        logging.warning("no summary for %s (%s)", p, ex)
    return m


def _aggregate(per_seed):
    keys = sorted({k for m in per_seed.values() for k in m})
    out = {}
    for k in keys:
        v = [m[k] for m in per_seed.values() if k in m]
        if v:
            out[k] = {
                "mean": float(np.mean(v)),
                "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "n": len(v),
                "values": v,
            }
    return out


def cli(argv: Optional[list] = None) -> None:
    """Command-line entry point.

    Reached as `rce …`, `python -m rce.main …`, or the repository's root `main.py`
    launcher. `argv` defaults to sys.argv[1:].
    """
    parser = build_parser()
    args, explicit_cli = parse_with_explicit(parser, argv)
    if args.list_configs:
        for fname, name, comment in list_config_sections():
            print(f"{fname:14s} {name:46s} {comment}")
        raise SystemExit(0)

    # --- assemble nested cfg, then flatten onto args -----------------------
    # basic logging first so assemble_cfg can log; reconfigured after out_dir.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = prepare_args(args, explicit_cli)

    if args.n_seeds > 1:
        run_seeds(args)
    else:
        main(args)


# Names the pre-refactor callers (latent_eval, MorVaDE_extended) import.
_load_base, _split_fn, _parse_with_explicit = load_base, resolve_split_fn, parse_with_explicit


if __name__ == "__main__":
    cli()
