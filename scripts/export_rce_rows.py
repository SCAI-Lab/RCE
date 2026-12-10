r"""Export RCE's exact 10 s rows for PaPaGei --exclude_baseline_rows all.

PaPaGei (finetuning/data_new.load_rce_rows) restricts a cohort to the 10 s
windows RCE trains/tests on and checks every Δ target against them. This
builds each cohort with RCE's OWN dataset code (load_base, resolve_split_fn,
train.apply_baseline_exclusion) and writes

    results/all_splits/seed_42/<cohort>_10s.npz
        train / val / test               window rows of the 10 s store
        <split>_target                   Δ (sbp, dbp) as RCE computes it
        <split>_ref_row                  the subject's baseline window row
        <split>_subject                  raw subject id

A cohort RCE scores by CV (fewer than split.n_min_subj_holdout subjects) has no single split:
all its rows go under `train` (val and test empty), which is all load_rce_rows uses them for.

Pass the SAME RCE flags as the runs after `--`, e.g.
    python export_rce_rows.py --cohorts aurora_lab aurora_amb -- \\
        --source_dataset pulseDB --source_prepr_mode downsampled_50_per_subj \\
        --config config_R2c_orig.yaml --remove_bp_outliers --loss_modes R6_stage \\
        --input_length 1250 --window_root data/ppg_10sec_segments \\
        --stage transfer --out_dir /tmp/rce_rows_export
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)  # RCE root, so `import main` works from scripts/
# pylint: disable=wrong-import-position  # the sys.path line above must run first
from rce import main  # noqa: E402
from rce.training import dataset_new  # noqa: E402
from rce.training.dataset_new import ID_BITS  # noqa: E402
from rce.training.train import apply_baseline_exclusion, protocol_for  # noqa: E402

# 28 Oct 2026: was rce_rows (links into this folder)
OUT = "results/all_splits/seed_42"


def export(args, cohort, out_root):
    """Builds one cohort with RCE's dataset code and writes <out_root>/<cohort>_10s.npz.

    A cohort scored by CV rather than holdout puts all its rows under `train`.
    """
    base = main.load_base(args, cohort, str(args.out_dir))
    rows = np.asarray(base.rows)
    n_subj = len(np.unique(base.packed_subject_ids[rows]))
    if protocol_for(args.cfg, n_subj) == "holdout":
        parts = main.resolve_split_fn(args, base)(rows)
    else:
        parts = (rows, rows[:0], rows[:0])
    parts = apply_baseline_exclusion(args.cfg, base, *parts)
    out = {}
    for name, r in zip(("train", "val", "test"), parts):
        r = np.sort(np.asarray(r, dtype=np.int64))
        out[name] = r
        # the export deliberately reads the loader's internals  pylint: disable=protected-access
        out[f"{name}_target"] = np.asarray(base._targets[r], dtype=np.float32)
        out[f"{name}_ref_row"] = np.asarray(base._baseline_row[r], dtype=np.int64)
        out[f"{name}_subject"] = base.packed_subject_ids[r] & ((1 << ID_BITS) - 1)
    path = os.path.join(out_root, f"{cohort}_10s.npz")
    np.savez(path, **out)
    logging.info(
        "%s: %d subjects -> %s (train/val/test %d/%d/%d)",
        cohort,
        n_subj,
        path,
        len(out["train"]),
        len(out["val"]),
        len(out["test"]),
    )


def cli():
    """CLI entry point."""
    own = sys.argv[1 : sys.argv.index("--")] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("--cohorts", nargs="+", required=True)
    ap.add_argument("--out_root", default=OUT)
    a = ap.parse_args(own)
    sys.argv = [sys.argv[0]] + (sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args, explicit = main.parse_with_explicit(main.build_parser())
    args = main.prepare_args(args, explicit)
    if not getattr(args, "window_root", None):
        raise SystemExit("pass --window_root: these are the 10 s rows")
    main.RCEDataset = dataset_new.RCEDataset  # as main.py's __main__ (recompute_delta)
    args.stage = "transfer"
    # as main(): the flat flag wins, else the config's data.exclude_baseline_rows
    ebr = getattr(args, "exclude_baseline_rows", None) or args.cfg.get("data", {}).get(
        "exclude_baseline_rows", "none"
    )
    args.cfg.setdefault("data", {})["exclude_baseline_rows"] = ebr
    logging.info("exclude_baseline_rows=%s", ebr)
    os.makedirs(str(args.out_dir), exist_ok=True)
    for c in a.cohorts:
        export(args, c, a.out_root)


if __name__ == "__main__":
    cli()
