r"""Export RCE's 3-peak train/val/test split per cohort, as uids.

The train-set z-norm stores (preprocess_datasets_v2.py --train_znorm) pool one
(mean, sd) per cohort over the TRAIN rows of this split. The split is built with
RCE's own dataset code (load_base, resolve_split_fn on training/dataset_new.py),
i.e. after the NaN-delta and BP-range filters and the delta rewrite, and before
the baseline rows are excluded, so each train subject's baseline beat counts.

    ppg_TL_results/all_splits/seed_42/<cohort>_3peak_split.npz
        train / val / test            uids (template_ids) of the trained store
        <split>_subject               raw subject id per uid
        <split>_setting               setting id per uid (PulseDB: Vital/MIMIC)
        flags                         JSON of the arguments that shaped the split

Pass the RCE flags after `--`; --stage picks which prepr_mode load_base
reads (source_prepr_mode for pretraining, target_prepr_mode for transfer):
    python export_train_splits.py --cohorts vitalDB -- --stage pretraining \\
        --source_dataset vitalDB --source_prepr_mode vitaldb_znorm_subj_padded_aligned \\
        --remove_bp_outliers --out_dir /tmp/train_splits_export
    python export_train_splits.py --cohorts pulseDB -- --stage pretraining \\
        --source_dataset pulseDB --source_prepr_mode downsampled_50_per_subj \\
        --remove_bp_outliers --out_dir /tmp/train_splits_export
    python export_train_splits.py --cohorts aurora_lab aurora_amb -- --stage transfer \\
        --source_dataset vitalDB --target_prepr_mode downsampled_50_per_subj \\
        --remove_bp_outliers --out_dir /tmp/train_splits_export
"""

import argparse
import json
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

# 30 Oct 2026: was ppg_TL_results/train_splits; the files moved to all_splits/seed_42 (25 Oct)
OUT = "results/all_splits/seed_42"
INDEX_COL_SETTING_ID = dataset_new.INDEX_COL_SETTING_ID


def export(args, cohort, out_root):
    """Writes one cohort's 3-peak split uids and flags to <out_root>/<cohort>_3peak_split.npz.

    Refuses to overwrite an existing file.
    """
    base = main.load_base(args, cohort, str(args.out_dir))
    rows = np.asarray(base.rows)
    parts = main.resolve_split_fn(args, base)(rows)
    out, n_subj = {}, {}
    for name, r in zip(("train", "val", "test"), parts):
        r = np.sort(np.asarray(r, dtype=np.int64))
        n_subj[name] = len(np.unique(base.packed_subject_ids[r]))
        out[name] = np.asarray(base.template_ids[r], dtype=np.int64)
        # raw id from the index: the packed id folds the setting in for PulseDB
        out[f"{name}_subject"] = np.asarray(
            base.index[r, dataset_new.INDEX_COL_SUBJECT_ID], dtype=np.int64
        )
        out[f"{name}_setting"] = np.asarray(base.index[r, INDEX_COL_SETTING_ID], dtype=np.int64)
    out["flags"] = json.dumps(
        {
            "cohort": cohort,
            # as load_base resolves it
            "prepr_mode": (
                args.source_prepr_mode
                if args.stage == "pretraining"
                else main.PREPR_BY_DATASET.get(cohort, args.target_prepr_mode)
            ),
            "stage": args.stage,
            "seed": args.seed,
            "ratios": list(args.ratios),
            "stratify_col": args.stratify_col,
            "split_bins": args.split_bins,
            "split_size_tolerance": args.split_size_tolerance,
            "remove_bp_outliers": bool(args.remove_bp_outliers),
            "bp_range": list(args.bp_range) if args.remove_bp_outliers else None,
            "recompute_delta": bool(args.recompute_delta),
            "baseline_select": args.baseline_select,
            "config": args.config,
            "argv": sys.argv,
        }
    )
    path = os.path.join(out_root, f"{cohort}_3peak_split.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; remove it first")
    np.savez(path, **out)
    logging.info(
        "%s -> %s | rows train/val/test %d/%d/%d | subjects %d/%d/%d",
        cohort,
        path,
        len(out["train"]),
        len(out["val"]),
        len(out["test"]),
        n_subj["train"],
        n_subj["val"],
        n_subj["test"],
    )
    base.close()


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
    if args.stage not in ("pretraining", "transfer"):
        raise SystemExit(
            "pass --stage pretraining (source_prepr_mode) or "
            "--stage transfer (target_prepr_mode)"
        )
    if not args.recompute_delta:
        raise SystemExit(
            "the split is defined on training/dataset_new.py "
            "(recompute_delta); do not pass --no_recompute_delta"
        )
    # as main.py's __main__: the split and the dataset come from dataset_new
    main.RCEDataset = dataset_new.RCEDataset
    main.make_split_fn = dataset_new.make_split_fn
    os.makedirs(str(args.out_dir), exist_ok=True)
    os.makedirs(a.out_root, exist_ok=True)
    for c in a.cohorts:
        export(args, c, a.out_root)


if __name__ == "__main__":
    cli()
