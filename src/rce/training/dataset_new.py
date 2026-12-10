"""Template-pair dataset, split helpers and collate for the 3-peak stores.

DeltaPPGDataset does the loading, baseline selection and NaN filtering; the
splitting itself lives in stratification.py. RCEDataset only adds the
four things the RCE pipeline needs on top:

  1. `--target_cols`      — regress an arbitrary set of metadata columns
                            instead of the hardwired (delta_sbp, delta_dbp).
  2. `--holdout_datasets` — drop cohorts from a merged source before splitting.
  2b. `exclude_baseline_rows` / `baseline_row_mask` / `drop_baseline_rows` —
      drop each subject's own baseline template from the EVENT rows.
  3. sampler attributes   — `dataset_id_col` / `packed_subject_ids` /
                            `dataset_name_map`, which SubjectIIDBatchSampler
                            reads via `subset_group_ids`.
  4. `describe()`         — per-dataset subject AND template counts after all
                            filtering.

Plus `delta_collate` / `unpack_delta_batch`, matching the ACTUAL tuple
__getitem__ returns:

    (x, x_baseline, target, subject_id, unique_id, dataset_id)

The baseline branch is unconditional — the Siamese model has no single-input
mode, so there is no `pretraining_mode`/step dispatch. Input is (C, L) with one
channel per entry of `args.modalities` (default ["ppg"] -> (1, L), bit-identical
to every saved run); see MODALITY_TOKENS / _load_modalities. Subject identity is
ALWAYS the packed (dataset_id, subject_id) pair; raw subject_ids collide across
cohorts.

Δ TARGETS ARE REWRITTEN AGAINST THE SELECTED BASELINE (section 5b)
------------------------------------------------------------------
The stored delta columns are relative to the PREPROCESSING reference:
delta_e = SBP_e - ref_e. The pair the model is shown differs by SBP_e - SBP_b,
and the selected template only satisfies |SBP_b - ref_b| <= bp_tol, not 0.
Because that template is chosen ONCE per subject, the residual is a per-subject
CONSTANT — a systematic shift of that subject's whole Δ distribution, not noise
that averages out. The correct label is recoverable from the inputs (the model
sees x_b), so the stored value is a mislabelled target.

`_overwrite_delta_columns` therefore rewrites metadata's delta_sbp/delta_dbp
IN MEMORY as (event BP - selected baseline BP), once, immediately after the
baseline index is built. Every downstream reader — get_targets, __getitem__,
_drop_nan_targets, the PulseDB stratifier, describe() — then sees corrected
values with no special handling.

This requires metadata to be opened mmap_mode="c" (copy-on-write): writes go to
private pages and the file on disk is never modified. NOT "r+", which would
rewrite the preprocessing output.

The PulseDB downsample runs AFTER the rewrite (section 5c, moved from 4a) so it
stratifies on the corrected Δ. Balancing on the stored delta would balance a
quantity the model is never trained on, and that balance is the premise of
source-side pretraining.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import Dataset

from rce.plots.figures import plot_split_diagnostics
from rce.training.stratification import (
    INDEX_COL_DATASET_ID,
    INDEX_COL_SETTING_ID,
    INDEX_COL_SUBJECT_ID,
    SYNTHETIC_ID_THRESHOLD,
    downsample_per_subject_stratified,
    stratify_by_datasets,
    stratify_by_subjects,
)
from rce.utils import setup_dataset_paths

# --modalities entry -> file token. A modality file sits next to the PPG file
# with `ppg_templates` replaced by `<token>_templates`
# (preprocess_multimodal_3peak: downsampled_50_{vpg,apg,integral}_templates_
# p2p_with_id.npy, znorm_subj_padded_<cohort>_filt_*). Same names as the 10 s
# stores' <name>.npy; "int" is accepted as CNN_BiLSTM's alias for integral.
MODALITY_TOKENS = {
    "ppg": "ppg",
    "vpg": "vpg",
    "apg": "apg",
    "integral": "integral",
    "int": "integral",
}

ID_BITS = 32  # dataset_id << ID_BITS | subject_id


def resolve_pulsedb_id(args, id_maps):
    """Dataset id of the PulseDB cohort in this source, or None if it has none.

    PulseDB is the only cohort whose setting_id separates two independently
    numbered subject pools (Vital / MIMIC), so it is the only one whose setting
    pack_subject_ids may fold in. The id cannot be read off the index: a
    single-dataset store carries dataset_id 0 whatever the cohort is, so the
    NAME has to decide.
    """
    if "merged" in str(getattr(args, "prepr_mode", "")):
        return (id_maps or {}).get("dataset_map", {}).get("pulseDB")
    return 0 if getattr(args, "dataset", None) == "pulseDB" else None


def pack_subject_ids(index, pulsedb_id=None):
    """Packs (dataset_id, subject_id) into one int64 key, for the FULL index.

    Two cohorts routinely reuse the same raw subject_id. Anything that groups
    by subject — the baseline index, the train/val/test split, the iid batch
    sampler — must use this key or it will silently fuse different people.

    PulseDB needs one further step: Vital and MIMIC number their subjects
    independently, so subject_id is unique only WITHIN a setting and 24 ids
    name two different people (41k rows). Pass `pulsedb_id`, from
    resolve_pulsedb_id, to fold setting into the subject half for that cohort
    alone. Every other cohort uses setting for sessions of the SAME person,
    where folding would split one subject into several.
    """
    ds = np.asarray(index[:, INDEX_COL_DATASET_ID], dtype=np.int64)
    sj = np.asarray(index[:, INDEX_COL_SUBJECT_ID], dtype=np.int64)
    if pulsedb_id is not None and index.shape[1] > INDEX_COL_SETTING_ID:
        # Augmented rows carry setting_id + SYNTHETIC_ID_THRESHOLD (they exist
        # in all_augm_merged); they belong to their parent's subject, so strip
        # the marker before folding.
        st = np.asarray(index[:, INDEX_COL_SETTING_ID], dtype=np.int64) % np.int64(
            SYNTHETIC_ID_THRESHOLD
        )
        sj = np.where(ds == np.int64(pulsedb_id), sj * np.int64(2) + st, sj)
    return (ds << np.int64(ID_BITS)) | (sj & ((np.int64(1) << np.int64(ID_BITS)) - 1))


def unpack_subject_id(packed, pulsedb_id=None):
    """Inverse of pack_subject_ids -> (dataset_id, subject_id).

    Pass the same `pulsedb_id` that was used to pack, so the PulseDB fold is
    undone and the subject_id reported matches the one in the index.
    """
    p = int(packed)
    ds = p >> ID_BITS
    sj = p & ((1 << ID_BITS) - 1)
    if pulsedb_id is not None and ds == pulsedb_id:
        sj //= 2
    return ds, sj


__all__ = [
    "RCEDataset",
    "delta_collate",
    "unpack_delta_batch",
    "pack_subject_ids",
    "unpack_subject_id",
    "resolve_pulsedb_id",
    "ID_BITS",
    "resolve_dataset_ids",
    "apply_dataset_holdout",
    "stratify_by_subjects",
    "stratify_by_datasets",
]


# =========================================================================== #
# Dataset
# =========================================================================== #


class DeltaPPGDataset(Dataset):
    """Baseline / event template pairs of one store with Δ-BP targets.

    Loads the memory-mapped templates, index and metadata of a store, selects each
    subject's baseline template, rewrites Δ against it and exposes the row subset `rows`.
    """

    def __init__(
        self, args=None, root_dir=None, rows=None, parent=None, *, label_filter: str = "labeled"
    ):
        """Initializes the dataset; see the class docstring.

        Args:
            args: run arguments (prepr_mode, dataset, modalities, ...) that locate
                the store through utils.setup_dataset_paths.
            root_dir: root of the stores; <root_dir>/<args.dataset>/id_maps.joblib
                is read from it.
            rows: rows of the view when `parent` is given (default: the parent's
                rows); ignored when a store is loaded, which starts from every row.
            parent: internal. When given, builds a view sharing the parent's
                mmaps and maps instead of loading a store.
            label_filter: {"labeled", "all"}, default "labeled". "labeled" drops
                rows where any of sbp/dbp/baseline_sbp/baseline_dbp is NaN (every
                run); "all" keeps them.
        """
        if parent is not None:
            # Internal: a view sharing the parent's mmaps + maps. metadata is
            # SHARED, so 5b's rewrite is already visible here; _delta_recomputed
            # is what stops a view from applying it a second time.
            for a in (
                "templates",
                "_modalities",
                "_streams",
                "index",
                "metadata",
                "template_ids",
                "id_maps",
                "_baseline_index",
                "_baseline_row",
                "col_sbp",
                "col_dbp",
                "_col_delta_sbp",
                "_col_delta_dbp",
                "_col_quality",
                "anchor_mode",
                "recompute_delta",
                "_delta_recomputed",
                "packed_subject_ids",
                "_pulsedb_id",
            ):
                setattr(self, a, getattr(parent, a))
            self.rows = np.asarray(rows) if rows is not None else parent.rows.copy()
        else:

            # ─── 1. Load arrays ────────────────────────────────────────────
            paths = setup_dataset_paths(args, root_dir)
            if paths is None:
                raise ValueError(
                    f"prepr_mode={args.prepr_mode!r}: no template store "
                    "of that name (utils.setup_dataset_paths)"
                )
            templates_path, index_path, metadata_path, template_ids_path = paths

            t0 = time.time()
            logging.info("Loading templates: %s", templates_path)
            self.templates = np.load(templates_path, mmap_mode="r")
            self.index = np.load(index_path, mmap_mode="r")
            # Copy-on-write: section 5b rewrites the Δ columns in memory. "r"
            # would make that a silent no-op target; "r+" would corrupt the
            # preprocessing output on disk.
            self.metadata = np.load(metadata_path, mmap_mode="c")
            self.template_ids = np.load(template_ids_path, mmap_mode="r")
            logging.info(
                "Loaded: templates=%s, index=%s, metadata=%s, template_ids=%s  (%.2fs)",
                self.templates.shape,
                self.index.shape,
                self.metadata.shape,
                self.template_ids.shape,
                time.time() - t0,
            )
            # A full-column write touches every page of a row-major array, so
            # metadata materialises entirely in RAM once 5b runs.
            logging.info(
                "metadata is copy-on-write: %.2f GB if fully "
                "materialised (a whole-column write does that)",
                self.metadata.nbytes / 1e9,
            )

            id_maps_path = Path(root_dir) / args.dataset / "id_maps.joblib"
            if not id_maps_path.exists():
                raise FileNotFoundError(
                    f"Expected id_maps.joblib at {id_maps_path}. "
                    "Was the preprocessing pipeline run?"
                )
            self.id_maps = joblib.load(id_maps_path)
            logging.info("Loaded id_maps from %s", id_maps_path)

            n = len(self.templates)
            if len({n, len(self.index), len(self.metadata), len(self.template_ids)}) != 1:
                raise RuntimeError(
                    f"Length mismatch: templates={n}, index={len(self.index)}, "
                    f"metadata={len(self.metadata)}, template_ids={len(self.template_ids)}"
                )

            # ─── 1b. Extra modalities (early fusion: one channel each) ────
            self._modalities, self._streams = self._load_modalities(args, templates_path)

            # ─── 2. Cache metadata column indices ─────────────────────────
            self._col_delta_sbp = self.meta_col("delta_sbp")
            self._col_delta_dbp = self.meta_col("delta_dbp")
            self.col_sbp = self.meta_col("sbp")
            self.col_dbp = self.meta_col("dbp")
            self._col_quality = self.meta_col("quality")

            # ─── 2b. Every metadata column the filters below read, gathered
            #         ONCE into RAM as float64. Each fancy read of one column
            #         touched every page of the row-major memory map, and the
            #         NaN filter, the baseline index and the Δ rewrite did about
            #         eleven of them. Released after the rewrite (5b).
            self._mc = {
                n: i
                for i, n in enumerate(
                    (
                        "sbp",
                        "dbp",
                        "baseline_sbp",
                        "baseline_dbp",
                        "delta_sbp",
                        "delta_dbp",
                        "quality",
                    )
                )
            }
            self._meta = np.asarray(
                self.metadata[
                    :,
                    [
                        self.col_sbp,
                        self.col_dbp,
                        self.meta_col("baseline_sbp"),
                        self.meta_col("baseline_dbp"),
                        self._col_delta_sbp,
                        self._col_delta_dbp,
                        self._col_quality,
                    ],
                ],
                dtype=np.float64,
            )

            # ─── 3. Packed subject identity (needed by every filter below) ─
            self._pulsedb_id = resolve_pulsedb_id(args, self.id_maps)
            if self._pulsedb_id is not None and "merged" not in str(
                getattr(args, "prepr_mode", "")
            ):
                # Single-cohort store: resolve_pulsedb_id assumes dataset_id 0,
                # but the id on disk is whatever preprocessing wrote (the
                # balanced pulseDB store ships 4). Without this the fold below
                # matches no row and Vital/MIMIC subjects sharing an id fuse.
                self._pulsedb_id = int(self.index[0, INDEX_COL_DATASET_ID])
            if self._pulsedb_id is not None:
                logging.info(
                    "PulseDB cohort is dataset_id %d: folding "
                    "setting_id into its subject key (Vital and "
                    "MIMIC number subjects independently)",
                    self._pulsedb_id,
                )
            self.packed_subject_ids = pack_subject_ids(self.index, self._pulsedb_id)

            # ─── 4. Build rows: start with all, apply filters in sequence ──
            rows = np.arange(len(self.templates))

            # 4b. NaN-target filter
            sbp, dbp = self._meta[:, 0], self._meta[:, 1]
            finite_mask = np.isfinite(self._meta[:, :4]).all(axis=1)
            if label_filter == "labeled":
                keep_mask = finite_mask
            elif label_filter == "all":
                keep_mask = np.ones_like(finite_mask, dtype=bool)
            else:
                raise ValueError(f"label_filter must be 'labeled' or 'all', got {label_filter!r}")
            n_before = len(rows)
            rows = rows[keep_mask]
            n_dropped = n_before - len(rows)
            if n_dropped > 0:
                frac = 100.0 * n_dropped / max(n_before, 1)
                n_subj = len(np.unique(self.packed_subject_ids[rows]))
                logging.info(
                    "Dropped %d/%d rows with NaN delta targets (%.1f%%) — %d subjects remain",
                    n_dropped,
                    n_before,
                    frac,
                    n_subj,
                )
                if frac > 50:
                    logging.warning(
                        "More than half of rows had NaN targets — check the "
                        "preprocessing pipeline filled delta_sbp/delta_dbp correctly."
                    )

            # 4c. BP-range outlier filter, on when data.remove_bp_outliers
            # (--remove_bp_outliers). data.bp_range = [sbp_lo, sbp_hi, dbp_lo,
            # dbp_hi] mmHg, inclusive. Precedence: config_fixed.yaml < --config
            # overlay < CLI flag (bp_range itself has none). Applied BEFORE
            # baseline selection and the split, so an outlier is never a
            # subject's baseline and template and 10 s runs drop the same
            # measurements. NaN sbp/dbp compare False and stay with label_filter.
            # Aurora ships dbp = 0 for 56 "Exercise challenge start" rows.
            bp_range = getattr(args, "bp_range", None)
            if getattr(args, "remove_bp_outliers", False):
                if bp_range is None:
                    raise ValueError("remove_bp_outliers is on but data.bp_range " "is not set")
                # pylint: disable-next=not-an-iterable
                s_lo, s_hi, d_lo, d_hi = (float(v) for v in bp_range)
                r_sbp, r_dbp = sbp[keep_mask], dbp[keep_mask]
                out = (r_sbp < s_lo) | (r_sbp > s_hi) | (r_dbp < d_lo) | (r_dbp > d_hi)
                n_subj_hit = len(np.unique(self.packed_subject_ids[rows[out]]))
                n_before = len(rows)
                rows = rows[~out]
                logging.info(
                    "BP-range filter SBP %g-%g / DBP %g-%g mmHg: "
                    "dropped %d/%d rows (%.2f%%) from %d subjects — "
                    "%d subjects remain",
                    s_lo,
                    s_hi,
                    d_lo,
                    d_hi,
                    int(out.sum()),
                    n_before,
                    100.0 * out.sum() / max(n_before, 1),
                    n_subj_hit,
                    len(np.unique(self.packed_subject_ids[rows])),
                )

            self.rows = rows

            # ─── 5. Baselines (after self.rows is final) ──────────────────
            # Always built: every sample is (x_event, x_baseline).
            #
            # anchor_mode picks HOW that second row is chosen. The value comes
            # from args only (CLI --anchor_mode, or the same key under data: in
            # the YAML after flatten_cfg_onto_args); no per-call override.
            self.anchor_mode = str(getattr(args, "anchor_mode", "reference"))
            if self.anchor_mode not in ("reference", "anchor"):
                raise ValueError(
                    f"anchor_mode={self.anchor_mode!r} not in " "{'reference', 'anchor'}"
                )
            # The offset handed to the model is the anchor's own stored delta.
            # Rewriting Δ against the selected template drives that offset to
            # exactly 0 (the anchor self-pairs), so the two are mutually
            # exclusive rather than merely redundant. main.py refuses the
            # combination too; this guard covers direct construction (direct callers).
            if self.anchor_mode == "anchor" and bool(getattr(args, "recompute_delta", True)):
                raise ValueError(
                    "anchor_mode='anchor' requires recompute_delta=False: the "
                    "offset is the anchor's stored delta, which the Δ rewrite "
                    "would set to 0 for every pair."
                )
            # baseline_select='first': the subject's first row in acquisition
            # order (the anchor ordering), but Δ is still rewritten against it
            # (5b) - no offset, so it runs with recompute_delta and the BP filter.
            self.baseline_select = str(getattr(args, "baseline_select", "reference"))
            if self.baseline_select not in ("reference", "first", "mean"):
                raise ValueError(
                    f"baseline_select={self.baseline_select!r} not in "
                    "{'reference', 'first', 'mean'}"
                )
            select = (
                "anchor"
                if (self.anchor_mode == "anchor" or self.baseline_select == "first")
                else "mean" if self.baseline_select == "mean" else "reference"
            )
            self._baseline_index = self._build_baseline_index(
                bp_tol=getattr(args, "baseline_bp_tol", 5.0), select=select
            )

            # Drop rows whose subject has no baseline. Keyed on the PACKED id,
            # matching _build_baseline_index — a raw-id mask lets a subject
            # through on the strength of a same-id subject in another cohort,
            # and then hands it that other cohort's baseline template.
            valid_subj = np.fromiter(
                self._baseline_index.keys(), dtype=np.int64, count=len(self._baseline_index)
            )
            keep = np.isin(self.packed_subject_ids[self.rows], valid_subj)
            dropped = int((~keep).sum())
            if dropped:
                frac = 100.0 * dropped / max(len(self.rows), 1)
                logging.info(
                    "Dropped %d rows (%.1f%%) whose subject has no " "baseline", dropped, frac
                )
                if frac > 25:
                    logging.warning(
                        "Baseline selection removed %.1f%% of rows — check the "
                        "baseline_index line above before trusting this run.",
                        frac,
                    )
            self.rows = self.rows[keep]

            self._build_baseline_row_lookup()

            # ─── 5b. Rewrite Δ against the SELECTED baseline template ─────
            self.recompute_delta = bool(getattr(args, "recompute_delta", True))
            self._overwrite_delta_columns()
            del self._meta  # every reader below goes through metadata (rewritten)

            # ─── 5c. PulseDB downsample — AFTER 5b, so the stratification
            #         uses the corrected Δ. See the module docstring. ────────
            if args.downsample_pulse is not None and args.stage == "pretraining":
                logging.info(
                    "PulseDB downsample target: %d (stratified on the " "REWRITTEN Δ)",
                    args.downsample_pulse,
                )
                pulsedb_id = (
                    self.id_maps["dataset_map"]["pulseDB"] if "merged" in args.prepr_mode else 0
                )

                # Mask over `rows`, not over the whole index, so this stays
                # correct if a filter is ever inserted above.
                rows = self.rows
                ds_ids = np.asarray(self.index[rows, INDEX_COL_DATASET_ID])
                pulse_mask = ds_ids == pulsedb_id
                pulse_rows = rows[pulse_mask]
                other_rows = rows[~pulse_mask]

                if len(pulse_rows) == 0:
                    logging.warning("downsample_pulse=True but no PulseDB rows found")
                elif len(pulse_rows) <= args.downsample_pulse:
                    logging.info(
                        "PulseDB already <= target (%d <= %d); skipping downsample",
                        len(pulse_rows),
                        args.downsample_pulse,
                    )
                else:
                    kept_pulsedb_rows = downsample_per_subject_stratified(
                        rows=pulse_rows,
                        index=self.index,
                        # CORRECTED Δ — this block must stay after 5b.
                        # Stratifying on the stored delta balances a quantity
                        # that differs from the label by a per-subject constant.
                        sbp_vals=self.metadata[pulse_rows, self._col_delta_sbp],
                        target_n=args.downsample_pulse,
                        stratify_by="sbp",
                        strategy="proportional_subject",
                        seed=getattr(args, "seed", 42),
                        subject_ids=self.packed_subject_ids[pulse_rows],
                    )
                    self.rows = np.sort(np.concatenate([other_rows, kept_pulsedb_rows]))
                    rows = self.rows
                    n_subj = len(np.unique(self.packed_subject_ids[rows]))
                    logging.info(
                        "PulseDB downsample: %d -> %d (total=%d rows, %d subjects)",
                        len(pulse_rows),
                        len(kept_pulsedb_rows),
                        len(rows),
                        n_subj,
                    )

            # ─── 6. Diagnostic ────────────────────────────────────────────
            if "all_merged" in args.source_dataset:
                id_to_name = {v: k for k, v in self.id_maps["dataset_map"].items()}
                unique, counts = np.unique(
                    self.index[self.rows, INDEX_COL_DATASET_ID], return_counts=True
                )
                logging.info("Datasets present in self.rows:")
                for d, c in zip(unique, counts):
                    name = id_to_name.get(int(d), f"unknown({d})")
                    logging.info("  %-25s (id=%d): %d", name, d, c)

        if parent is None:
            logging.info(
                "After filtering: N=%d (from %d) | templates=%s, index=%s, "
                "metadata=%s, template_ids=%s",
                len(self.rows),
                len(self.templates),
                self.templates.shape,
                self.index.shape,
                self.metadata.shape,
                self.template_ids.shape,
            )

    # ----------------------------------------------------------------- #
    # Helpers
    # ----------------------------------------------------------------- #
    def meta_col(self, attr: str) -> int:
        """Column index of metadata attribute `attr` (shifted by one in *_with_id stores)."""
        base = self.id_maps["metadata_cols"][attr]
        return base + 1 if self.template_ids is not None else base

    def _build_baseline_index(self, bp_tol: float = 5.0, select: str = "reference"):
        """Per-subject baseline template, keyed by PACKED subject id.

        `select="anchor"` takes the subject's FIRST row in source order and
        ignores bp_tol, quality and every BP value. The row is then not the
        subject's reference state but simply their earliest usable recording,
        and its own measured delta is handed to the model as an offset (see
        `anchor_mode`). Because nothing is ranked on BP, no subject is dropped
        for missing the tolerance — every subject with at least one row gets an
        anchor, so this mode keeps at least as many subjects as "reference".

        A row is ELIGIBLE when its own delta_sbp and delta_dbp are both within
        `bp_tol` of zero. Since the stored delta is per row (own BP - that row's
        reference BP), this compares every row against ITS OWN reference, which
        is what makes multi-session subjects work: reading ref_sbp/ref_dbp from
        srows[0] and comparing everything to that single pair rejects a row
        matching one channel but not the other.

        NO SUBJECT IS DROPPED FOR MISSING THE TOLERANCE. Section 5b rewrites Δ
        as (event BP - selected baseline BP), which is exact for ANY choice of
        template, so bp_tol is no longer a correctness gate — it only marks how
        far the reference sits from the subject's centre. A subject with no
        eligible row keeps its closest row and is counted in `n_out_of_tol`.
        Only all-NaN-delta subjects are dropped, because they cannot be ranked
        at all.

        Ranking is on the JOINT distance max(|Δsbp|, |Δdbp|), matching the
        eligibility test. Ranking on |Δsbp| alone let a candidate at
        (0.1, 4.9) beat one at (0.2, 0.0).

        Quality is a TIE-BREAK ONLY, never a filter: a subject whose quality
        column is all-NaN still has a perfectly good baseline, it just cannot be
        ranked by quality. In practice `diffs` is continuous so exact ties are
        rare and the quality key seldom decides anything.
        """
        mc, meta = self._mc, self._meta
        qualities = meta[:, mc["quality"]]
        packed = self.packed_subject_ids

        # subject -> its rows (ascending), subjects in order of first appearance,
        # by a stable argsort instead of a per-row Python loop
        rows_all = np.asarray(self.rows)
        sp_all = np.asarray(packed[rows_all], dtype=np.int64)
        order = np.argsort(sp_all, kind="stable")
        sp_s, rows_s = sp_all[order], rows_all[order]
        bounds = np.flatnonzero(np.r_[True, sp_s[1:] != sp_s[:-1], True])
        first = sorted(range(len(bounds) - 1), key=lambda i: order[bounds[i]])
        subject_to_rows = {int(sp_s[bounds[i]]): rows_s[bounds[i] : bounds[i + 1]] for i in first}

        subject_to_best = {}
        n_total = len(subject_to_rows)
        n_all_nan = n_quality_fallback = n_out_of_tol = 0
        out_of_tol = []

        if select == "anchor":
            # Earliest recording by the ACQUISITION columns (case, segment,
            # template) — those between subject_id and the setting/augmented
            # pair, so the slice follows the index width. Not min(row): file
            # order matches acquisition order on the aurora stores but not on
            # pulseDB (1.07% of subjects), where it picks a later recording and
            # loses the prospective property. No BP or quality is read.
            order_cols = list(range(INDEX_COL_SUBJECT_ID + 1, self.index.shape[1] - 2))
            if not order_cols:
                raise RuntimeError(
                    f"anchor_mode='anchor' needs source-order columns at "
                    f"{INDEX_COL_SUBJECT_ID + 1}:-2; index has "
                    f"{self.index.shape[1]} columns"
                )
            rows = np.asarray(self.rows)
            sp = packed[rows]
            keys = [np.asarray(self.index[rows, c], dtype=np.int64) for c in order_cols]
            # lexsort takes the PRIMARY key last: subject, then source order.
            order = np.lexsort((*reversed(keys), sp))
            sp_s, rows_s = sp[order], rows[order]
            first = np.flatnonzero(np.r_[True, sp_s[1:] != sp_s[:-1]])
            subject_to_best = {int(sp_s[i]): int(rows_s[i]) for i in first}
            logging.info(
                "baseline_index: %d/%d subjects | %s "
                "(first valid row by index[:, %d:-2] after the BP filter; "
                "bp_tol/quality unused, no subject dropped)",
                len(subject_to_best),
                n_total,
                (
                    "anchor_mode='anchor'"
                    if getattr(self, "anchor_mode", "") == "anchor"
                    else "baseline_select='first'"
                ),
                order_cols[0],
            )
            return subject_to_best

        if select == "mean":
            # baseline_select='mean': the row nearest the subject's MEAN (SBP, DBP) over its
            # rows after the BP filter, ranked on the joint distance max(|dSBP|, |dDBP|) as
            # the reference choice is; quality breaks ties. Δ is rewritten against it (5b).
            for sid, srows in subject_to_rows.items():
                sbp, dbp = meta[srows, mc["sbp"]], meta[srows, mc["dbp"]]
                finite = np.isfinite(sbp) & np.isfinite(dbp)
                if not finite.any():
                    n_all_nan += 1
                    continue
                srows, sbp, dbp = srows[finite], sbp[finite], dbp[finite]
                joint = np.maximum(np.abs(sbp - sbp.mean()), np.abs(dbp - dbp.mean()))
                q = qualities[srows]
                q_key = np.where(np.isfinite(q), q, -np.inf)
                subject_to_best[sid] = int(srows[np.lexsort((-q_key, joint))[0]])
            logging.info(
                "baseline_index: %d/%d subjects | baseline_select='mean' (row nearest "
                "the subject's mean SBP/DBP after the BP filter) | all_NaN=%d (dropped)",
                len(subject_to_best),
                n_total,
                n_all_nan,
            )
            return subject_to_best

        for sid, srows in subject_to_rows.items():
            d_sbp = meta[srows, mc["delta_sbp"]]
            d_dbp = meta[srows, mc["delta_dbp"]]

            finite = np.isfinite(d_sbp) & np.isfinite(d_dbp)
            if not finite.any():
                n_all_nan += 1
                continue

            joint = np.maximum(np.abs(d_sbp), np.abs(d_dbp))
            eligible = finite & (joint <= bp_tol)

            if eligible.any():
                pick = eligible
            else:
                pick = finite
                n_out_of_tol += 1
                # Report ONE row's values, not two independent minima over
                # different rows — that is what produced impossible entries
                # like "closest |delta_sbp|=0.00, |delta_dbp|=0.00" for a
                # subject no single row satisfied.
                k = int(np.argmin(joint[finite]))
                out_of_tol.append(
                    (
                        sid,
                        float(np.abs(d_sbp[finite])[k]),
                        float(np.abs(d_dbp[finite])[k]),
                        float(joint[finite][k]),
                    )
                )

            cand = srows[pick]
            diffs = joint[pick]
            q = qualities[cand]
            usable = np.isfinite(q)
            if not usable.any():
                n_quality_fallback += 1
                q_key = np.zeros(len(cand))  # rank on distance alone
            else:
                q_key = np.where(usable, q, -np.inf)  # NaN loses ties, not rows

            order = np.lexsort((-q_key, diffs))  # last key = primary
            subject_to_best[sid] = int(cand[order[0]])

        logging.info(
            "baseline_index: %d/%d subjects | %d (%.1f%%) outside bp_tol=%.1f "
            "(KEPT — Δ is exact for any template, the reference just sits "
            "further from the subject's centre) | all_delta_NaN=%d (dropped) | "
            "quality_all_NaN=%d",
            len(subject_to_best),
            n_total,
            n_out_of_tol,
            100.0 * n_out_of_tol / max(n_total, 1),
            bp_tol,
            n_all_nan,
            n_quality_fallback,
        )

        if n_quality_fallback:
            logging.info(
                "  %d subjects had no finite quality among their "
                "candidates; ranked on |Δ| distance alone rather than "
                "dropped.",
                n_quality_fallback,
            )

        if n_out_of_tol:
            name_map = getattr(self, "dataset_name_map", {})
            for sid, md_sbp, md_dbp, md_joint in out_of_tol[:5]:
                ds_id, raw = unpack_subject_id(sid, getattr(self, "_pulsedb_id", None))
                logging.info(
                    "  %s/sid=%d: best row |Δsbp|=%.2f |Δdbp|=%.2f " "(joint=%.2f)",
                    name_map.get(ds_id, f"ds{ds_id}"),
                    raw,
                    md_sbp,
                    md_dbp,
                    md_joint,
                )
            if len(out_of_tol) > 5:
                logging.info("  ... and %d more", len(out_of_tol) - 5)

        if not subject_to_best:
            raise RuntimeError(
                "baseline_index is empty: every subject has all-NaN delta_sbp/"
                "delta_dbp. Check that the preprocessing pipeline writes delta "
                "as (own - baseline), and that baseline rows survive the NaN "
                "filter."
            )
        return subject_to_best

    def _build_baseline_row_lookup(self):
        """Returns the vectorised subject -> baseline-row map, aligned to METADATA row order.

        The alignment is to metadata rows (not to self.rows), so the map can be
        indexed with a raw row index.

        `_baseline_index` is {packed_sid: row}; the Δ rewrite in 5b needs the
        baseline row for millions of rows at once, and a dict lookup per row is
        far too slow. Rows whose subject has no baseline get -1; 5b leaves those
        Δ as NaN, and they have already been dropped from self.rows.
        """
        packed = np.asarray(self.packed_subject_ids, dtype=np.int64)
        bl = np.full(len(packed), -1, dtype=np.int64)

        if self._baseline_index:
            sids = np.fromiter(
                self._baseline_index.keys(), dtype=np.int64, count=len(self._baseline_index)
            )
            rows = np.fromiter(
                self._baseline_index.values(), dtype=np.int64, count=len(self._baseline_index)
            )
            order = np.argsort(sids)
            sids, rows = sids[order], rows[order]
            pos = np.clip(np.searchsorted(sids, packed), 0, len(sids) - 1)
            hit = sids[pos] == packed
            bl[hit] = rows[pos][hit]

        self._baseline_row = bl
        return bl

    def _overwrite_delta_columns(self):
        """Rewrites metadata's delta_sbp/delta_dbp IN MEMORY against the SELECTED baseline template.

        The new value is (event BP - SELECTED baseline template BP).

        Why: the stored delta is relative to the PREPROCESSING reference,
        delta_e = SBP_e - ref_e, while the pair the model is shown differs by
        SBP_e - SBP_b. The selected template only satisfies
        |SBP_b - ref_b| <= bp_tol, not 0, and because it is chosen ONCE per
        subject that residual is a per-subject CONSTANT — a systematic shift of
        that subject's entire Δ distribution, not noise that averages out. The
        correct label is recoverable from the inputs (the model sees x_b), so
        the stored value is a mislabelled target rather than irreducible noise.

        Absolute sbp/dbp are used rather than (delta_e - delta_b): those two
        agree only when event and baseline share a reference, which fails for
        multi-session subjects. SBP_e - SBP_b is correct unconditionally, and
        both columns are guaranteed finite by label_filter="labeled".

        Correcting the DATA once, here, means every downstream reader —
        get_targets, __getitem__, _drop_nan_targets, the PulseDB stratifier,
        describe() — sees corrected values with no special handling, and there
        is no second code path that can silently drift out of sync.
        """
        if getattr(self, "_delta_recomputed", False):
            return  # views share the array; never apply twice

        if not self.recompute_delta:
            if self.anchor_mode == "anchor":
                # Same per-subject offset, but here it is the design rather than
                # a defect: Δ stays relative to the preprocessing reference and
                # the anchor's own Δ is supplied per sample so the model can
                # correct that offset itself.
                logging.info(
                    "anchor_mode='anchor': Δ left relative to the preprocessing "
                    "reference; the anchor's own Δ is supplied per sample as the "
                    "offset."
                )
            else:
                logging.warning(
                    "recompute_delta=False: Δ stays relative to the preprocessing "
                    "reference, so the targets are NOT the difference between the "
                    "two waveforms the model is shown. Every metric, the RnC "
                    "ordering and the Dist KDE inherit a per-subject offset."
                )
            self._delta_recomputed = True
            return

        if not self.metadata.flags.writeable:
            raise RuntimeError(
                "metadata is read-only — open it with mmap_mode='c' "
                "(copy-on-write) so the Δ columns can be rewritten in memory. "
                "Do NOT use 'r+': that modifies the file on disk."
            )

        bl = self._baseline_row
        have = bl >= 0
        mc, meta = self._mc, self._meta
        pairs = ((self._col_delta_sbp, mc["sbp"]), (self._col_delta_dbp, mc["dbp"]))

        # Offset diagnostic, measured BEFORE the write (afterwards it is 0 by
        # construction). Compare per-subject SD against the overall SD: ~0
        # per-subject confirms a fixed per-subject shift rather than noise.
        old = meta[have, mc["delta_sbp"]]
        new = meta[have, mc["sbp"]] - meta[bl[have], mc["sbp"]]
        off = old - new
        off = off[np.isfinite(off)]
        if off.size:
            logging.info(
                "delta rewrite: offset (stored - true) over %d rows | "
                "mean=%+.3f sd=%.3f |max|=%.3f mmHg",
                off.size,
                off.mean(),
                off.std(),
                np.abs(off).max(),
            )

        for d_col, a in pairs:
            vals = np.full(len(bl), np.nan, dtype=np.float64)
            vals[have] = meta[have, a] - meta[bl[have], a]
            self.metadata[:, d_col] = vals.astype(self.metadata.dtype)

        self._delta_recomputed = True
        logging.info(
            "delta_sbp/delta_dbp rewritten against the selected "
            "baseline template (%d rows; %d left NaN — no baseline). "
            "Baseline rows now self-pair to exactly 0.",
            int(have.sum()),
            int((~have).sum()),
        )

    # ----------------------------------------------------------------- #
    # Sample fetching
    # ----------------------------------------------------------------- #
    def _load_modalities(self, args, templates_path):
        """Memory-map one array per entry of args.modalities, in that order.

        ["ppg"] (the default) resolves to self.templates itself, so the
        single-channel path is untouched. Every other array must have the
        PPG file's row count: the multimodal 3-peak sets were cut from the
        same beats, so row i of vpg is the derivative of row i of ppg.
        """
        names = [str(m) for m in (getattr(args, "modalities", None) or ["ppg"])]
        streams = []
        for m in names:
            if m not in MODALITY_TOKENS:
                raise ValueError(f"unknown modality {m!r}; legal: " f"{sorted(MODALITY_TOKENS)}")
            tok = MODALITY_TOKENS[m]
            if tok == "ppg":
                streams.append(self.templates)
                continue
            path = str(templates_path).replace("ppg_templates", f"{tok}_templates")
            if path == str(templates_path) or not Path(path).exists():
                raise FileNotFoundError(
                    f"modality {m!r}: {path} not found next to {templates_path}. "
                    "Only the multimodal 3-peak sets carry it (pulseDB/aurora "
                    "downsampled_50, znorm_subj_padded_aurora_*_filt)."
                )
            arr = np.load(path, mmap_mode="r")
            if arr.shape != self.templates.shape:
                raise RuntimeError(
                    f"modality {m!r}: shape {arr.shape} != " f"templates {self.templates.shape}"
                )
            logging.info("Loaded modality %s: %s  shape=%s", m, path, arr.shape)
            streams.append(arr)
        if len(names) > 1:
            logging.info(
                "Input channels: %s -> x is (%d, L); arch.in_channels " "must be %d",
                names,
                len(names),
                len(names),
            )
        return names, streams

    def _fetch_x(self, idx: int) -> torch.Tensor:
        """Input tensor for row `idx`: (C, L), one channel per modality.

        C=1 (ppg only) is the historical path and returns templates[idx].
        """
        if len(self._streams) == 1:
            return torch.from_numpy(self._streams[0][idx].copy()).float()
        # each stored row is (1, L); concatenating on axis 0 gives (C, L)
        return torch.from_numpy(
            np.concatenate([np.asarray(a[idx], dtype=np.float32) for a in self._streams], axis=0)
        )

    def __getitem__(self, i):
        idx = int(self.rows[i])
        subject_id = int(self.packed_subject_ids[idx])
        dataset_id = int(self.index[idx, INDEX_COL_DATASET_ID])
        unique_id = int(self.template_ids[idx])
        target = torch.tensor(
            [
                float(self.metadata[idx, self._col_delta_sbp]),
                float(self.metadata[idx, self._col_delta_dbp]),
            ],
            dtype=torch.float32,
        )
        x = self._fetch_x(idx)
        x_baseline = self._fetch_x(int(self._baseline_row[idx]))

        return x, x_baseline, target, subject_id, unique_id, dataset_id

    def __len__(self):
        return len(self.rows)

    def subset(self, rows) -> "DeltaPPGDataset":
        """A view on `rows` that shares every array with this dataset."""
        return DeltaPPGDataset(parent=self, rows=rows)

    def get_targets(self) -> np.ndarray:
        """Returns the (N, 2) Δ targets of the current rows.

        The Δ columns were rewritten in section 5b, so a plain read already returns (event BP -
        selected baseline BP).
        """
        return np.asarray(
            self.metadata[np.ix_(self.rows, [self._col_delta_sbp, self._col_delta_dbp])],
            dtype=np.float64,
        )

    targets = get_targets


class RCEDataset(DeltaPPGDataset):
    """DeltaPPGDataset with configurable target columns, dataset holdout and sampler attributes.

    The extra attributes are the ones SubjectIIDBatchSampler needs.

    The Siamese pipeline always consumes (x_event, x_baseline), so the parent
    always builds the baseline index and always drops rows without a baseline —
    which is what R1-R4 require. There is no step/mode switch.
    """

    EXTRA_ATTRS = (
        "target_cols",
        "target_idx",
        "n_outputs",
        "sbp_idx",
        "dbp_idx",
        "dataset_id_col",
        "dataset_name_map",
        "holdout_ids",
    )

    def __init__(
        self,
        args=None,
        root_dir=None,
        rows=None,
        parent=None,
        *,
        label_filter="labeled",
        target_cols=("delta_sbp", "delta_dbp"),
        holdout_datasets=None,
        exclude_baseline_rows=False,
    ):
        """Initializes the dataset; see the class docstring for the pairing rules.

        With `parent`, the extras are copied from it and the three options below
        are ignored.

        Args:
            args: as in DeltaPPGDataset.
            root_dir: as in DeltaPPGDataset.
            rows: as in DeltaPPGDataset.
            parent: as in DeltaPPGDataset.
            label_filter: as in DeltaPPGDataset.
            target_cols: metadata column names of the targets, in output order
                (default ("delta_sbp", "delta_dbp")); rows with a NaN target are dropped.
            holdout_datasets: dataset names to exclude (merged stores only; resolved
                with resolve_dataset_ids, so an unknown name raises ValueError).
            exclude_baseline_rows: drop each subject's own baseline template from the
                event rows (drop_baseline_rows); the baseline index is kept.
        """
        if parent is not None:
            # View: parent's __init__ copies the mmaps; carry our extras across
            # too, otherwise every subset() would revert to the default targets.
            super().__init__(parent=parent, rows=rows, label_filter=label_filter)
            for a in self.EXTRA_ATTRS:
                setattr(self, a, getattr(parent, a))
            self._attach_group_ids()
            return

        super().__init__(args=args, root_dir=root_dir, rows=rows, label_filter=label_filter)

        if "merged" in args.prepr_mode:
            self.dataset_name_map = {v: k for k, v in self.id_maps["dataset_map"].items()}
        else:
            # A single-cohort store is one dataset, but NOT necessarily under
            # dataset_id 0: the Aurora stores ship 0, while
            # vitalDB ships its preprocessing-space id (9). Hardcoding 0 left
            # every vitalDB label as "ds9". Read the ids actually present.
            ids = np.unique(np.asarray(self.index[:, INDEX_COL_DATASET_ID], dtype=np.int64))
            self.dataset_name_map = {int(i): args.dataset for i in ids}

        # --- target columns ---
        self.target_cols = tuple(target_cols)
        self.target_idx = [self.meta_col(c) for c in self.target_cols]
        self.n_outputs = len(self.target_cols)
        # Absolute SBP of the SELECTED baseline row, for UFusion's 'sbp_b'
        # term. Read from the 'sbp' column AT THE BASELINE ROW -- not from
        # 'baseline_sbp', which is the preprocessing reference and differs once
        # recompute_delta rewrites delta against the selected template.
        self.sbp_idx = self.meta_col("sbp")
        self.dbp_idx = self.meta_col("dbp")  # 'dbp_b', same rule (24 Oct 2026)
        logging.info(
            "[RCE] targets=%s -> metadata cols %s", list(self.target_cols), self.target_idx
        )

        # The parent's NaN filter (section 4b) covers sbp/dbp/baseline_sbp/
        # baseline_dbp. If the requested targets are not that set, re-check
        # them here so a NaN can never reach the Huber gradient.
        self._drop_nan_targets()

        # --- holdout ---
        if "merged" in args.prepr_mode:
            self.holdout_ids = resolve_dataset_ids(
                holdout_datasets or [], self.id_maps["dataset_map"]
            )
        else:
            self.holdout_ids = []

        if self.holdout_ids:
            self.rows = apply_dataset_holdout(
                self.rows, self.index, self.holdout_ids, self.dataset_name_map
            )

        # Group ids first: drop_baseline_rows() reports subject loss and needs
        # packed_subject_ids to exist.
        self._attach_group_ids()

        if exclude_baseline_rows:
            self.drop_baseline_rows()

    # ------------------------------------------------------------------ #
    def baseline_row_mask(self):
        """Returns a mask over self.rows marking each subject's own baseline template.

        Boolean over self.rows: True where the row IS a subject's own baseline
        template, i.e. a row `_baseline_index` points at.

        Such a row is a degenerate sample: paired with itself it gives
        x_event == x_baseline exactly, so Delta z is identically zero under
        subtraction fusion regardless of encoder weights, and after the section
        5b rewrite the target is EXACTLY 0 (SBP_b - SBP_b), not merely within
        bp_tol of it. The loss drops on these without the model
        learning anything, and there is exactly one per subject — a
        non-trivial share in a small cohort, all sitting at the mode of the
        target distribution.
        """
        # No `_use_baseline` guard: baselines are always built in this version
        # (every sample is (x_event, x_baseline)). Guarding on an attribute
        # that no longer exists would make this silently return all-False.
        idx = getattr(self, "_baseline_index", None)
        if not idx:
            return np.zeros(len(self.rows), dtype=bool)
        base_rows = np.fromiter((int(r) for r in idx.values()), dtype=np.int64, count=len(idx))
        return np.isin(np.asarray(self.rows, dtype=np.int64), base_rows)

    def drop_baseline_rows(self):
        """Remove baseline templates from this dataset's EVENT rows, in place.

        The baseline INDEX is untouched, so every remaining row still has its
        partner to pair against.
        """
        mask = self.baseline_row_mask()
        n = int(mask.sum())
        if n == 0:
            logging.info("[RCE] no baseline rows to exclude")
            return self
        subj_before = np.unique(self.packed_subject_ids[self.rows]).size
        self.rows = self.rows[~mask]
        logging.info(
            "[RCE] excluded %d baseline template rows " "(%.2f%% of %d); %d event rows remain",
            n,
            100.0 * n / max(1, len(mask)),
            len(mask),
            len(self.rows),
        )
        if len(self.rows) == 0:
            raise ValueError("excluding baseline rows removed every row")
        subj_after = np.unique(self.packed_subject_ids[self.rows]).size
        if subj_after < subj_before:
            logging.warning(
                "[RCE] excluding baseline rows dropped %d "
                "subject(s) entirely — they had only their "
                "baseline template",
                subj_before - subj_after,
            )
        return self

    # ------------------------------------------------------------------ #
    def _attach_group_ids(self):
        """Attributes SubjectIIDBatchSampler.subset_group_ids() reads.

        Subject ids are packed with the dataset id because two cohorts can
        reuse the same raw subject_id; without packing, a merged run would
        treat them as one subject and the sampler's one-segment-per-subject
        guarantee would silently merge them.
        """
        self.dataset_id_col = INDEX_COL_DATASET_ID
        if getattr(self, "packed_subject_ids", None) is None:
            self.packed_subject_ids = pack_subject_ids(
                self.index, getattr(self, "_pulsedb_id", None)
            )

        raw = np.unique(self.index[self.rows, INDEX_COL_SUBJECT_ID]).size
        pk = np.unique(self.packed_subject_ids[self.rows]).size
        logging.info("[RCE] subjects: %d raw ids -> %d (dataset, subject) " "pairs", raw, pk)
        if pk != raw:
            logging.info(
                "  packing adds %d distinct subjects: raw ids "
                "reused across cohorts, plus PulseDB ids reused "
                "between Vital and MIMIC.",
                pk - raw,
            )

    def _drop_nan_targets(self):
        # t = np.asarray(self.metadata[np.ix_(self.rows, self.target_idx)],
        #                dtype=np.float64)
        t = self.get_targets()
        ok = np.isfinite(t).all(axis=1)
        if ok.all():
            logging.info("[RCE] no NaN in %s", list(self.target_cols))
            return
        for j, c in enumerate(self.target_cols):
            n = int((~np.isfinite(t[:, j])).sum())
            if n:
                logging.info("[RCE] %-14s NaN in %d rows", c, n)
        n_bad = int((~ok).sum())
        self.rows = self.rows[ok]
        logging.info(
            "[RCE] dropped %d rows with NaN targets (%.2f%%)",
            n_bad,
            100.0 * n_bad / max(1, len(ok)),
        )
        if len(self.rows) == 0:
            raise ValueError(f"every row has a NaN target in {self.target_cols}")

    # ------------------------------------------------------------------ #
    def subset(self, rows) -> "RCEDataset":
        # Overrides the parent, which hardcodes DeltaPPGDataset and would
        # drop target_cols on every split. `rows` is passed through verbatim —
        # baseline exclusion is decided by the caller (train.py applies it per
        # split), never re-applied here.
        """A view on `rows` that keeps target_cols; baseline exclusion is the caller's job."""
        return RCEDataset(parent=self, rows=rows)

    def __getitem__(self, i):
        idx = int(self.rows[i])
        subject_id = int(self.packed_subject_ids[idx])
        x = self._fetch_x(idx)
        # _baseline_row is the vectorised form of _baseline_index, indexed by
        # metadata row — same answer, no dict lookup per sample.
        b_row = int(self._baseline_row[idx])
        x_baseline = self._fetch_x(b_row)
        # Δ was rewritten in section 5b, so this plain read is already
        # (event BP - selected baseline BP).
        target = torch.tensor(
            [float(self.metadata[idx, c]) for c in self.target_idx], dtype=torch.float32
        )
        sample = (
            x,
            x_baseline,
            target,
            subject_id,
            int(self.template_ids[idx]),
            int(self.index[idx, INDEX_COL_DATASET_ID]),
            # index 6: the baseline row's own [SBP, DBP], always emitted
            # so the position is fixed; costs two metadata reads and is
            # ignored unless the fusion spec names 'sbp_b' / 'dbp_b'.
            torch.tensor(
                [
                    float(self.metadata[b_row, self.sbp_idx]),
                    float(self.metadata[b_row, self.dbp_idx]),
                ],
                dtype=torch.float32,
            ),
        )
        if self.anchor_mode == "anchor":
            # The anchor's own measured label, same columns and units as
            # `target`. Appended rather than folded into the tuple so that a
            # "reference" run collates exactly as before.
            sample = sample + (
                torch.tensor(
                    [float(self.metadata[b_row, c]) for c in self.target_idx], dtype=torch.float32
                ),
            )
        return sample

    def baseline_sbp_stats(self):
        """Mean/sd of the SELECTED baseline row's absolute SBP over this split.

        Whole-split statistics, computed once, so UFusion's 'sbp_b' term is an
        affine map with run-fixed constants -- absolute and subject-specific,
        not re-centred per batch.
        """
        b = np.asarray(self._baseline_row[self.rows], dtype=np.int64)
        v = np.asarray(self.metadata[b, self.sbp_idx], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(v.mean()), float(v.std())

    def baseline_dbp_stats(self) -> tuple[float, float]:
        """Mean/sd of the SELECTED baseline row's absolute DBP over this split.

        Same as baseline_sbp_stats, for UFusion's 'dbp_b' term.
        """
        b = np.asarray(self._baseline_row[self.rows], dtype=np.int64)
        v = np.asarray(self.metadata[b, self.dbp_idx], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(v.mean()), float(v.std())

    # ------------------------------------------------------------------ #
    def describe(self):
        """Logs and returns the per-dataset inventory AFTER every filter.

        The filters are NaN, baseline availability and holdout. These are the
        numbers to quote — what the model actually trains on, not what is on
        disk.
        """
        ds = np.asarray(self.index[self.rows, INDEX_COL_DATASET_ID], dtype=np.int64)
        subj = np.asarray(self.packed_subject_ids[self.rows], dtype=np.int64)
        # NOTE: subj is packed, so this count agrees with the split and the
        # sampler. It will exceed a raw-subject_id count on merged sources.
        t = self.get_targets()
        c0 = self.target_cols[0]

        out = []
        logging.info("=" * 80)
        logging.info(
            " Dataset inventory after filtering | %d templates, " "%d subjects, %d datasets",
            len(self.rows),
            len(np.unique(subj)),
            len(np.unique(ds)),
        )
        logging.info(
            " %-24s %6s %11s %9s %18s", "dataset", "subj", "templates", "tpl/subj", f"{c0} mean+-sd"
        )
        logging.info("-" * 80)
        for d in np.unique(ds):
            m = ds == d
            n_t, n_s = int(m.sum()), int(np.unique(subj[m]).size)
            name = self.dataset_name_map.get(int(d), f"ds{int(d)}")
            logging.info(
                " %-24s %6d %11d %9.1f %9.1f +- %-6.1f",
                name,
                n_s,
                n_t,
                n_t / max(1, n_s),
                np.nanmean(t[m, 0]),
                np.nanstd(t[m, 0]),
            )
            out.append(
                {"dataset_id": int(d), "dataset": name, "n_subjects": n_s, "n_templates": n_t}
            )
        logging.info("-" * 80)
        logging.info(
            " %-24s %6d %11d %9.1f %9.1f +- %-6.1f",
            "TOTAL",
            len(np.unique(subj)),
            len(self.rows),
            len(self.rows) / max(1, len(np.unique(subj))),
            np.nanmean(t[:, 0]),
            np.nanstd(t[:, 0]),
        )
        logging.info("=" * 80)
        return out

    def close(self):
        """Close every memory-mapped array of the store."""
        for a in ("templates", "index", "metadata", "template_ids"):
            o = getattr(self, a, None)
            if o is not None and getattr(o, "_mmap", None) is not None:
                o._mmap.close()  # pylint: disable=protected-access  # numpy memmap handle


# =========================================================================== #
# Collate / unpack — matches the real __getitem__ tuple
# =========================================================================== #
def delta_collate(batch):
    """Collates __getitem__ tuples into (x, x_b, target, meta) batched tensors.

    meta holds subject_id, uid and dataset_id; a 7th element (the baseline [SBP, DBP])
    becomes meta["sbp_b"] and meta["dbp_b"], and an 8th (anchor_mode="anchor")
    meta["y_anchor"].
    """
    xe = torch.stack([b[0] for b in batch])
    xb = torch.stack([b[1] for b in batch])
    y = torch.stack([b[2] for b in batch])
    meta = {
        "subject_id": torch.tensor([b[3] for b in batch], dtype=torch.long),
        "uid": torch.tensor([b[4] for b in batch], dtype=torch.long),
        "dataset_id": torch.tensor([b[5] for b in batch], dtype=torch.long),
    }
    # dataset_new emits the baseline [SBP, DBP] at index 6 and, under
    # anchor_mode="anchor", the anchor's own label at index 7. The archived
    # pre-September loaders (recompute_delta=False) still emit a plain 6-tuple, so these
    # keys are simply absent there and that path collates as before.
    if len(batch[0]) > 6:
        baseline_bp = torch.stack([b[6] for b in batch])
        meta["sbp_b"], meta["dbp_b"] = baseline_bp[:, 0], baseline_bp[:, 1]
    if len(batch[0]) > 7:
        meta["y_anchor"] = torch.stack([b[7] for b in batch])
    return xe, xb, y, meta


def unpack_delta_batch(batch, device):
    """The `unpack_fn` the training loop expects."""
    xe, xb, y, meta = batch
    return (
        (xe.to(device, non_blocking=True), xb.to(device, non_blocking=True)),
        y.to(device, non_blocking=True),
        meta,
    )


# =========================================================================== #
# Split helpers — thin wrappers over YOUR functions
# =========================================================================== #
def make_split_fn(args, base):
    """Returns split_fn(rows) -> (train_rows, val_rows, test_rows), dispatching on --split_mode.

    Modes:

      subject  stratify_by_subjects  — subject-disjoint, SBP-distribution
                                       matched. The default and the right
                                       choice for a single cohort.
      dataset  stratify_by_datasets  — dataset-disjoint; needs >= 3 cohorts and
                                       logs a warning below 6 (see split_fn).
    """
    col = base.meta_col(args.stratify_col)

    def split_fn(rows):
        rows = np.asarray(rows)
        y = np.asarray(base.metadata[rows, col], dtype=float)

        if args.split_mode == "subject":
            tr, va, te = stratify_by_subjects(
                base.index,
                rows,
                y,
                ratios=tuple(args.ratios),
                seed=args.seed,
                n_bins=args.split_bins,
                size_tolerance=args.split_size_tolerance,
                subject_ids=base.packed_subject_ids[rows],
                dataset_ids=(
                    np.asarray(base.index[rows, INDEX_COL_DATASET_ID])
                    if getattr(args, "split_per_dataset", True)
                    else None
                ),
            )

            plot_split_diagnostics(
                sbp_vals=y,
                rows=rows,
                train_rows=tr,
                val_rows=va,
                test_rows=te,
                subject_ids=base.packed_subject_ids[rows],
                dataset_ids=None,
                out_path=Path(args.out_dir) / "split_diagnostics.pdf",
                ratios=tuple(args.ratios),
                title=None,
            )

            return tr, va, te

        ds = np.asarray(base.index[rows, INDEX_COL_DATASET_ID], dtype=np.int64)
        n_ds = len(np.unique(ds))
        if n_ds < 3:
            raise ValueError(
                f"--split_mode dataset needs at least 3 datasets to fill "
                f"train/val/test, found {n_ds}. Every dataset goes entirely "
                f"into one split, so with fewer than 3 a split ends up empty."
            )
        if n_ds < 6:
            logging.warning(
                "--split_mode dataset with only %d datasets: each split gets "
                "1-2 whole cohorts, so val and test measure cross-cohort "
                "generalisation rather than in-distribution fit, and the split "
                "sizes will be whatever the cohort sizes happen to be. Early "
                "stopping on that val set selects for transfer, not fit — "
                "which may be what you want, but it is not comparable to a "
                "--split_mode subject run.",
                n_ds,
            )

        forced = None
        if args.force_test_datasets:
            ids = resolve_dataset_ids(args.force_test_datasets, base.id_maps["dataset_map"])
            forced = {d: "test" for d in ids}
            logging.info("[split] forcing datasets %s into test", args.force_test_datasets)

        return stratify_by_datasets(
            base.index,
            rows,
            ds,
            sbp_vals=y,
            ratios=tuple(args.ratios),
            stratify_by="sbp",
            n_bins=args.split_bins,
            forced=forced,
            seed=args.seed,
        )

    return split_fn


# =========================================================================== #
# --holdout_datasets
# =========================================================================== #
def resolve_dataset_ids(names, dataset_map):
    """Maps dataset NAMES from the CLI to the integer ids in index[:, INDEX_COL_DATASET_ID].

    Raises on an unknown name rather than silently holding out nothing — a typo
    would otherwise leak the held-out cohort into pretraining, which is exactly
    the failure this flag exists to prevent.
    """
    if not names:
        return []
    unknown = [n for n in names if n not in dataset_map]
    if unknown:
        raise ValueError(
            f"--holdout_datasets: unknown name(s) {unknown}. " f"Known: {sorted(dataset_map)}"
        )
    return [int(dataset_map[n]) for n in names]


def apply_dataset_holdout(rows, index, holdout_ids, id_to_name=None):
    """Remove every row belonging to a held-out dataset, with a per-cohort log."""
    if not holdout_ids:
        return rows
    rows = np.asarray(rows)
    ds = np.asarray(index[rows, INDEX_COL_DATASET_ID], dtype=np.int64)
    drop = np.isin(ds, np.asarray(holdout_ids, dtype=np.int64))
    id_to_name = id_to_name or {}

    for d in holdout_ids:
        n = int((ds == d).sum())
        logging.info(
            "[holdout] excluding %-22s (id=%d): %d rows", id_to_name.get(d, f"ds{d}"), d, n
        )
        if n == 0:
            logging.warning(
                "[holdout] dataset id=%d matched 0 rows — is it "
                "present in this prepr_mode's index?",
                d,
            )

    kept = rows[~drop]
    logging.info(
        "[holdout] %d -> %d rows (%d dropped, %.1f%%)",
        len(rows),
        len(kept),
        int(drop.sum()),
        100.0 * drop.sum() / max(1, len(rows)),
    )
    if len(kept) == 0:
        raise ValueError("--holdout_datasets removed every row.")
    return kept
