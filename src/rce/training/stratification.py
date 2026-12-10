"""Subject-aware batch sampling, splitting and downsampling.

SubjectIIDBatchSampler draws one segment per subject per batch, stratified
across datasets.

Guarantees
----------
  * No subject appears twice in the same batch (so no near-duplicate templates
    inside a batch — the batch is as close to iid as this data allows).
  * Each appearance of a subject uses a DIFFERENT segment, cycling through that
    subject's shuffled segment list.
  * In "subject_proportional" mode, every subject is drawn exactly once per
    pass over the subject list, so all subjects carry equal weight and dataset
    weight is proportional to SUBJECT count, not segment count.

Only for the train loader. val/test/full must stay shuffle=False.
"""

import logging
from collections import defaultdict
from itertools import product

import numpy as np
from torch.utils.data import Sampler

# Subject_id column in the index array (not in id_maps.joblib, which maps
# only metadata cols). The value already accounts for the +1 _with_id shift.
INDEX_COL_DATASET_ID = 1
INDEX_COL_SUBJECT_ID = 2
INDEX_COL_SETTING_ID = 6  # PulseDB: Vital / MIMIC setting, folded into the subject key
SYNTHETIC_ID_THRESHOLD = 100  # setting_id > this means augmented/synthetic


def subset_group_ids(subset):
    """Returns (dataset_ids, subject_ids) per POSITION in a subset dataset."""
    rows = np.asarray(subset.rows)
    col = getattr(subset, "dataset_id_col", INDEX_COL_DATASET_ID)
    ds = np.asarray(subset.index[rows, col], dtype=np.int64)
    if getattr(subset, "packed_subject_ids", None) is not None:
        subj = np.asarray(subset.packed_subject_ids[rows], dtype=np.int64)
    else:
        logging.warning(
            "No packed_subject_ids — falling back to raw index col 2. On a "
            "MERGED source this fuses same-id subjects from different cohorts "
            "into one, breaking the one-segment-per-subject guarantee."
        )
        subj = np.asarray(subset.index[rows, 2], dtype=np.int64)
    return ds, subj


class SubjectIIDBatchSampler(Sampler):
    """Batch sampler drawing one segment per subject per batch, stratified across datasets.

    Cohorts whose proportional share is below one subject per batch get
    FRACTIONAL quotas, realised by error diffusion: a cohort with a share of
    0.2 subjects/batch contributes one subject every ~5 batches. Nothing is
    ever starved, and dataset weight stays proportional to SUBJECT count.
    (The 'floor' / 'none' policies and max_gap_batches were removed on
    2026-10-21: no run ever passed them.)

    Args:
        dataset: dataset exposing .rows / .index / .dataset_id_col /
            .packed_subject_ids (see subset_group_ids).
        batch_size (int): Number of DISTINCT SUBJECTS per batch (= segments per
            batch, since it's one segment each). Must be <= total number of
            subjects unless clamp_batch_size=True.
        min_per_dataset (int or dict or None): Explicit per-batch floor, applied
            before the proportional remainder. A floor makes that cohort's
            contribution deterministic rather than rotated. One epoch is
            total_segments // batch_size batches, i.e. one pass over all
            segments (= several passes over the subject list).
        seed (int): Base seed of the per-epoch RNG (`seed + epoch`).
        clamp_batch_size (bool, default False): If the split has fewer subjects
            than batch_size, shrink the batch instead of raising. Off by default
            because a silently shrunk batch makes HPO trials incomparable — but
            useful to stop one degenerate split from killing a whole Optuna
            study.
    """

    def __init__(self, dataset, batch_size, min_per_dataset=None, seed=0, clamp_batch_size=False):
        """Initializes the sampler; see the class docstring."""
        super().__init__()
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.policy = "rotate"  # fractional quotas by error diffusion

        ds_ids, subj_ids = subset_group_ids(dataset)
        self.n_segments = len(ds_ids)

        # subject -> positions (ascending) and subject -> dataset, subjects in
        # order of FIRST APPEARANCE. That order is load-bearing: __iter__ draws
        # one permutation per subject in dict order, which fixes the RNG stream
        # (a stable argsort reproduces exactly what the per-row loop built).
        subj_ids = np.asarray(subj_ids, dtype=np.int64)
        order = np.argsort(subj_ids, kind="stable")
        s_sorted = subj_ids[order]
        bounds = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1], True])
        first = sorted(range(len(bounds) - 1), key=lambda i: order[bounds[i]])
        self.pos_by_subj = {
            int(s_sorted[bounds[i]]): order[bounds[i] : bounds[i + 1]] for i in first
        }
        ds_of_subj = {s: int(ds_ids[p[0]]) for s, p in self.pos_by_subj.items()}

        self.subjects_by_ds = defaultdict(list)
        for s, d in ds_of_subj.items():
            self.subjects_by_ds[d].append(s)
        self.datasets = sorted(self.subjects_by_ds)
        self.n_subj = {d: len(self.subjects_by_ds[d]) for d in self.datasets}
        self.total_subj = sum(self.n_subj.values())

        if self.batch_size > self.total_subj:
            msg = (
                f"batch_size={self.batch_size} exceeds the number of "
                f"DISTINCT SUBJECTS in this split ({self.total_subj}); one "
                f"segment per subject makes a batch that large impossible. "
                f"Either lower batch_size, or check why this split has so "
                f"few subjects (a collapsed baseline index is the usual "
                f"cause)."
            )
            if not clamp_batch_size:
                raise ValueError(msg)
            logging.warning("%s Clamping batch_size to %d.", msg, self.total_subj)
            self.batch_size = self.total_subj

        self.rate = self._compute_rates(min_per_dataset)
        self.num_batches = max(1, self.n_segments // self.batch_size)

        self._log_plan(ds_ids, getattr(dataset, "dataset_name_map", None) or {})

    # ------------------------------------------------------------------ #
    def _compute_rates(self, min_per_dataset):
        """Returns the expected subjects-per-batch per dataset (fractional).

        The explicit floors, then the proportional share of the remaining
        slots. Always sums to batch_size.
        """
        batch_size = self.batch_size

        if min_per_dataset is None:
            floors = {d: 0 for d in self.datasets}
        elif isinstance(min_per_dataset, dict):
            floors = {d: int(min_per_dataset.get(d, 0)) for d in self.datasets}
        else:
            floors = {d: int(min_per_dataset) for d in self.datasets}
        for d in self.datasets:  # can't exceed what exists
            floors[d] = min(floors[d], self.n_subj[d])
        if sum(floors.values()) > batch_size:
            raise ValueError(
                f"per-dataset floors sum to {sum(floors.values())} > "
                f"batch_size {batch_size} ({len(self.datasets)} datasets). Raise "
                f"batch_size to at least {sum(floors.values())}."
            )
        self.floors = floors

        # Proportional share of the slots left after the floors.
        free = batch_size - sum(floors.values())
        pool = sum(self.n_subj[d] - floors[d] for d in self.datasets)
        return {
            d: floors[d] + (free * (self.n_subj[d] - floors[d]) / pool if pool else 0.0)
            for d in self.datasets
        }

    # ------------------------------------------------------------------ #
    def _log_plan(self, ds_ids, name_map):
        gap = {
            d: (self.n_subj[d] / self.rate[d]) if self.rate[d] > 0 else float("inf")
            for d in self.datasets
        }
        logging.info(
            "SubjectIIDBatchSampler | batch=%d subjects | %d batches/"
            "epoch | %d segments | %d subjects | policy=%s",
            self.batch_size,
            self.num_batches,
            self.n_segments,
            self.total_subj,
            self.policy,
        )
        for d in self.datasets:
            r = self.rate[d]
            every = (1.0 / r) if 0 < r < 1 else 0.0
            quota_str = f"{r:6.2f}/batch" if r >= 1 else f"1 every {every:5.1f} batches"
            logging.info(
                "  %-22s | %5d subj | %8d segs | %8.1f segs/subj | "
                "%-22s | subject-pass every %7.1f batches",
                name_map.get(d, f"ds{d}"),
                self.n_subj[d],
                int((ds_ids == d).sum()),
                (ds_ids == d).sum() / max(1, self.n_subj[d]),
                quota_str,
                gap[d],
            )

        if any(not np.isfinite(g) for g in gap.values()):
            raise RuntimeError(
                "a dataset ended up with rate 0 — it would "
                "never be sampled. This is a bug in "
                "_compute_rates."
            )
        spread = max(gap.values()) / min(gap.values())
        if spread > 1.5:
            logging.warning(
                "Cohorts complete a subject-pass at rates differing by %.2fx "
                "(per-dataset floors in play), so subjects do not all carry "
                "equal weight.",
                spread,
            )
        worst = max(gap, key=lambda d: gap[d])
        if gap[worst] > self.num_batches:
            logging.warning(
                "Dataset %s needs %.0f batches for one subject-pass but an "
                "epoch is only %d batches — some of its subjects will not be "
                "seen every epoch. Consider a larger batch_size.",
                name_map.get(worst, f"ds{worst}"),
                gap[worst],
                self.num_batches,
            )

    # ------------------------------------------------------------------ #
    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1

        # per-dataset shuffled subject cycle (arrays, not lists: same draws,
        # no per-element Python objects for millions of segments every epoch)
        order = {d: rng.permutation(self.subjects_by_ds[d]) for d in self.datasets}
        ptr = {d: 0 for d in self.datasets}
        # per-subject shuffled segment cycle
        seg_order = {s: rng.permutation(p) for s, p in self.pos_by_subj.items()}
        seg_ptr = defaultdict(int)
        # fractional-quota carry, so a rate of 0.2 fires every ~5 batches
        credit = {d: 0.0 for d in self.datasets}

        def next_subjects(d, n, taken):
            """Returns n distinct subjects from d, skipping any already in this batch."""
            out = []
            guard = 0
            while len(out) < n and guard < 10 * max(1, self.n_subj[d]):
                if ptr[d] >= len(order[d]):  # pass complete
                    order[d] = rng.permutation(self.subjects_by_ds[d])
                    ptr[d] = 0
                s = order[d][ptr[d]]
                ptr[d] += 1
                if s not in taken:
                    out.append(s)
                    taken.add(s)
                guard += 1
            return out

        def next_segment(s):
            if seg_ptr[s] >= len(seg_order[s]):
                seg_order[s] = rng.permutation(self.pos_by_subj[s])
                seg_ptr[s] = 0
            pos = seg_order[s][seg_ptr[s]]
            seg_ptr[s] += 1
            return int(pos)

        for _ in range(self.num_batches):
            # ---- integer allocation for THIS batch from the running credit --
            for d in self.datasets:
                credit[d] += self.rate[d]
            k = {d: min(int(credit[d]), self.n_subj[d]) for d in self.datasets}

            short = self.batch_size - sum(k.values())
            if short > 0:
                # largest-remainder: the cohorts closest to earning a slot
                cand = sorted(self.datasets, key=lambda d, k=k: credit[d] - k[d], reverse=True)
                for d in cand:
                    if short == 0:
                        break
                    if k[d] < self.n_subj[d]:
                        k[d] += 1
                        short -= 1
            elif short < 0:
                cand = sorted(self.datasets, key=lambda d, k=k: k[d], reverse=True)
                for d in cand:
                    if short == 0:
                        break
                    if k[d] > self.floors[d]:
                        k[d] -= 1
                        short += 1
            for d in self.datasets:
                credit[d] -= k[d]

            taken, batch = set(), []
            for d in self.datasets:
                for s in next_subjects(d, k[d], taken):
                    batch.append(next_segment(s))

            if len(batch) < self.batch_size:
                logging.warning(
                    "batch short by %d subjects (wanted %d, got %d) — "
                    "quota exceeded available distinct subjects. Yielding the "
                    "short batch rather than silently shortening the epoch.",
                    self.batch_size - len(batch),
                    self.batch_size,
                    len(batch),
                )
            rng.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches

    def set_epoch(self, epoch):
        """Select the epoch whose (seeded) permutation the next iteration draws."""
        self.epoch = int(epoch)


def _quantile_bins(vals, n_bins, what="SBP"):
    """Returns (bin index per value, number of bins incl. the NaN sentinel).

    Quantile bins over the finite values; NaNs go to the last bin.

    Tied values (delta_sbp has a large point mass at exactly 0, and after the
    Δ rewrite every baseline row is exactly 0) produce duplicate quantile
    edges, which would silently create permanently-empty bins and drop the
    effective resolution well below n_bins: dedupe and say so.
    """
    vals = np.asarray(vals, dtype=float)
    valid = np.isfinite(vals)
    edges = np.quantile(vals[valid], np.linspace(0, 1, n_bins + 1))
    uniq = np.unique(edges)
    if len(uniq) < len(edges):
        logging.warning(
            "%s quantile edges collapsed: %d requested bins -> %d distinct "
            "edges (tied values). The stratifier cannot resolve inside the tied "
            "mass, so the reported L1 will look better than the split really is.",
            what,
            n_bins,
            len(uniq) - 1,
        )
        edges = uniq
    n_bins = len(edges) - 1
    edges[-1] += 1e-9
    bin_idx = np.digitize(vals, edges[1:-1])  # 0..n_bins-1
    bin_idx[~valid] = n_bins  # sentinel bin for NaNs
    return bin_idx, n_bins + 1


def stratify_by_subjects(
    index,
    rows,
    sbp_vals,
    ratios=(0.7, 0.15, 0.15),
    seed=42,
    n_bins=10,
    size_tolerance=0.05,
    subject_ids=None,
    dataset_ids=None,
    progress_weight=2.0,
    imbalance_warn=3.0,
):
    """Subject-disjoint splitting that matches the row-level SBP distribution across splits.

    Split sizes are quotas on ROWS, not on subjects.

    Bin all rows by SBP. For each subject, compute their per-bin row counts
    (a histogram-shaped fingerprint). Assign subjects greedily, largest first,
    to the split that best serves two goals: matching the global SBP histogram
    in SHAPE, and filling all three row quotas at the same rate.

    ASSIGNMENT COST
    ---------------
    The cost has two terms, and the split with the lowest total wins:

      shape     L1 between the split's per-bin row FRACTIONS (after adding the
                subject) and the global per-bin fractions. Scale-free, so a
                split at 5% of quota and one at 50% are judged on the same
                footing.

      progress  current_rows[k] / target_rows[k], i.e. the fraction of that
                split's ROW quota already used. Penalising it makes the three
                splits fill at the same rate rather than in whatever order the
                shape term happens to prefer.

    The previous version used the L1 distance to each split's ABSOLUTE target
    histogram, `|current_hist[k] + h - target_hist[k]|`. Because `target_hist`
    scales with `ratios`, an empty small split is always closest: with all
    splits empty, adding a subject leaves you ~4.2M rows short of train's
    target but only ~0.9M short of val's, so `argmin` picked val every time
    until its size cap bound. Combined with largest-first ordering, that poured
    the biggest records into val and test and left train with the remainder —
    on PulseDB it produced 4464/43/86 subjects for 68.5/15.7/15.7% of rows,
    i.e. ~907 segments per training subject against ~21,600 in validation.
    Row quotas were met; the held-out sets rested on a few dozen individuals
    selected for having the longest recordings.

    Args:
        index:          canonical index array; col 2 is subject_id (read only
                        when `subject_ids` is not given).
        rows:           row indices into `index` to split.
        sbp_vals:       per-row SBP values, aligned with `rows`.
        ratios:         (train, val, test) row fractions, summing to 1.
        seed:           RNG seed for the random tie-break of the subject order.
        n_bins:         resolution of the SBP histogram.
        size_tolerance: how far each split's ROW count may drift from target.
                        E.g. 0.05 -> train can be 65-75% if target is 70%.
        subject_ids:    per-row subject key, aligned with `rows`. Pass
                        `base.packed_subject_ids[rows]` on a MERGED source —
                        the default (raw index col 2) fuses same-id subjects
                        from different cohorts into one indivisible split unit
                        AND makes the leakage assertion below unable to see it.
        dataset_ids:    per-row dataset id, aligned with `rows`. When given, the
                        greedy runs INDEPENDENTLY WITHIN each cohort, so every
                        cohort lands in all three splits at roughly `ratios`.
                        Without it the greedy optimises only the global SBP
                        histogram and split sizes, and is free to place a whole
                        small cohort in val/test — leaving train with no
                        examples of it at all.
        progress_weight: weight on the fill-progress term. `shape` is an L1
                        distance between probability vectors so it lies in
                        [0, 2]; `progress` lies in [0, 1]. At 2.0 the two are
                        comparable with progress slightly dominant, which is
                        usually right: a badly sized split is worse than a
                        slightly mismatched histogram. Lower (~0.5) to favour
                        distributional match, raise (~5) for tighter sizes.
        imbalance_warn: warn when rows-per-subject differs by more than this
                        factor across splits. It is the signal that a few large
                        subjects dominate a split even when row quotas are met.

    Note: this balances row counts, and cannot also balance subject counts when
    per-subject row counts span orders of magnitude (PulseDB: ~50 to ~1.2e5
    segments per subject). To make per-row metrics behave like per-subject
    metrics, cap segments per subject BEFORE splitting.
    """
    index = np.asarray(index)
    rows = np.asarray(rows)
    sbp_vals = np.asarray(sbp_vals, dtype=float)
    assert np.isclose(sum(ratios), 1.0)
    assert len(sbp_vals) == len(rows), "sbp_vals must be aligned with rows"

    # ---- per-cohort recursion --------------------------------------------- #
    if dataset_ids is not None:
        dataset_ids = np.asarray(dataset_ids)
        assert len(dataset_ids) == len(rows), "dataset_ids must be aligned with rows"
        if subject_ids is None:
            subject_ids = np.asarray(index[rows, 2], dtype=np.int64)
        subject_ids = np.asarray(subject_ids, dtype=np.int64)
        parts = [[], [], []]
        for d in np.unique(dataset_ids):
            m = dataset_ids == d
            logging.info(
                "--- stratify_by_subjects within dataset %d " "(%d rows, %d subjects) ---",
                int(d),
                int(m.sum()),
                np.unique(subject_ids[m]).size,
            )
            got = stratify_by_subjects(
                index,
                rows[m],
                sbp_vals[m],
                ratios=ratios,
                seed=seed,
                n_bins=n_bins,
                size_tolerance=size_tolerance,
                subject_ids=subject_ids[m],
                dataset_ids=None,
                progress_weight=progress_weight,
                imbalance_warn=imbalance_warn,
            )
            for k in range(3):
                parts[k].append(got[k])
        out = tuple(
            np.concatenate(p) if any(len(x) for x in p) else np.empty(0, dtype=int) for p in parts
        )
        logging.info("Total (per-dataset): train=%d, val=%d, test=%d", *[len(o) for o in out])
        for k, nm in enumerate(("train", "val", "test")):
            present = np.unique(dataset_ids[np.isin(rows, out[k])]).size
            if present < np.unique(dataset_ids).size:
                logging.warning(
                    "%s is missing %d cohort(s) — some cohort had "
                    "too few subjects to fill all three splits.",
                    nm,
                    np.unique(dataset_ids).size - present,
                )
        return out

    if subject_ids is None:
        logging.warning(
            "stratify_by_subjects: no subject_ids given, using raw index col 2. "
            "Pass packed_subject_ids on merged data."
        )
        subject_ids = np.asarray(index[rows, 2], dtype=np.int64)
    else:
        subject_ids = np.asarray(subject_ids, dtype=np.int64)
        assert len(subject_ids) == len(rows), "subject_ids must be aligned with rows"

    # ---- 1. Bin all rows by SBP (quantile bins, robust to skew) ----------- #
    bin_idx, n_total_bins = _quantile_bins(sbp_vals, n_bins)

    # ---- 2. Per-subject local positions + SBP-bin histogram --------------- #
    # Local positions (into `rows`), not row values: converting once at the end
    # avoids building a 6M-entry row->local dict for the diagnostics.
    order_by_subj = np.argsort(subject_ids, kind="stable")
    sorted_sids = subject_ids[order_by_subj]
    bounds = np.flatnonzero(np.r_[True, sorted_sids[1:] != sorted_sids[:-1], True])
    subjects = sorted_sids[bounds[:-1]]
    subject_pos = {int(s): order_by_subj[bounds[i] : bounds[i + 1]] for i, s in enumerate(subjects)}

    subj_hist = {
        sid: np.bincount(bin_idx[lps], minlength=n_total_bins).astype(float)
        for sid, lps in subject_pos.items()
    }
    subj_size = {sid: len(lps) for sid, lps in subject_pos.items()}

    # ---- 3. Target ROW counts and per-bin fractions ----------------------- #
    total_rows = len(rows)
    target_sizes = np.asarray(ratios, dtype=float) * total_rows
    max_sizes = target_sizes * (1 + size_tolerance)
    global_hist = np.bincount(bin_idx, minlength=n_total_bins).astype(float)
    global_frac = global_hist / max(total_rows, 1)

    # ---- 4. Greedy assignment, largest subject first ---------------------- #
    rng = np.random.default_rng(seed)
    order = list(subject_pos.keys())
    rng.shuffle(order)  # tie-break randomly...
    order.sort(key=lambda s: -subj_size[s])  # ...then stable-sort largest-first

    current_hist = np.zeros((3, n_total_bins), dtype=float)
    current_sizes = np.zeros(3)
    n_relaxed = 0

    def _cost(k, h, sz):
        tot = current_sizes[k] + sz
        # SHAPE: fractions vs global fractions — scale-free, so an empty split
        # is not automatically the cheapest.
        shape = np.abs((current_hist[k] + h) / tot - global_frac).sum()
        # PROGRESS: fraction of this split's ROW quota already used, so all
        # three fill at the same rate. A ratio, so train's 4.2M quota and val's
        # 0.9M quota are compared fairly.
        return shape + progress_weight * (current_sizes[k] / target_sizes[k])

    assignment = {}
    for sid in order:
        h, sz = subj_hist[sid], subj_size[sid]

        costs = np.full(3, np.inf)
        for k in range(3):
            if current_sizes[k] + sz > max_sizes[k]:
                continue
            costs[k] = _cost(k, h, sz)

        if np.all(np.isinf(costs)):
            # Every split would overflow: a single subject larger than the
            # remaining headroom. Relax the cap rather than drop the subject.
            n_relaxed += 1
            for k in range(3):
                costs[k] = _cost(k, h, sz)

        k = int(np.argmin(costs))
        assignment[sid] = k
        current_hist[k] += h
        current_sizes[k] += sz

    if n_relaxed:
        logging.info(
            "size tolerance relaxed for %d subject(s) larger than the " "remaining headroom",
            n_relaxed,
        )

    split_pos = [[], [], []]
    for sid, k in assignment.items():
        split_pos[k].append(subject_pos[sid])
    split_pos = [np.concatenate(p) if p else np.empty(0, dtype=np.int64) for p in split_pos]

    train_rows, val_rows, test_rows = (rows[p] for p in split_pos)

    # ---- 5. Diagnostics --------------------------------------------------- #
    n_subj = []
    for name, lp in zip(("train", "val", "test"), split_pos):
        actual = len(lp)
        hist = np.bincount(bin_idx[lp], minlength=n_total_bins).astype(float)
        l1 = np.abs(hist / max(actual, 1) - global_frac).sum()
        ns = np.unique(subject_ids[lp]).size
        n_subj.append(ns)
        logging.info(
            "%s: n=%d (%.1f%%) | %d subjects | %.0f rows/subject | "
            "L1(hist_frac, global_frac)=%.3f",
            name,
            actual,
            100.0 * actual / max(total_rows, 1),
            ns,
            actual / max(ns, 1),
            l1,
        )

    # Row quotas can be met while a handful of large subjects dominate a split.
    # That is invisible in the row percentages and is exactly what the old cost
    # function produced, so check it explicitly.
    rps = np.array([len(lp) / max(ns, 1) for lp, ns in zip(split_pos, n_subj)])
    if rps.min() > 0 and rps.max() / rps.min() > imbalance_warn:
        logging.warning(
            "rows/subject differs %.1fx across splits (%s). Held-out metrics "
            "then rest on very few individuals, and a row-level bootstrap will "
            "badly understate their uncertainty. Consider capping segments per "
            "subject before splitting.",
            rps.max() / rps.min(),
            np.round(rps).astype(int).tolist(),
        )

    # Splits are unions of disjoint subject groups, so row-disjointness follows;
    # assert it on counts rather than building 4M-element Python sets.
    all_pos = np.concatenate(split_pos)
    assert len(all_pos) == total_rows, "Missing or duplicated rows detected!"
    assert np.unique(all_pos).size == total_rows, "Duplicate rows detected!"

    s_tr, s_va, s_te = (set(np.unique(subject_ids[p]).tolist()) for p in split_pos)
    inter = (s_tr & s_va, s_tr & s_te, s_va & s_te)
    logging.info(
        "rows   : train=%d, val=%d, test=%d", len(train_rows), len(val_rows), len(test_rows)
    )
    logging.info(
        "subjects: train=%d, val=%d, test=%d  (total unique: %d)",
        len(s_tr),
        len(s_va),
        len(s_te),
        len(s_tr | s_va | s_te),
    )
    logging.info("overlap: train∩val=%d, train∩test=%d, val∩test=%d", *[len(x) for x in inter])
    if any(inter):
        logging.error("leaking subject_ids: %s", list(inter[0] | inter[1] | inter[2])[:10])
    assert not any(inter), "Subject leakage detected!"

    for name, lp, target in zip(("train", "val", "test"), split_pos, target_sizes):
        deviation = abs(len(lp) - target) / max(total_rows, 1)
        if deviation > size_tolerance * 1.5:  # allow 50% slack
            logging.warning(
                "%s size deviates by %.1f%% from target (limit was %.1f%%)",
                name,
                100 * deviation,
                100 * size_tolerance,
            )

    return train_rows, val_rows, test_rows


def stratify_by_datasets(
    index,
    rows,
    dataset_ids,
    sbp_vals=None,
    s_labels=None,
    ratios=(0.7, 0.15, 0.15),
    stratify_by="sbp",  # "s_label" | "sbp" | "none"
    n_bins=10,
    forced=None,
    y_weight=2.0,
    seed=42,
):
    """Dataset-disjoint splitting, optionally stratified on a row-level target variable.

    The target variable (SBP or canonical S-label) is what the row-level
    distribution is matched on across splits.

    Each *dataset* is assigned to exactly one split. Rows inherit their
    dataset's split. Among all feasible dataset → split assignments, pick the
    one that minimizes a weighted combination of:
      (a) deviation from target split sizes,
      (b) L1 divergence between per-split Y distribution and the global Y
          distribution.

    Args:
        index:       canonical (M, ≥3) index array; col 2 is subject_id, col 6 is uid (unused here).
        rows:        row indices into `index` to consider (same convention as
                     stratify_by_subjects).
        dataset_ids: per-template dataset_id, aligned with `rows`.
        sbp_vals:    per-row SBP values, aligned with `rows` (required if
                     stratify_by="sbp").
        s_labels:    per-row canonical S-labels, aligned with `rows` (required
                     if stratify_by="s_label").
        ratios:      (train, val, test).
        stratify_by: which variable to balance across splits.
        n_bins:      bin count for SBP histogram (ignored for s_label).
        forced:      dict {dataset_id: "train"|"val"|"test"} to pin specific
                     datasets (e.g., {dataset_id: "test"}).
        y_weight:    relative importance of Y-balance vs size-balance in the
                     scoring (higher = more Y-balanced).
        seed:        RNG for tie-breaking.

    Returns:
        train_rows, val_rows, test_rows : canonical row indices (same
                                          convention as stratify_by_subjects).
    """
    del s_labels, seed  # kept so the signature mirrors stratify_by_subjects
    index = np.asarray(index)
    rows = np.asarray(rows)
    dataset_ids = np.asarray(dataset_ids)
    assert np.isclose(sum(ratios), 1.0)
    assert len(dataset_ids) == len(rows), "dataset_ids must be aligned with rows"

    splits = ["train", "val", "test"]

    # ─── 1. Per-dataset row groups + Y-distribution fingerprints ──────────
    ds_local_positions = defaultdict(list)
    for lp, d in enumerate(dataset_ids):
        ds_local_positions[int(d)].append(lp)

    ds_unique = sorted(ds_local_positions.keys())
    ds_sizes = {d: len(ds_local_positions[d]) for d in ds_unique}

    # Y universe / bin edges over all rows (stratify_by="sbp" is the only
    # mode a run ever used; 's_label' and 'none' were removed on 2026-10-21)
    if stratify_by != "sbp":
        raise ValueError(f"stratify_by={stratify_by!r}; only 'sbp' is supported")
    assert sbp_vals is not None, "sbp_vals required for stratify_by='sbp'"
    sbp_vals = np.asarray(sbp_vals, dtype=float)
    assert len(sbp_vals) == len(rows), "sbp_vals must be aligned with rows"
    bin_idx, n_y_bins = _quantile_bins(sbp_vals, n_bins)

    def _y_hist(local_positions):
        if len(local_positions) == 0:
            return np.zeros(n_y_bins)
        return np.bincount(bin_idx[local_positions], minlength=n_y_bins).astype(float)

    ds_hist = {d: _y_hist(ds_local_positions[d]) for d in ds_unique}
    global_hist = sum(ds_hist.values())
    global_frac = global_hist / max(global_hist.sum(), 1)

    # ─── 2. Search over dataset → split assignments ───────────────────────
    forced = forced or {}
    forced = {int(k): v for k, v in forced.items()}
    free_ds = [d for d in ds_unique if d not in forced]

    total_rows = len(rows)
    target_sizes = {s: r * total_rows for s, r in zip(splits, ratios)}

    n_combos = 3 ** len(free_ds)
    if n_combos > 2_000_000:
        raise ValueError(
            f"stratify_by_datasets brute-forces 3^{len(free_ds)} = {n_combos} "
            f"assignments, which will not finish. Pin some cohorts with "
            f"`forced=` to shrink the free set, or use --split_mode subject."
        )
    logging.info(
        "Searching %d dataset assignments (stratify=%s, %d free datasets)",
        n_combos,
        stratify_by,
        len(free_ds),
    )

    best = None
    for combo in product(splits, repeat=len(free_ds)):
        assignment = dict(forced)
        for d, s in zip(free_ds, combo):
            assignment[d] = s

        # Per-split size + Y-hist
        split_size = {s: 0 for s in splits}
        split_hist = {s: np.zeros(n_y_bins) for s in splits}
        for d, s in assignment.items():
            split_size[s] += ds_sizes[d]
            split_hist[s] += ds_hist[d]

        # Skip degenerate (empty split)
        if any(split_size[s] == 0 for s in splits):
            continue

        # Size component: squared relative deviation from target
        size_score = sum(
            (split_size[s] - target_sizes[s]) ** 2 / (target_sizes[s] ** 2 + 1) for s in splits
        )

        # Y component: L1 distance between per-split fractional hist and global
        y_score = 0.0
        if stratify_by != "none":
            for s in splits:
                split_frac = split_hist[s] / max(split_size[s], 1)
                y_score += np.abs(split_frac - global_frac).sum()

        score = y_weight * y_score + size_score
        if best is None or score < best[0]:  # pylint: disable=unsubscriptable-object
            best = (score, assignment, split_size, split_hist)

    if best is None:
        raise RuntimeError("No feasible dataset → split assignment found")

    _, ds_assignment, final_sizes, final_hists = best

    # ─── 3. Materialize row indices ──────────────────────────────────────
    splits_lp = {s: [] for s in splits}
    for d, s in ds_assignment.items():
        splits_lp[s].extend(ds_local_positions[d])

    train_rows = np.array([rows[lp] for lp in splits_lp["train"]], dtype=int)
    val_rows = np.array([rows[lp] for lp in splits_lp["val"]], dtype=int)
    test_rows = np.array([rows[lp] for lp in splits_lp["test"]], dtype=int)

    # ─── 4. Diagnostics + safety assertions ──────────────────────────────
    logging.info("Dataset → split assignment (stratify=%s):", stratify_by)
    for d in ds_unique:
        logging.info("  dataset_id=%2d -> %5s  (n=%d)", d, ds_assignment[d], ds_sizes[d])

    for name, srows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        actual = len(srows)
        frac = actual / total_rows if total_rows else 0.0
        if stratify_by != "none":
            split_frac = final_hists[name] / max(final_sizes[name], 1)
            l1 = float(np.abs(split_frac - global_frac).sum())
        else:
            l1 = 0.0
        logging.info(
            "%s: n=%d (%.1f%%)  L1(hist_frac, global_frac)=%.3f", name, actual, 100 * frac, l1
        )

    # Row overlap / completeness checks (same pattern as stratify_by_subjects)
    def check_row_overlap(tr, va, te):
        tr, va, te = map(set, (tr, va, te))
        return (len(tr & va) == 0) and (len(tr & te) == 0) and (len(va & te) == 0)

    assert check_row_overlap(train_rows, val_rows, test_rows), "Row overlap detected!"

    all_split = np.concatenate([train_rows, val_rows, test_rows])
    assert len(np.unique(all_split)) == len(all_split), "Duplicate rows detected!"
    assert set(all_split) == set(rows), "Missing rows detected!"

    # Subject-disjointness is FREE here because datasets are disjoint, but
    # only if subject IDs are globally unique across datasets. Verify.
    def subject_keys(r):
        return set(zip(index[r, 1].tolist(), index[r, 2].tolist()))

    s_tr, s_va, s_te = subject_keys(train_rows), subject_keys(val_rows), subject_keys(test_rows)
    inter_tr_va = s_tr & s_va
    inter_tr_te = s_tr & s_te
    inter_va_te = s_va & s_te
    ok = (len(inter_tr_va) == 0) and (len(inter_tr_te) == 0) and (len(inter_va_te) == 0)

    logging.info(
        "rows    : train=%d, val=%d, test=%d", len(train_rows), len(val_rows), len(test_rows)
    )
    logging.info(
        "subjects: train=%d, val=%d, test=%d  (total unique: %d)",
        len(s_tr),
        len(s_va),
        len(s_te),
        len(s_tr | s_va | s_te),
    )
    logging.info(
        "overlap : train∩val=%d, train∩test=%d, val∩test=%d",
        len(inter_tr_va),
        len(inter_tr_te),
        len(inter_va_te),
    )

    if not ok:
        leaks = list(inter_tr_va | inter_tr_te | inter_va_te)
        logging.error("(dataset_id, subject_id) collisions across splits: %s", leaks[:10])
        logging.error("This shouldn't happen — datasets are atomic units. Bug in assignment logic?")
    assert ok, "Subject leakage across splits (by (dataset_id, subject_id))!"

    return train_rows, val_rows, test_rows


def kfold_subject_folds(subjects: np.ndarray, k: int, seed: int) -> list:
    """Returns the subject-disjoint k-fold assignment used by train.fit_kfold.

    The unique subjects are shuffled once with `seed` and split into k nearly
    equal folds.
    """
    uniq = np.unique(np.asarray(subjects))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return np.array_split(uniq, k)


def downsample_per_subject_stratified(
    rows,
    index,
    target_n=500_000,
    sbp_vals=None,
    stratify_by="sbp",
    bin_width_mmhg=5,
    bin_range=None,
    strategy="proportional_subject",
    bin_allocation="waterfill",
    seed=42,
    subject_ids=None,
):
    """Downsamples rows to ~target_n while preserving subject coverage and the ΔSBP distribution.

    The ΔSBP distribution is preserved within each subject: every subject keeps
    a quota proportional to its row count (strategy "proportional_subject"),
    spread over its fixed-width mmHg bins by water-filling (bin_allocation
    "waterfill"). The other strategies and the s_label stratifier were removed
    on 2026-10-21: no run ever used them. stratify_by="delta_sbp" is an alias
    of "sbp".

    Args:
        rows: row indices to downsample; a copy is returned unchanged when
            target_n >= len(rows).
        index: canonical index array; col 2 is subject_id (read only when
            `subject_ids` is not given).
        target_n: approximate number of rows to keep.
        sbp_vals: per-row values the bins are built on, aligned with `rows`
            (required).
        stratify_by: "sbp" or its alias "delta_sbp".
        bin_width_mmhg: width of the fixed mmHg bins.
        bin_range: (lo, hi) of the bins; defaults to the finite min/max of
            `sbp_vals` snapped to multiples of bin_width_mmhg.
        strategy: only "proportional_subject" is supported.
        bin_allocation: only "waterfill" is supported.
        seed: seed of the RNG that draws the kept rows within each bin and
            picks the bins that get the last scattered slots.
        subject_ids: per-row subject key aligned with `rows`. Defaults to raw
            index col 2, which is NOT sufficient even for a single-cohort call:
            PulseDB numbers Vital and MIMIC subjects independently, so 24 raw ids
            name two different people who would share one quota. Always pass
            packed_subject_ids (both callers do) — that also keeps same-id
            subjects from different datasets apart on a merged source.

    Returns:
        np.ndarray: the kept entries of `rows`, in ascending position order.
    """
    rng = np.random.default_rng(seed)
    rows = np.asarray(rows)
    n_rows = len(rows)
    if target_n >= n_rows:
        return rows.copy()

    if strategy != "proportional_subject" or bin_allocation != "waterfill":
        raise ValueError(
            f"strategy={strategy!r} / bin_allocation={bin_allocation!r}: "
            "only proportional_subject / waterfill are supported"
        )
    if stratify_by not in ("sbp", "delta_sbp"):
        raise ValueError(f"Unknown stratify_by: {stratify_by}")
    assert sbp_vals is not None, f"sbp_vals required for stratify_by='{stratify_by}'"
    sbp_vals = np.asarray(sbp_vals, dtype=float)
    assert len(sbp_vals) == n_rows, "sbp_vals must align with rows"
    finite = np.isfinite(sbp_vals)
    # Fixed-width bins in mmHg, snapped to multiples of bin_width_mmhg
    if bin_range is None:
        bin_lo = float(np.floor(sbp_vals[finite].min() / bin_width_mmhg) * bin_width_mmhg)
        bin_hi = float(np.ceil(sbp_vals[finite].max() / bin_width_mmhg) * bin_width_mmhg)
    else:
        bin_lo, bin_hi = bin_range

    bin_edges = np.arange(bin_lo, bin_hi + bin_width_mmhg, bin_width_mmhg, dtype=np.float64)
    n_bins = len(bin_edges) - 1

    bin_idx = np.full(n_rows, -1, dtype=np.int64)
    bin_idx[finite] = np.clip(
        np.digitize(sbp_vals[finite], bin_edges) - 1,
        0,
        n_bins - 1,
    )
    valid = finite

    logging.info(
        "Stratifier bins: %d bins of %d mmHg over [%+.0f, %+.0f]",
        n_bins,
        bin_width_mmhg,
        bin_lo,
        bin_hi,
    )

    # ─── (subject, bin) → local positions, grouped per subject in ONE pass.
    #     Within a subject the bins keep their order of first appearance and
    #     each bin its row order: the water-fill below iterates them in that
    #     order and draws from the RNG as it goes, so the order fixes the draws.
    if subject_ids is None:
        subj_arr = np.asarray(index[rows, 2], dtype=np.int64)
    else:
        subj_arr = np.asarray(subject_ids, dtype=np.int64)
        assert len(subj_arr) == n_rows, "subject_ids must align with rows"
    cells_by_subj = defaultdict(dict)
    for lp in range(n_rows):
        if valid[lp]:
            cells_by_subj[int(subj_arr[lp])].setdefault(int(bin_idx[lp]), []).append(lp)

    subjects = sorted(cells_by_subj)
    subj_sizes = {sid: sum(len(lps) for lps in cells_by_subj[sid].values()) for sid in subjects}

    # ─── Per-subject quotas, proportional to row count ────────────────
    total = sum(subj_sizes.values())
    subj_quota = {sid: int(round(target_n * subj_sizes[sid] / total)) for sid in subjects}

    # ─── Water-fill each subject's quota across its bins ──────────────
    kept = []
    for sid in subjects:
        subj_cells = cells_by_subj[sid]
        subj_total = subj_sizes[sid]
        quota = min(subj_quota[sid], subj_total)
        if quota <= 0:
            continue

        remaining = {b: list(lps) for b, lps in subj_cells.items()}
        allocation = defaultdict(int)
        remaining_quota = quota

        while remaining and remaining_quota > 0:
            share = remaining_quota // len(remaining)
            if share == 0:
                # fewer slots left than bins — scatter 1 each to a random subset
                picks = rng.choice(list(remaining), size=remaining_quota, replace=False)
                for b in picks:
                    allocation[b] += 1
                break
            small = [b for b, lps in remaining.items() if len(lps) <= share]
            if not small:
                for b in remaining:
                    allocation[b] += share
                remaining_quota -= share * len(remaining)
                break
            for b in small:
                allocation[b] += len(remaining[b])
                remaining_quota -= len(remaining[b])
                del remaining[b]

        for b, k in allocation.items():
            lps = subj_cells[b]
            k = min(k, len(lps))
            if k > 0:
                kept.extend(rng.choice(lps, size=k, replace=False).tolist())

    kept = np.array(sorted(set(kept)))
    kept_rows = rows[kept]
    logging.info(
        "Downsample: %d → %d (target %d) | strategy=%s | alloc=%s | stratify=%s",
        n_rows,
        len(kept_rows),
        target_n,
        strategy,
        bin_allocation,
        stratify_by,
    )
    return kept_rows
