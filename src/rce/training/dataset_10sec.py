"""RCE on PaPaGei's 10 s windows, aligned to the 3-peak templates.

The alignment follows PaPaGei's finetuning/data_new.py.

The 10 s stores carry no template_ids and use a different index/metadata
layout, so dataset_new cannot read them (and it is not modified). Instead the
TEMPLATE dataset is built first, with the same prepr_mode and settings a
template run uses, and it decides everything per subject:

    split      which subjects are train / val / test (dataset_new.make_split_fn)
    baseline   the selected baseline template
    subject    the packed (dataset, subject) id

Each template is then linked to the 10 s window that holds it, and the model
sees

    x           the 10 s window, (1, 1250)
    x_baseline  the window holding the subject's baseline template
    target      window BP - baseline window BP. A window's sbp/dbp equal those
                of every template it holds (asserted on load), so this is the
                template run's Δ for the same measurement.
    uid         the window's row in the 10 s store

A window is used when it holds at least one template the template dataset
kept, so the template run's row filters (NaN labels, baseline availability,
holdout) carry over.

Template -> window link, checked exact on every row on 2026-09-11:
    aurora_lab, aurora_amb  <cohort>/segments_3peak_matched/alignment.npy:
                            col 0 template row, col 1 uid, col 3 row in
                            <cohort>/segments (-1: the template lies in the
                            dropped last chunk and has no window)
    pulseDB                 (setting, subject, case, segment, sbp, dbp). A
                            window's metadata is its first template's row
                            (preprocess_pulseDB.emit_10sec_from_tpl) and this
                            key is unique per window. (setting, subject, case,
                            segment) alone is NOT: the window number was never
                            written to the 10 s index.
    vitalDB                 the same key. (subject, case, segment) is already
                            unique here; ~10% of windows hold no template of
                            vitaldb_*_aligned and are not used.

Only recompute_delta=True, anchor_mode='reference' and the delta_sbp/delta_dbp
targets are supported.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import Dataset

from rce.training.dataset_new import (
    INDEX_COL_DATASET_ID,
    INDEX_COL_SETTING_ID,
    INDEX_COL_SUBJECT_ID,
    RCEDataset,
)
from rce.training.dataset_new import make_split_fn as template_split_fn

# template index_with_id: [uid, dataset, subject, case, segment, tidx, setting]
TPL_COL_CASE, TPL_COL_SEGMENT = 3, 4
# 10 s index.npy: [dataset, subject, case, segment, window_idx, setting(, 0)]
WIN_COL_DATASET, WIN_COL_SUBJECT, WIN_COL_CASE, WIN_COL_SEGMENT = 0, 1, 2, 3
WIN_COL_WINDOW, WIN_COL_SETTING = 4, 5

TARGET_COLS = ("delta_sbp", "delta_dbp")
LINK = {
    "aurora_lab": "alignment",
    "aurora_amb": "alignment",
    "pulseDB": "labels",
    "vitalDB": "labels",
}
# main.py flag naming each cohort's 10 s store under <window_root>/<cohort>/
SEGMENTS_ARG = {
    "aurora_lab": "aurora_window_segments",
    "aurora_amb": "aurora_window_segments",
    "pulseDB": "pulse_window_segments",
    "vitalDB": "vital_window_segments",
}


def _row_keys(a):
    """One comparable scalar per row of a 2-D integer array."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.int64))
    return a.view([("", np.int64)] * a.shape[1]).ravel()


def _float_bits(x):
    """Exact-equality integer key for a float32 column."""
    return np.asarray(x, dtype=np.float32).view(np.int32).astype(np.int64)


def _lookup(keys, table):
    """Position of each key in `table` (which must be unique), -1 if absent."""
    order = np.argsort(table, kind="stable")
    st = table[order]
    if len(st) > 1 and (st[1:] == st[:-1]).any():
        raise RuntimeError(
            "10 s window key is not unique; the template -> " "window link would be ambiguous"
        )
    pos = np.clip(np.searchsorted(st, keys), 0, len(st) - 1)
    return np.where(st[pos] == keys, order[pos], -1)


def _link_alignment(tpl, cohort_dir, win_index, segments="segments_3peak_matched"):
    # The alignment belongs to the window store being read: the excl15th stores
    # carry their own, built from the total_clean_kn* templates. A znorm store
    # holds no alignment, so follow its summary.json "src" back to the unnorm
    # store it was made from (segments_znorm_subj_3peak_matched -> …_matched,
    # which is the alignment every run before this used).
    # Followed as a CHAIN (9 Oct 2026): the multimodal stores point at the znorm
    # store, which points at the unnorm one that holds the alignment.
    al_dir = cohort_dir / segments
    for _ in range(4):
        if (al_dir / "alignment.npy").exists():
            break
        summary = al_dir / "summary.json"
        src = json.load(open(summary, encoding="utf-8")).get("src") if summary.exists() else None
        al_dir = Path(src) if src else cohort_dir / "segments_3peak_matched"
    al = np.load(al_dir / "alignment.npy")
    t_row = al[:, 0].astype(np.int64)
    uids = np.asarray(tpl.template_ids)
    if len(al) != len(uids) or not np.array_equal(al[:, 1].astype(np.int64), uids[t_row]):
        raise RuntimeError(
            f"{al_dir}/alignment.npy was not built "
            f"from this template store (row count or uids differ)"
        )
    full = np.load(cohort_dir / "segments" / "index.npy")
    full_row = al[:, 3].astype(np.int64)
    has = full_row >= 0
    t2w = np.full(len(uids), -1, dtype=np.int64)
    t2w[t_row[has]] = _lookup(_row_keys(full)[full_row[has]], _row_keys(win_index))
    return t2w


def _link_labels(tpl, win_index, win_bp):
    ti, tm = tpl.index, tpl.metadata
    tkey = _row_keys(
        np.stack(
            [
                ti[:, INDEX_COL_SETTING_ID],
                ti[:, INDEX_COL_SUBJECT_ID],
                ti[:, TPL_COL_CASE],
                ti[:, TPL_COL_SEGMENT],
                _float_bits(tm[:, tpl.col_sbp]),
                _float_bits(tm[:, tpl.col_dbp]),
            ],
            axis=1,
        )
    )
    wkey = _row_keys(
        np.stack(
            [
                win_index[:, WIN_COL_SETTING],
                win_index[:, WIN_COL_SUBJECT],
                win_index[:, WIN_COL_CASE],
                win_index[:, WIN_COL_SEGMENT],
                _float_bits(win_bp[:, 0]),
                _float_bits(win_bp[:, 1]),
            ],
            axis=1,
        )
    )
    return _lookup(tkey, wkey)


# =========================================================================== #
class RCE10sDataset(Dataset):
    """10 s windows carrying the template dataset's split, baselines and subject ids.

    Exposes what train.py and SubjectIIDBatchSampler read from a RCEDataset, and returns the
    same sample tuple.
    """

    def __init__(
        self,
        args,
        root_dir,
        *,
        label_filter="labeled",
        target_cols=TARGET_COLS,
        holdout_datasets=None,
    ):
        """Initializes the dataset; see the class docstring.

        Args:
            args: run arguments; args.dataset picks the cohort and the window store
                (args.window_root / <cohort> / the *_window_segments flag), args.modalities
                the channels.
            root_dir: root of the 3-peak template stores, passed to RCEDataset.
            label_filter: forwarded to the template RCEDataset.
            target_cols: must equal TARGET_COLS.
            holdout_datasets: forwarded to the template RCEDataset.

        Raises:
            ValueError: on other target_cols, on anchor_mode / baseline_select other
                than "reference" or recompute_delta off, or on a cohort not in LINK.
        """
        if tuple(target_cols) != TARGET_COLS:
            raise ValueError(
                f"10 s windows support target_cols={TARGET_COLS}, " f"got {tuple(target_cols)}"
            )
        if (
            getattr(args, "anchor_mode", "reference") != "reference"
            or getattr(args, "baseline_select", "reference") != "reference"
            or not getattr(args, "recompute_delta", True)
        ):
            raise ValueError(
                "10 s windows support only anchor_mode=reference, "
                "baseline_select=reference and recompute_delta"
            )
        cohort = args.dataset
        if cohort not in LINK:
            raise ValueError(
                f"no verified template -> 10 s window link for "
                f"{cohort!r}; known: {sorted(LINK)}"
            )

        # The template dataset only supplies split, baselines and labels here;
        # the window store carries the channels, so it is built PPG-only and
        # never opens the 3-peak modality files.
        tpl_args = copy.copy(args)
        tpl_args.modalities = ["ppg"]
        self.template = tpl = RCEDataset(
            args=tpl_args,
            root_dir=root_dir,
            label_filter=label_filter,
            target_cols=target_cols,
            holdout_datasets=holdout_datasets,
        )

        segments = getattr(args, SEGMENTS_ARG[cohort])
        cohort_dir = Path(args.window_root) / cohort

        wdir = cohort_dir / segments
        # data.modalities selects which channels a window carries. ["ppg"] is
        # the historical single-channel behaviour and loads exactly ppg.npy, so
        # every saved 10 s run is unchanged. Extra modalities come from the SAME
        # store directory and share its row indexing, so they need no separate
        # link: the multimodal stores are the plain ones plus vpg/apg/integral,
        # each per-subject z-normed per channel (summary.json:
        # per_channel_standardised). Point --*_window_segments at the
        # segments_multimodal_* directory to get them.
        self.modalities = [str(m) for m in (getattr(args, "modalities", None) or ["ppg"])]
        self._streams = []
        for m in self.modalities:
            f = wdir / f"{m}.npy"
            if not f.exists():
                raise FileNotFoundError(
                    f"modality {m!r} not in {wdir}. Available: "
                    f"{sorted(q.stem for q in wdir.glob('*.npy'))}. The "
                    "multimodal stores are named segments_multimodal_*; pass "
                    "one via --vital_window_segments / --aurora_window_segments."
                )
            self._streams.append(np.load(f, mmap_mode="r"))
        self.ppg = self._streams[0]
        self.index = np.load(wdir / "index.npy")  # in memory: col 0 rewritten below
        meta = np.load(wdir / "metadata.npy", mmap_mode="r")
        # No uid column in the 10 s metadata, so metadata_cols apply unshifted.
        cols = joblib.load(cohort_dir / "id_maps.joblib")["metadata_cols"]
        self._bp = bp = np.asarray(meta[:, [cols["sbp"], cols["dbp"]]], dtype=np.float32)
        n = len(self.index)
        logging.info(
            "[10s] %s: ppg=%s index=%s | link=%s",
            wdir,
            self.ppg.shape,
            self.index.shape,
            LINK[cohort],
        )

        # ─── template -> window ────────────────────────────────────────────
        if LINK[cohort] == "alignment":
            t2w = _link_alignment(tpl, cohort_dir, self.index, segments)
        else:
            t2w = _link_labels(tpl, self.index, bp)
        has = np.flatnonzero(t2w >= 0)
        t_bp = np.stack(
            [
                np.asarray(tpl.metadata[has, c], dtype=np.float32)
                for c in (tpl.col_sbp, tpl.col_dbp)
            ],
            axis=1,
        )
        if not np.array_equal(t_bp, bp[t2w[has]], equal_nan=True):
            raise RuntimeError(
                "template and window sbp/dbp differ: the " "template -> window link is wrong"
            )

        # Subject and dataset id per window, taken from its templates, so the
        # split, the sampler and the reports see the template run's ids (the
        # 10 s pulseDB store ships dataset_id 4, the template store 0).
        self.packed_subject_ids = np.full(n, -1, dtype=np.int64)
        self.packed_subject_ids[t2w[has]] = tpl.packed_subject_ids[has]
        if (self.packed_subject_ids[t2w[has]] != tpl.packed_subject_ids[has]).any():
            raise RuntimeError("a 10 s window holds templates of two subjects")
        self.index[:, WIN_COL_DATASET] = -1
        self.index[t2w[has], WIN_COL_DATASET] = np.asarray(
            tpl.index[has, INDEX_COL_DATASET_ID], dtype=np.int64
        )
        self.dataset_id_col = WIN_COL_DATASET

        # ─── baseline window = the window holding the baseline template ────
        self._baseline_index = {}
        no_window = []
        for sid, trow in tpl._baseline_index.items():
            w = int(t2w[trow])
            if w < 0:
                no_window.append(sid)
            else:
                self._baseline_index[sid] = w
        if not self._baseline_index:
            raise RuntimeError("no subject's baseline template has a 10 s window")
        if no_window:
            logging.warning(
                "[10s] %d/%d subjects dropped: their baseline " "template has no 10 s window",
                len(no_window),
                len(tpl._baseline_index),
            )
        sids = np.fromiter(
            self._baseline_index.keys(), dtype=np.int64, count=len(self._baseline_index)
        )
        brow = np.fromiter(
            self._baseline_index.values(), dtype=np.int64, count=len(self._baseline_index)
        )
        o = np.argsort(sids)
        sids, brow = sids[o], brow[o]
        pos = np.clip(np.searchsorted(sids, self.packed_subject_ids), 0, len(sids) - 1)
        self._baseline_row = np.where(sids[pos] == self.packed_subject_ids, brow[pos], -1)

        # ─── Δ targets ─────────────────────────────────────────────────────
        have = self._baseline_row >= 0
        self._targets = np.full((n, 2), np.nan, dtype=np.float32)
        # float64 difference cast to float32, as dataset_new's Δ rewrite does
        self._targets[have] = (
            bp[have].astype(np.float64) - bp[self._baseline_row[have]].astype(np.float64)
        ).astype(np.float32)

        # ─── rows: windows holding >= 1 template the template dataset kept ──
        w_kept = t2w[tpl.rows]
        kept = np.zeros(n, dtype=bool)
        kept[w_kept[w_kept >= 0]] = True
        finite = np.isfinite(self._targets).all(axis=1)
        self.rows = np.flatnonzero(kept & have & finite)
        logging.info(
            "[10s] %d/%d windows used | %d/%d kept templates lie in no window "
            "| %d windows dropped for NaN targets | subjects: %d template, "
            "%d window",
            len(self.rows),
            n,
            int((w_kept < 0).sum()),
            len(tpl.rows),
            int((kept & have & ~finite).sum()),
            len(np.unique(tpl.packed_subject_ids[tpl.rows])),
            len(np.unique(self.packed_subject_ids[self.rows])),
        )

        self.target_cols = TARGET_COLS
        self.n_outputs = len(TARGET_COLS)
        self.anchor_mode = "reference"

    # ----------------------------------------------------------------- #
    def __len__(self):
        return len(self.rows)

    def _fetch_x(self, idx):
        """Returns (C, L) with one channel per entry of data.modalities (C=1 by default)."""
        if len(self._streams) == 1:
            return torch.from_numpy(np.array(self.ppg[idx], dtype=np.float32)).unsqueeze(0)
        return torch.from_numpy(
            np.stack([np.array(a[idx], dtype=np.float32) for a in self._streams])
        )

    def __getitem__(self, i):
        idx = int(self.rows[i])
        b_row = int(self._baseline_row[idx])
        return (
            self._fetch_x(idx),
            self._fetch_x(b_row),
            torch.from_numpy(self._targets[idx].copy()),
            int(self.packed_subject_ids[idx]),
            idx,
            int(self.index[idx, WIN_COL_DATASET]),
            # index 6: the baseline window's own [SBP, DBP], as in dataset_new
            torch.from_numpy(np.array(self._bp[b_row], dtype=np.float32)),
        )

    def subset(self, rows) -> "RCE10sDataset":
        """A view on `rows` that shares every array with this dataset."""
        view = copy.copy(self)  # shares every array
        view.rows = np.asarray(rows)
        return view

    def get_targets(self) -> np.ndarray:
        """Returns the (n_rows, n_targets) float64 targets of the current rows."""
        return np.asarray(self._targets[self.rows], dtype=np.float64)

    targets = get_targets

    def reference_bp(self) -> np.ndarray:
        """Returns the (n_rows, 2) float64 baseline-window [SBP, DBP] of the current rows.

        targets() + reference_bp() is each row's own [SBP, DBP]: the --target abs target.
        """
        return np.asarray(self._bp[self._baseline_row[self.rows]], dtype=np.float64)

    def baseline_sbp_stats(self):
        """Returns (mean, std) of the baseline-window SBP over the current rows."""
        v = np.asarray(self._bp[self._baseline_row[self.rows], 0], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(v.mean()), float(v.std())

    def baseline_dbp_stats(self) -> tuple[float, float]:
        """Returns (mean, std) of the baseline-window DBP over the current rows."""
        v = np.asarray(self._bp[self._baseline_row[self.rows], 1], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(v.mean()), float(v.std())

    def describe(self):
        """Log window / subject counts and the target distribution of the current rows."""
        subj = self.packed_subject_ids[self.rows]
        n_s = len(np.unique(subj))
        t = self.get_targets()
        tpl = self.template
        logging.info("=" * 80)
        logging.info(
            " 10 s windows after filtering | %d windows, %d subjects "
            "(%.1f per subject) | template run: %d templates, %d "
            "subjects",
            len(self.rows),
            n_s,
            len(self.rows) / max(1, n_s),
            len(tpl.rows),
            len(np.unique(tpl.packed_subject_ids[tpl.rows])),
        )
        logging.info(
            " delta_sbp %.1f +- %.1f | delta_dbp %.1f +- %.1f",
            t[:, 0].mean(),
            t[:, 0].std(),
            t[:, 1].mean(),
            t[:, 1].std(),
        )
        logging.info("=" * 80)

    def close(self):
        """Close the template store and the memory-mapped window array."""
        self.template.close()
        mm = getattr(self.ppg, "_mmap", None)
        if mm is not None:
            mm.close()


# =========================================================================== #
def make_split_fn(args, base):
    """Returns split_fn(rows) -> (train, val, test) WINDOW rows from the template run's split.

    The template run's split (dataset_new.make_split_fn on the template rows)
    is applied per subject.
    """
    tpl = base.template
    tpl_split = template_split_fn(args, tpl)
    memo = {}  # the template split is deterministic (run seed): computed once

    def split_fn(rows):
        rows = np.asarray(rows)
        subj = base.packed_subject_ids[rows]
        parts, n_subj = [], []
        if "parts" not in memo:
            memo["parts"] = tpl_split(tpl.rows)
        for t_rows in memo["parts"]:
            s = np.unique(tpl.packed_subject_ids[np.asarray(t_rows)])
            m = np.isin(subj, s)
            parts.append(rows[m])
            n_subj.append(len(np.unique(subj[m])))
        logging.info(
            "[10s split] windows train/val/test = %d/%d/%d | " "subjects %d/%d/%d",
            *map(len, parts),
            *n_subj,
        )
        n_out = len(rows) - sum(map(len, parts))
        if n_out:
            logging.warning("[10s split] %d windows belong to no template " "split", n_out)
        return tuple(parts)

    return split_fn
