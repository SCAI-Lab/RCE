"""Training-diagnostic figures: split diagnostics, training curves and the RnC gap.

Run as a script, plots the curves of one run from its history.json, live checkpoint or run.log,
or (--rnc-gap) compares the RnC stage of several runs.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp


def plot_split_diagnostics(
    sbp_vals: np.ndarray,
    rows: np.ndarray,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    test_rows: np.ndarray,
    subject_ids: np.ndarray,  # shape == sbp_vals: subject_id per row
    dataset_ids: np.ndarray,
    out_path: str | Path,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    n_bins: int = 30,
    title: str | None = None,
):
    """Plots how a train/val/test split distributes SBP, rows and subjects.

    Args:
        sbp_vals: (N,) SBP per row, aligned with `rows`.
        rows: (N,) the canonical row indices being split.
        train_rows: Canonical row indices in the train split.
        val_rows: Canonical row indices in the val split.
        test_rows: Canonical row indices in the test split.
        subject_ids: (N,) subject_id per row, aligned with `rows`.
        dataset_ids: (N,) dataset id per row, aligned with `subject_ids`, or None.
        out_path: Where to save the PNG.
        ratios: Requested (train, val, test) ratios for comparison.
        n_bins: Histogram bin count.
        title: Optional figure title.
    """
    rows = np.asarray(rows)
    sbp_vals = np.asarray(sbp_vals, dtype=float)
    subject_ids = np.asarray(subject_ids)
    if dataset_ids is not None:
        dataset_ids = np.asarray(dataset_ids)
        assert len(dataset_ids) == len(subject_ids), "dataset_ids must align with subject_ids"
    train_rows = np.asarray(train_rows)
    val_rows = np.asarray(val_rows)
    test_rows = np.asarray(test_rows)

    # Local position lookup (canonical row -> position in `rows`) by a sorted
    # search instead of a per-row Python dict over millions of rows.
    order = np.argsort(rows, kind="stable")
    rows_sorted = rows[order]

    def local_idx(split_rows):
        split_rows = np.asarray(split_rows, dtype=np.int64)
        if split_rows.size == 0:
            return np.empty(0, dtype=np.int64)
        pos = np.searchsorted(rows_sorted, split_rows)
        if (pos >= len(rows_sorted)).any() or (
            rows_sorted[np.minimum(pos, len(rows_sorted) - 1)] != split_rows
        ).any():
            raise KeyError("split rows that are not in `rows`")
        return order[pos]

    def sbp_for(split_rows):
        v = sbp_vals[local_idx(split_rows)]
        return v[np.isfinite(v)]

    if dataset_ids is None:
        subj_key = np.asarray(subject_ids, dtype=np.int64)
    else:
        # Composite key: (dataset_id, subject_id) is globally unique
        subj_key = np.asarray(dataset_ids, dtype=np.int64) * (
            int(np.max(subject_ids)) + 1
        ) + np.asarray(subject_ids, dtype=np.int64)

    def subjects_for(split_rows):
        return np.unique(subj_key[local_idx(split_rows)])

    sbp_all = sbp_vals[np.isfinite(sbp_vals)]
    sbp_tr = sbp_for(train_rows)
    sbp_va = sbp_for(val_rows)
    sbp_te = sbp_for(test_rows)

    # KS tests vs the global distribution. Lower D = closer match.
    ks_tr = ks_2samp(sbp_tr, sbp_all).statistic if len(sbp_tr) else np.nan
    ks_va = ks_2samp(sbp_va, sbp_all).statistic if len(sbp_va) else np.nan
    ks_te = ks_2samp(sbp_te, sbp_all).statistic if len(sbp_te) else np.nan

    # Subject sets per split for leakage check.
    s_tr, s_va, s_te = subjects_for(train_rows), subjects_for(val_rows), subjects_for(test_rows)
    leak_tr_va = len(np.intersect1d(s_tr, s_va))
    leak_tr_te = len(np.intersect1d(s_tr, s_te))
    leak_va_te = len(np.intersect1d(s_va, s_te))
    total_leak = leak_tr_va + leak_tr_te + leak_va_te

    # Shared bin edges so histograms are comparable.
    edges = np.linspace(sbp_all.min(), sbp_all.max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = (edges[1] - edges[0]) / 4

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    if title:
        fig.suptitle(title, fontsize=12, y=1.00)

    colors = {"all": "#444444", "train": "#2e86ab", "val": "#06a77d", "test": "#e63946"}

    # ---- (0,0): source distribution ----
    ax = axes[0, 0]
    ax.hist(sbp_all, bins=edges, color=colors["all"], alpha=0.7, edgecolor="white")
    ax.axvline(
        np.median(sbp_all), color="black", lw=1, ls="--", label=f"median={np.median(sbp_all):.1f}"
    )
    ax.set_xlabel("SBP (mmHg)")
    ax.set_ylabel("count")
    ax.set_title(f"source distribution  (N={len(sbp_all)})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (0,1): per-split density curves ----
    ax = axes[0, 1]
    for label, vals, c, ks in [
        ("all", sbp_all, colors["all"], None),
        ("train", sbp_tr, colors["train"], ks_tr),
        ("val", sbp_va, colors["val"], ks_va),
        ("test", sbp_te, colors["test"], ks_te),
    ]:
        if len(vals) == 0:
            continue
        hist, _ = np.histogram(vals, bins=edges, density=True)
        lbl = f"{label} (n={len(vals)})"
        if ks is not None:
            lbl += f"  KS={ks:.3f}"
        ax.plot(centers, hist, color=c, lw=2, label=lbl, alpha=0.85)
        ax.fill_between(centers, hist, alpha=0.12, color=c)
    ax.set_xlabel("SBP (mmHg)")
    ax.set_ylabel("density")
    ax.set_title("per-split density vs source  (KS = max deviation, lower=better)")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.3)

    # ---- (1,0): side-by-side histograms ----
    ax = axes[1, 0]
    for offset, (label, vals, c) in enumerate(
        [
            ("train", sbp_tr, colors["train"]),
            ("val", sbp_va, colors["val"]),
            ("test", sbp_te, colors["test"]),
        ]
    ):
        if len(vals) == 0:
            continue
        hist, _ = np.histogram(vals, bins=edges)
        # normalize by split size so distributions are comparable
        hist_frac = hist / max(len(vals), 1)
        ax.bar(
            centers + (offset - 1) * w,
            hist_frac,
            width=w,
            color=c,
            label=label,
            edgecolor="white",
            lw=0.5,
        )
    ax.set_xlabel("SBP (mmHg)")
    ax.set_ylabel("fraction of split")
    ax.set_title("normalized histograms per split")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    # ---- (1,1): achieved ratios + leakage banner ----
    ax = axes[1, 1]
    ax.axis("off")
    total = len(rows)
    achieved = np.array([len(train_rows), len(val_rows), len(test_rows)]) / total

    labels = ["train", "val", "test"]
    y = np.arange(3)
    bar_h = 0.35
    ax.barh(y + bar_h / 2, ratios, bar_h, color="lightgray", label="requested")
    ax.barh(
        y - bar_h / 2,
        achieved,
        bar_h,
        color=[colors["train"], colors["val"], colors["test"]],
        label="achieved",
    )
    for i, (r, a) in enumerate(zip(ratios, achieved)):
        ax.text(
            max(r, a) + 0.01,
            y[i] - bar_h / 2,
            f"{a*100:.1f}%  (n={[len(train_rows),len(val_rows),len(test_rows)][i]})",
            va="center",
            fontsize=9,
        )
        ax.text(
            r + 0.01,
            y[i] + bar_h / 2,
            f"target {r*100:.1f}%",
            va="center",
            fontsize=8,
            color="gray",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, max(ratios + tuple(achieved)) * 1.4)
    ax.set_xlabel("fraction of rows")
    ax.set_title("achieved vs requested ratios")
    ax.legend(loc="lower right", fontsize=8)
    ax.invert_yaxis()
    ax.axis("on")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Leakage banner overlaid on this panel
    leak_color = "#06a77d" if total_leak == 0 else "#e63946"
    if dataset_ids is not None:
        key_label = "(dataset_id, subject_id)"
    else:
        key_label = "subject_id"

    leak_text = (
        "subject leakage: 0 (disjoint ✓)"
        if total_leak == 0
        else f"LEAKAGE ({key_label}): train∩val={leak_tr_va}  "
        f"train∩test={leak_tr_te}  val∩test={leak_va_te}"
    )

    n_subj_total = len(np.union1d(np.union1d(s_tr, s_va), s_te))
    subj_text = (
        f"subjects: train={len(s_tr)}  val={len(s_va)}  "
        f"test={len(s_te)}  (total unique: {n_subj_total})"
    )
    ax.text(
        0.5,
        -0.24,
        leak_text,
        transform=ax.transAxes,
        ha="center",
        color="white",
        fontsize=10,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=leak_color, edgecolor="none"),
    )
    ax.text(0.5, -0.32, subj_text, transform=ax.transAxes, ha="center", fontsize=9, color="dimgray")

    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return {
        "ks_train": ks_tr,
        "ks_val": ks_va,
        "ks_test": ks_te,
        "leak_tr_va": leak_tr_va,
        "leak_tr_te": leak_tr_te,
        "leak_va_te": leak_va_te,
        "achieved_ratios": achieved.tolist(),
    }


# --------------------------------------------------------------------------- #
# Training curves
# --------------------------------------------------------------------------- #
# Three sources, in decreasing order of what they carry:
#   .json  history.json         — full per-epoch records, written when a phase
#                                 finishes cleanly.
#   .pt    last_<phase>.pt      — the same records, rewritten by _write_live
#                                 EVERY epoch, so they survive a crash.
#   .log   run.log              — last resort. The per-epoch line train_loop
#                                 emits carries only the totals:
#     [tag/phase] ep 29 | lr 8.31e-06 | train 3.2708 | val 3.9673 mae [14.99 7.02] | 2138.4s
#                                 no me/sd and no per-term breakdown, so the
#                                 loss-terms panel is unavailable from a log.
_RUN_START_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ \| \w+ \| device=")
_EPOCH_RE = re.compile(
    r"\[(?P<tag>[^\]]+)\] ep\s*(?P<epoch>\d+) \| lr (?P<lr>\S+) \| "
    r"train (?P<train>\S+) \| val (?P<val>\S+) mae \[(?P<mae>[^\]]*)\]"
)
_FLOAT_RE = re.compile(r"[-+]?(?:nan|inf|\d*\.?\d+(?:[eE][-+]?\d+)?)")


def _log_runs(lines):
    """Split log lines into (start_timestamp, epoch_records) per process start.

    A run is everything from one `device=` banner to the next. Runs with no
    epoch lines (crashes during data loading — most of them, typically) are
    dropped, otherwise `run="last"` would land on an empty plot.
    """
    runs, start, rows = [], None, []
    for line in lines:
        m = _RUN_START_RE.match(line)
        if m:
            if rows:
                runs.append((start, rows))
            start, rows = m.group(1), []
            continue
        m = _EPOCH_RE.search(line)
        if m:
            mae = [float(v) for v in _FLOAT_RE.findall(m.group("mae"))]
            rows.append(
                {
                    "phase": m.group("tag").split("/")[-1],
                    "epoch": int(m.group("epoch")),
                    "lr": float(m.group("lr")),
                    "train_loss": float(m.group("train")),
                    "val_loss": float(m.group("val")),
                    "val_mae": mae,
                    "val_mae_sbp": mae[0] if len(mae) > 0 else float("nan"),
                    "val_mae_dbp": mae[1] if len(mae) > 1 else float("nan"),
                }
            )
    if rows:
        runs.append((start, rows))
    return runs


def _loss_terms(recs):
    """Term base names present in the records, in loss-definition order.

    RCELoss emits `<term>` and `<term>_weighted` pairs (plus `total` and
    the regression term). Terms that stay identically zero for the whole phase
    — huber during a representation stage, dist when lambda_D=0 — are dropped:
    they are flat lines at 0 that only cost the log-scale panel its range.
    """
    skip = {"loss", "total"}
    names = []
    # Scanned across every record, not just the first: a staged run changes
    # loss between phases, so rnc exists only in stage 1 and huber only in
    # stage 2. Terms missing from a phase are drawn as gaps there.
    for r in recs:
        for k in r:
            if not k.startswith("train_") or k.endswith("_weighted"):
                continue
            term = k[len("train_") :]
            if term in skip or term in names:
                continue
            if any(abs(float(rr.get(k, 0.0))) > 0 for rr in recs):
                names.append(term)
    return names


def _term_key(recs, prefix, term):
    """`<prefix>_<term>_weighted` if any record has it, else `<prefix>_<term>`.

    The weighted value is what enters the total; when lambda == 1 the two are
    equal. Presence is tested over all records for the same reason as above.
    """
    w = f"{prefix}_{term}_weighted"
    return w if any(w in r for r in recs) else f"{prefix}_{term}"


def _read_history(path, run="last"):
    """Loads per-epoch records from a history.json, a last_*.pt, a run.log or a phase directory.

    Returns (records, stamp, source_label). `stamp` names the output file:
    for a log it is the selected run's start time (a log accumulates runs, so
    the start date is what disambiguates them); otherwise the newest source
    file's mtime.
    """
    path = Path(path)

    # A staged run writes ONE live checkpoint PER PHASE into the same phase
    # directory (train_loop is called per stage with ckpt_stem=f"last_{name}"),
    # each holding only its own stage's epochs. Given the directory, stitch
    # them back into the single run they came from — mtime order is stage
    # order, since a stage only starts once the previous one has finished.
    # history.json, written when the run completes, already holds all stages,
    # so it wins when present.
    if path.is_dir():
        hj = path / "history.json"
        if hj.exists():
            return _read_history(hj)
        cks = sorted(path.glob("last*.pt"), key=lambda p: p.stat().st_mtime)
        if not cks:
            raise ValueError(f"no history.json and no last*.pt in {path}")
        recs, stamp, labels = [], None, []
        for ck in cks:
            r, stamp, _ = _read_history(ck)
            recs += r
            labels.append(ck.stem)
        return recs, stamp, f"live checkpoints: {', '.join(labels)}"

    suffix = path.suffix.lower()

    if suffix == ".log":
        runs = _log_runs(path.read_text(encoding="utf-8", errors="replace").splitlines())
        if not runs:
            raise ValueError(f"no epoch lines found in {path}")
        start, recs = runs[len(runs) - 1 if run == "last" else int(run)]
        stamp = start.replace("-", "").replace(":", "").replace(" ", "_")
        return recs, stamp, "run.log (totals only)"

    if suffix == ".json":
        recs = json.loads(path.read_text(encoding="utf-8"))["per_epoch"]
        label = "history.json"
    elif suffix == ".pt":
        # plotting from json/log must not need torch
        import torch  # pylint: disable=import-outside-toplevel

        recs = torch.load(path, map_location="cpu", weights_only=False)["history"]
        label = f"{path.name} (live checkpoint)"
    else:
        raise ValueError(f"expected a directory or .json/.pt/.log, " f"got {path.suffix!r}")

    if not recs:
        raise ValueError(f"empty history in {path}")
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    return recs, stamp, label


def plot_training_curves(
    path: str | Path,
    out_dir: str | Path | None = None,
    run: int | str = "last",
    title: str | None = None,
):
    """Plot train/val loss, lr, val MAE and — where available — the loss terms.

    Args:
        path:    history.json, a last_<phase>.pt live checkpoint, a run.log, or
                 the phase directory holding them — a directory takes
                 history.json if present, else concatenates every last*.pt in
                 mtime order, which is how a staged run's stage-1 and stage-2
                 checkpoints become one curve. Prefer .json/.pt/a directory:
                 they carry the per-term breakdown a log does not.
        out_dir: where to write the PNG (default: alongside `path`).
        run:     .log only — "last" (default), or an index into the runs that
                 logged at least one epoch, e.g. -2 for the run before last.
                 Ignored for .json/.pt, which hold a single run.
        title:   optional figure title.

    The file is named training_curves_YYYYmmdd_HHMMSS.png — for a log, the
    selected run's start time, so plotting an older run never overwrites the
    newest; otherwise the source file's mtime.

    Returns:
        (out_path, records) — records use the same keys as train_loop's
        `history` entries.
    """
    path = Path(path)
    recs, stamp, source = _read_history(path, run)

    home = path if path.is_dir() else path.parent
    out_dir = Path(out_dir) if out_dir is not None else home
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"training_curves_{stamp}.png"

    # Epoch numbers restart at each phase, so x is a running position and the
    # tick labels carry the real epoch number.
    x = np.arange(len(recs))
    epochs = [r["epoch"] for r in recs]
    # history.json/last_*.pt store the full tag ("R6_stage/subtract/.../rnc_recon");
    # the log parser already keeps only the phase. Take the last segment either way.
    phases = [str(r["phase"]).rsplit("/", maxsplit=1)[-1] for r in recs]

    def mae_of(rec):
        """Channel MAEs, however this source spells them.

        train_loop writes val_mae_c<i>, surgical.py only val_mae_sbp/dbp, and
        the log parser hands back a plain list.
        """
        if "val_mae" in rec:
            return list(rec["val_mae"])
        ch = [rec[k] for k in sorted(rec) if re.fullmatch(r"val_mae_c\d+", k)]
        if ch:
            return ch
        return [rec[k] for k in ("val_mae_sbp", "val_mae_dbp") if k in rec]

    colors = {"train": "#2e86ab", "val": "#e63946", "lr": "#444444"}
    ch_colors = ["#2e86ab", "#06a77d", "#e9c46a", "#9b5de5"]
    term_colors = ["#9b5de5", "#06a77d", "#f4a261", "#2e86ab", "#e63946"]
    maes = [mae_of(r) for r in recs]
    n_ch = max(len(m) for m in maes)
    ch_labels = ["sbp", "dbp"][:n_ch] + [f"c{i}" for i in range(2, n_ch)]

    # The per-term panel only exists when the source carries the breakdown.
    terms = _loss_terms(recs)
    n_panels = 4 if terms else 3

    # Panel order: loss, val MAE, loss terms, lr. The lr sits at the BOTTOM —
    # it is the panel one consults last, and the shared x-axis puts the epoch
    # labels under it either way.
    ax_loss, ax_mae = 0, 1
    ax_terms = 2 if terms else None
    ax_lr = n_panels - 1

    # Series are drawn one phase at a time: consecutive phases optimise
    # different losses, so a line joining them would show a drop that is only a
    # change of objective.
    bounds = [i for i in range(1, len(recs)) if phases[i] != phases[i - 1]]
    segments = list(zip([0] + bounds, bounds + [len(recs)]))

    fig, axes = plt.subplots(n_panels, 1, figsize=(11, 3.3 * n_panels), sharex=True)
    labelled = set()

    for s, (lo, hi) in enumerate(segments):
        seg, sx = recs[lo:hi], x[lo:hi]
        first = s == 0
        axes[0].plot(
            sx,
            [r["train_loss"] for r in seg],
            color=colors["train"],
            lw=2,
            marker="o",
            ms=3,
            label="train" if first else None,
        )
        axes[0].plot(
            sx,
            [r["val_loss"] for r in seg],
            color=colors["val"],
            lw=2,
            marker="o",
            ms=3,
            label="val" if first else None,
        )
        axes[ax_lr].plot(
            sx, [r["lr"] for r in seg], color=colors["lr"], lw=2, drawstyle="steps-post"
        )
        for i in range(n_ch):
            vals = [m[i] if i < len(m) else np.nan for m in maes[lo:hi]]
            axes[ax_mae].plot(
                sx,
                vals,
                color=ch_colors[i % len(ch_colors)],
                lw=2,
                marker="o",
                ms=3,
                label=f"val MAE {ch_labels[i]}" if first else None,
            )
        # val_sel is what train_loop actually minimises: the val MAE SUM for a
        # phase with a regression term, the val loss for a representation phase
        # (train.py `sel`). It belongs here rather than in the loss panel — for
        # a regression phase it is an mmHg quantity, ~40x the val loss.
        if any("val_sel" in r for r in seg):
            axes[ax_mae].plot(
                sx,
                [r.get("val_sel", np.nan) for r in seg],
                color=colors["val"],
                lw=1.5,
                ls=":",
                label="val_sel (selects the checkpoint)" if first else None,
            )
        for i, term in enumerate(terms):
            c = term_colors[i % len(term_colors)]
            tkey, vkey = _term_key(recs, "train", term), _term_key(recs, "val", term)
            # .get, not []: a term the loss of THIS phase does not name is
            # simply absent from its records and leaves a gap in the line.
            # Labels go on the first segment where the term APPEARS, not on
            # segment 0 — huber exists only in stage 2 and would lose its
            # legend entry otherwise.
            seen = any(tkey in r for r in seg)
            axes[ax_terms].plot(
                sx,
                [r.get(tkey, np.nan) for r in seg],
                color=c,
                lw=2,
                marker="o",
                ms=3,
                label=f"train {term}" if seen and term not in labelled else None,
            )
            if any(vkey in r for r in seg):
                axes[ax_terms].plot(
                    sx,
                    [r.get(vkey, np.nan) for r in seg],
                    color=c,
                    lw=1.5,
                    ls="--",
                    label=f"val {term}" if term not in labelled else None,
                )
            if seen:
                labelled.add(term)

    axes[ax_loss].set_ylabel("loss")
    axes[ax_lr].set_ylabel("lr")
    axes[ax_lr].set_yscale("log")
    axes[ax_mae].set_ylabel("val MAE (mmHg)")
    axes[ax_mae].legend(fontsize=9)
    if terms:
        axes[ax_terms].set_ylabel("loss terms (weighted)")
        # Terms routinely differ by orders of magnitude (a lambda_M=0.1 recon
        # term against an unweighted RnC one), so a linear axis flattens the
        # small ones onto zero. _loss_terms already dropped the all-zero ones,
        # but a term can still be 0 in the phase that does not use it.
        vals = [
            r.get(_term_key(recs, p, t), np.nan)
            for r in recs
            for p in ("train", "val")
            for t in terms
        ]
        if all(v > 0 for v in vals if np.isfinite(v)):
            axes[ax_terms].set_yscale("log")
        axes[ax_terms].legend(fontsize=9, ncol=2)
    axes[-1].set_xlabel("epoch")
    for a in axes:
        a.grid(alpha=0.3)

    # Phase boundaries + per-phase best val (each phase optimises a different
    # loss, so a single global minimum would be meaningless).
    for lo, hi in segments:
        for a in axes:
            if lo:
                a.axvline(lo - 0.5, color="gray", ls="--", lw=1, alpha=0.7)
        # The star must mark the epoch the CHECKPOINT came from, so it minimises
        # val_sel (train.py `sel`) — val MAE sum for a regression phase — and
        # only falls back to val_loss for a source that predates that key. An
        # argmin on val_loss put the star on a different epoch for every R1/R2
        # run, and on the first ramp epoch of a warmup run.
        cand = list(range(lo, hi))
        lam = [recs[i].get("lambda_rnc") for i in cand]
        if any(v is not None for v in lam):
            # RnC warmup: a ramp epoch's loss is small only because lambda_rnc
            # is, and train_loop refuses to select one. Full-weight epochs only.
            top = max(v for v in lam if v is not None)
            cand = [i for i in cand if recs[i].get("lambda_rnc", top) >= top]
        key = "val_sel" if all("val_sel" in recs[i] for i in cand) else "val_loss"
        best = min(cand, key=lambda i, key=key: recs[i][key])
        axes[ax_loss].plot(
            best,
            recs[best]["val_loss"],
            marker="*",
            ms=14,
            color=colors["val"],
            mec="black",
            mew=0.5,
            zorder=5,
        )
        if key == "val_sel":
            axes[ax_mae].plot(
                best,
                recs[best]["val_sel"],
                marker="*",
                ms=14,
                color=colors["val"],
                mec="black",
                mew=0.5,
                zorder=5,
            )
        # Along the bottom of the panel rather than at the star: a best epoch
        # at the left edge would otherwise sit under the legend.
        lbl = (
            f"{phases[lo]} — best ep {recs[best]['epoch']} "
            f"(val_sel {recs[best]['val_sel']:.4f}, "
            f"val_loss {recs[best]['val_loss']:.4f})"
            if key == "val_sel"
            else f"{phases[lo]} — best ep {recs[best]['epoch']} "
            f"(val_loss {recs[best]['val_loss']:.4f})"
        )
        axes[ax_loss].text(
            0.5 * (lo + hi - 1),
            0.03,
            lbl,
            transform=axes[ax_loss].get_xaxis_transform(),
            ha="center",
            fontsize=9,
            color="dimgray",
        )
    axes[0].legend(fontsize=9, loc="upper right")

    step = max(1, len(recs) // 25)
    axes[-1].set_xticks(x[::step])
    axes[-1].set_xticklabels([epochs[i] for i in x[::step]])

    fig.suptitle(title or f"{home.name} — {len(recs)} epochs from {source}", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path, recs


def _run_label(path):
    """'.../bs/128/a_pretraining' -> 'bs/128'; otherwise the directory name."""
    p = Path(path)
    home = p if p.is_dir() else p.parent
    if home.name in ("a_pretraining", "b_transfer"):
        home = home.parent
    parent = home.parent.name
    return f"{parent}/{home.name}" if parent else home.name


def plot_rnc_gap(
    paths,
    out_dir: str | Path | None = None,
    title: str | None = None,
    labels: list[str] | None = None,
):
    """Compare RnC representation stages across runs, on a batch-size-free axis.

    The RnC loss is not comparable across batch sizes: the batch IS the
    contrastive set, so a larger n means more negatives per anchor and a larger
    loss even for an identical representation. The no-information value grows
    like log(n/2), so what IS comparable is the GAP below it:

        gap = log(n/2) - val_RnC

    Positive means the representation orders held-out samples better than
    chance; rising means it is still learning. A raw val_RnC of 5.4 at n=256
    and 2.8 at n=32 can be the same representation.

    n comes from each record's `stage_batch_size` (written by _fit_staged), so
    a run that changed batch size per phase is read correctly. Records without
    it — anything trained before optim.stage_batch_size existed — fall back to
    the run's own optim.batch_size only if a caller supplies it; otherwise the
    run is skipped with a warning rather than silently plotted against the
    wrong n.

    CAVEAT the plot cannot know: log(n/2) is an ANALYTIC reference, not a
    measured chance level. Empirically it sits ~0.3 above epoch-1 val_RnC on
    these runs, roughly constant in n, so it biases every curve by about the
    same amount and comparisons between arms survive — but a gap of 0 does not
    mean exactly chance. The right-hand panel shows the raw losses against
    their own log(n/2) lines so that offset stays visible.

    Args:
        paths:   one or more history.json / phase directories (see _read_history).
        out_dir: where to write the PNG (default: the first path's parent).
        title:   optional figure title.
        labels:  one per path; default is '<sweep>/<value>' from the path.

    Returns:
        (out_path, series) — series maps label -> dict with epochs, n, val_rnc,
        train_rnc and the two gap arrays.
    """
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    if labels is not None and len(labels) != len(paths):
        raise ValueError(f"{len(labels)} labels for {len(paths)} paths")
    labels = labels or [_run_label(p) for p in paths]

    series = {}
    for path, label in zip(paths, labels):
        recs, _, _ = _read_history(path)
        # The representation phase only. A staged run's stage 2 is a regression
        # loss on the same records, and averaging the two would be meaningless.
        rnc = [
            r for r in recs if "rnc" in str(r.get("stage_loss_mode", r.get("stage", ""))).split("_")
        ]
        if not rnc:
            print(f"[rnc-gap] {label}: no RnC stage in {path} — skipped")
            continue
        ns = {r.get("stage_batch_size") for r in rnc}
        if None in ns:
            print(
                f"[rnc-gap] {label}: records carry no stage_batch_size "
                f"(run predates it) — skipped"
            )
            continue
        if len(ns) > 1:
            print(
                f"[rnc-gap] {label}: batch size changes within the phase "
                f"({sorted(ns)}) — skipped"
            )
            continue
        n = ns.pop()

        # val_rnc is the unweighted term; val_loss equals it when lambda_rnc=1
        # and the phase has no other term, but the term is the honest source.
        def term(r, p):
            v = r.get(f"{p}_rnc")
            return float(v) if v is not None else float(r[f"{p}_loss"])

        base = float(np.log(n / 2.0))
        val = np.array([term(r, "val") for r in rnc])
        tr = np.array([term(r, "train") for r in rnc])
        series[label] = {
            "epochs": np.array([r["epoch"] for r in rnc]),
            "n": n,
            "baseline": base,
            "val_rnc": val,
            "train_rnc": tr,
            "val_gap": base - val,
            "train_gap": base - tr,
        }

    if not series:
        raise ValueError("no run supplied a plottable RnC stage")

    out_dir = Path(out_dir) if out_dir is not None else Path(paths[0]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"rnc_gap_{stamp}.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cmap = plt.get_cmap("viridis")
    order = sorted(series, key=lambda k: (series[k]["n"], k))
    colors = {k: cmap(i / max(1, len(order) - 1) * 0.85) for i, k in enumerate(order)}

    ax = axes[0]
    for k in order:
        s, c = series[k], colors[k]
        ax.plot(s["epochs"], s["val_gap"], "-", color=c, lw=2, label=f"{k}  (n={s['n']})")
        ax.plot(s["epochs"], s["train_gap"], "--", color=c, lw=1, alpha=0.55)
    ax.axhline(0.0, color="k", lw=1, ls=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"$\log(n/2) - \mathrm{RnC}$")
    ax.set_title(
        "Gap below the no-information baseline\n" "solid = val, dashed = train; higher is better",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for k in order:
        s, c = series[k], colors[k]
        ax.plot(s["epochs"], s["val_rnc"], "-", color=c, lw=2, label=k)
        ax.axhline(s["baseline"], color=c, lw=1, ls=":", alpha=0.7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val RnC")
    ax.set_title(
        "Raw val RnC, with each run's own log(n/2)\n" "(dotted) — not comparable across n",
        fontsize=10,
    )
    ax.grid(alpha=0.3)

    fig.suptitle(title or "RnC representation stage — batch-size-normalised", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path, series


def main():
    """CLI: training curves from history.json / live checkpoint / run.log."""
    p = argparse.ArgumentParser(
        description="Plot training curves from a history.json, a last_<phase>.pt "
        "live checkpoint, or (totals only) a run.log."
    )
    p.add_argument(
        "path",
        nargs="+",
        help="history.json | last_<phase>.pt | run.log; several " "runs only with --rnc-gap",
    )
    p.add_argument("--out-dir", default=None, help="default: next to the source")
    p.add_argument(
        "--run", default="last", help="run.log only: 'last' (default) or an index, e.g. -2"
    )
    p.add_argument("--title", default=None)
    p.add_argument(
        "--rnc-gap",
        action="store_true",
        help="compare the RnC stage of several runs as "
        "log(n/2) - RnC, which is comparable across batch "
        "sizes as the raw loss is not",
    )
    p.add_argument(
        "--labels", nargs="+", default=None, help="--rnc-gap only: one legend label per path"
    )
    a = p.parse_args()

    if a.rnc_gap:
        out, series = plot_rnc_gap(a.path, a.out_dir, a.title, a.labels)
        for k, s in sorted(series.items(), key=lambda kv: kv[1]["n"]):
            print(
                f"{k:<14} n={s['n']:<5} baseline={s['baseline']:.3f}  "
                f"val gap {s['val_gap'][0]:+.3f} -> {s['val_gap'][-1]:+.3f}"
            )
        print(f"-> {out}")
    else:
        if len(a.path) > 1:
            raise SystemExit("several paths need --rnc-gap; " "plot_training_curves takes one run")
        out, recs = plot_training_curves(a.path[0], a.out_dir, a.run, a.title)
        print(f"{len(recs)} epochs -> {out}")


if __name__ == "__main__":
    main()
