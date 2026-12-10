"""Compare fine-tuning strategies against a reference, pooled PER ROW.

The RCE port of CNN_BiLSTM/plots/compare_ft.py. Same statistics, same
output stems, same LaTeX columns, so the two models' tables are comparable
side by side.

For each (dataset, method) run directory holding a `test_predictions.npz`,
load the row-level predictions, pair rows against the reference method by
template id (uid), and plot/tabulate the paired per-row differences in
absolute error:

    d_i = |pred_method,i − target_i| − |pred_ref,i − target_i|

Negative values mean the method is closer to the truth on that segment. The
pooled statistics (mean / median / % improved) are therefore segment-level, not
subject-level: every segment counts once, so subjects with more segments carry
more weight — which is what "pooled per row" means. Subject identity is still
tracked, and is used for the confidence interval: rows within a subject are
correlated, so a naive row bootstrap would understate the interval. The default
`ci_resample="subject"` resamples subjects (taking all of their rows) and is the
honest interval for a row-pooled mean; `ci_resample="row"` gives the plain iid
row bootstrap if you want it.

Pairing requires that both runs were evaluated on the same segments. Rows are
matched on uid; targets are cross-checked and a mismatch is logged loudly.

Layout assumed: <b_transfer>/<dataset>/<ft_mode>/, which is what `main.py`
writes.

RCE schema notes (the traps that differ from the CNN tree):
  * Channels are keyed "sbp"/"dbp" in summary.json even though the npz spells
    them "delta_sbp"/"delta_dbp" in `target_cols`. The short keys are used
    throughout here, because that is what the tables read from.
  * There is no `train_target_stats.json` sidecar. The skill denominator comes
    from `summary.json` -> `train_baselines.mae_zero_train`, falling back to
    mean(|targets|) over `train_predictions.npz`.
  * summary.json carries only mae/me/sd/rmse, so CCC and CP5/10/15 are always
    recomputed from `test_predictions.npz`.
  * A zeroshot run is scored on the whole cohort while the fine-tuned runs see
    only the held-out split, so most zeroshot rows have no partner. That is
    expected here, not a fault, and is logged at INFO.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# pylint: disable=wrong-import-position  # the backend must be chosen before pyplot loads
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rce.plots.report_after_run import (  # noqa: E402
    _TEX_LABELS,
    CP_THRESHOLDS,
    FIGSIZE_BARS,
    FIGURE_THEME,
    LEGEND_KW,
    _ccc,
    _colors,
    _fmt_me_sd,
    _init_style,
    _load_npz,
    _lw,
    _save_fig,
    _skill,
    default_out_dir,
)

# Display label per channel. The targets are deltas, so the axis label says so.
_CH_LABEL = {ch: _TEX_LABELS[f"delta_{ch}"] for ch in ("sbp", "dbp")}
_CH_TEX = _CH_LABEL
_CH_COL = {"sbp": 0, "dbp": 1}

# Display names for dataset directories.
_DS_LABEL = {"aurora_amb": "Aurora (amb)", "aurora_lab": "Aurora (lab)"}

# Datasets are nominal categories, not a ranking, so they get the blue ladder
# rather than the ordered stratum ramp (see figure_config notes).
_NOMINAL_LADDER_KEYS = ("p3", "p5", "p2", "p4")


def _nominal_colors(n: int) -> list[str]:
    ladder = _colors().get("ladder") or {}
    out = [ladder.get(k) for k in _NOMINAL_LADDER_KEYS if ladder.get(k)]
    if not out:
        out = ["#4A93D6", "#0C2E54", "#7FB2E5", "#1478C8"]
    return [out[i % len(out)] for i in range(n)]


def _legend_right(ax, handles):
    """Legend outside the axes on the right, matching report_after_run.py."""
    return ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), **LEGEND_KW)


# ─────────────────────────────────────────────────────────────────────────────
# Row-level loading
# ─────────────────────────────────────────────────────────────────────────────
def _row_errors(run_dir: Path, channel: str = "sbp") -> dict | None:
    """Row-level absolute errors for one run directory, or None.

    Returns {uids, subjs, abs_err, target} — one entry per evaluated segment.
    """
    col = _CH_COL[channel]
    npz = Path(run_dir) / "test_predictions.npz"
    if not npz.is_file():
        return None
    # _load_npz raises on a malformed file; one bad run must not kill the sweep.
    try:
        ep = _load_npz(npz)
    except (ValueError, OSError) as e:
        logging.warning("[skip] %s: %s", npz, e)
        return None

    preds = np.asarray(ep["preds"], dtype=np.float64)
    targets = np.asarray(ep["targets"], dtype=np.float64)
    if preds.ndim != 2 or preds.shape[1] <= col or len(preds) == 0:
        logging.warning("[skip] %s: preds shape %s has no column %d", npz, preds.shape, col)
        return None

    logging.info(
        "%s: %d rows (%d subjects) from %s",
        Path(run_dir).name,
        len(preds),
        int(np.unique(ep["subjs"]).size),
        npz.name,
    )
    return {
        "uids": np.asarray(ep["uids"], dtype=np.int64),
        "subjs": np.asarray(ep["subjs"], dtype=np.int64),
        "abs_err": np.abs(preds[:, col] - targets[:, col]),
        "target": targets[:, col],
    }


def collect_ft_runs(root_dir: Path, channel: str = "sbp") -> dict[tuple[str, str], dict]:
    """{(dataset, method): row_errors} for every run under root_dir.

    Layout assumed: <root_dir>/<dataset>/<method>/
    """
    runs = {}
    for d in sorted(p for p in Path(root_dir).rglob("*") if p.is_dir()):
        rows = _row_errors(d, channel=channel)
        if rows is not None:
            runs[(d.parent.name, d.name)] = rows
    return runs


# ─────────────────────────────────────────────────────────────────────────────
# Pairing + bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def _paired_delta_rows(method: dict, ref: dict, *, tag: str = ""):
    """Per-row paired difference in |error|.

    Returns a dict with the paired differences `d`, the subject id of each
    paired row, the row counts, and the row-pooled MAE of each run computed on
    exactly the shared rows (so that mean(d) == mae_method - mae_ref by
    construction). Rows are matched on uid; if uids are not unique in either run
    they cannot identify a segment, so the runs are aligned positionally
    instead — only allowed when the row counts match.
    """

    def _empty(n_unmatched=0):
        return {
            "d": np.array([]),
            "subjs": np.array([]),
            "n_rows": 0,
            "n_unmatched": int(n_unmatched),
            "mae_method": float("nan"),
            "mae_ref": float("nan"),
        }

    mu, ru = method["uids"], ref["uids"]
    uniq_ok = (np.unique(mu).size == mu.size) and (np.unique(ru).size == ru.size)

    if uniq_ok:
        shared = np.intersect1d(mu, ru)
        if shared.size == 0:
            return _empty(mu.size + ru.size)
        om, orr = np.argsort(mu), np.argsort(ru)
        im = om[np.searchsorted(mu[om], shared)]
        ir = orr[np.searchsorted(ru[orr], shared)]
        n_unmatched = int(np.setxor1d(mu, ru).size)
    else:
        if mu.size != ru.size:
            logging.warning(
                "[skip] %s: duplicate uids and unequal row counts " "(%d vs %d); cannot pair rows",
                tag,
                mu.size,
                ru.size,
            )
            return _empty(abs(mu.size - ru.size))
        logging.warning("%s: uids are not unique; falling back to positional " "row alignment", tag)
        im = ir = np.arange(mu.size)
        n_unmatched = 0

    # The paired difference is only meaningful if both runs scored the same
    # segment, so the targets must agree.
    if not np.allclose(method["target"][im], ref["target"][ir], atol=1e-3, rtol=0):
        n_bad = int(np.sum(~np.isclose(method["target"][im], ref["target"][ir], atol=1e-3, rtol=0)))
        logging.warning(
            "%s: %d/%d matched rows have differing targets — the "
            "runs may not share an evaluation set",
            tag,
            n_bad,
            im.size,
        )

    e_m, e_r = method["abs_err"][im], ref["abs_err"][ir]
    return {
        "d": e_m - e_r,
        "subjs": method["subjs"][im],
        "n_rows": int(e_m.size),
        "n_unmatched": int(n_unmatched),
        "mae_method": float(e_m.mean()),
        "mae_ref": float(e_r.mean()),
    }


def _boot_mean_ci(d, subjs, *, n_boot=2000, rng=None, resample="subject", alpha=0.05):
    """Percentile CI of the pooled row mean.

    resample="subject": cluster bootstrap — resample subjects with replacement
                        and keep all of their rows. Respects the within-subject
                        correlation of segment errors.
    resample="row":     plain iid row bootstrap.
    """
    rng = rng or np.random.default_rng(0)
    if d.size < 2:
        return float("nan"), float("nan")

    if resample == "subject" and subjs is not None and subjs.size == d.size:
        uniq, inv = np.unique(subjs, return_inverse=True)
        if uniq.size < 2:
            resample = "row"
        else:
            # Re-pooling the rows of a resampled set of subjects is exactly the
            # ratio of their summed differences to their summed row counts, so
            # the per-subject sums are all that need resampling — no need to
            # materialise the row indices of each draw.
            sums = np.bincount(inv, weights=d, minlength=uniq.size)
            counts = np.bincount(inv, minlength=uniq.size).astype(np.float64)
            pick = rng.integers(0, uniq.size, size=(n_boot, uniq.size))
            boots = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
            return (
                float(np.percentile(boots, 100 * alpha / 2)),
                float(np.percentile(boots, 100 * (1 - alpha / 2))),
            )

    # Row bootstrap in chunks of 64 draws (same random stream as one draw at a
    # time; an (n_boot, n_rows) matrix is gigabytes once n_rows reaches ~10^5).
    n = d.size
    boots = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 64):
        idx = rng.integers(0, n, size=(min(64, n_boot - s), n))
        boots[s : s + len(idx)] = d[idx].mean(axis=1)
    return (
        float(np.percentile(boots, 100 * alpha / 2)),
        float(np.percentile(boots, 100 * (1 - alpha / 2))),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_ft_deltas(
    root_dir,
    out_dir,
    name=None,
    reference="zeroshot",
    channel="sbp",
    n_boot=2000,
    seed=42,
    methods=None,
    skip_ft_modes=(),
    ci_resample="subject",
    theme=None,
    whisker_pct=(5, 95),
    plots=True,
    png=False,
):
    """Boxplot of the paired per-row |error| differences vs `reference`.

    One box per (method, dataset); negative values favour the method. The box
    summarises the segment-level distribution, the diamond the pooled mean with
    its bootstrap CI (see `ci_resample`).

    methods:       explicit whitelist, in plot order. None = all found.
    skip_ft_modes: method names to exclude. Applied after `methods`, so it
                   also drops entries from an explicit whitelist.
    whisker_pct:   whisker percentiles. Row-level error differences are heavy
                   tailed, so 5/95 is more informative than 1.5×IQR.
    plots:         False computes the records and writes the JSON without
                   rendering either figure. The numbers are identical — the
                   bootstrap draws do not depend on the drawing.
    Returns the record list, or None if nothing could be compared.
    """
    del name  # accepted for signature symmetry with the other plot_* entry points
    out_dir = Path(out_dir)
    palette = _init_style(theme)

    runs = collect_ft_runs(root_dir, channel=channel)
    if not runs:
        logging.warning("no runs with test predictions under %s", root_dir)
        return None

    # A bare string would iterate into characters, so wrap it.
    skip = {skip_ft_modes} if isinstance(skip_ft_modes, str) else set(skip_ft_modes)
    if reference in skip:
        logging.warning("reference %r is also in skip_ft_modes; kept as reference", reference)
    datasets = sorted({ds for ds, _ in runs})
    available = sorted({m for _, m in runs if m != reference})
    methods = [m for m in (methods or available) if m in available and m not in skip]
    dropped = sorted(skip & set(available))
    if dropped:
        logging.info("skipping ft modes: %s", ", ".join(dropped))
    unknown = sorted(skip - set(available) - {reference})
    if unknown:
        logging.warning(
            "skip_ft_modes entries not found under %s: %s", root_dir, ", ".join(unknown)
        )
    if not methods:
        logging.warning(
            "no non-reference methods (reference=%r, skipped=%s, found=%s)",
            reference,
            sorted(skip),
            sorted({m for _, m in runs}),
        )
        return None

    rng = np.random.default_rng(seed)
    width, gap = 0.34, 0.10
    colors = _nominal_colors(len(datasets))
    records = []

    fig = ax = None
    if plots:
        fig, ax = plt.subplots(figsize=(max(1.35 * len(methods) + 2.0, FIGSIZE_BARS[0]), 3.2))
    for j, ds in enumerate(datasets):
        ref = runs.get((ds, reference))
        if ref is None:
            logging.warning("%s: no reference run %r; skipped", ds, reference)
            continue
        offset = (j - (len(datasets) - 1) / 2) * (width + gap)

        for i, m in enumerate(methods):
            cur = runs.get((ds, m))
            if cur is None:
                continue
            tag = f"{ds}/{m} vs {reference}"
            pair = _paired_delta_rows(cur, ref, tag=tag)
            d, subjs = pair["d"], pair["subjs"]
            if d.size == 0:
                logging.warning("%s: no shared rows", tag)
                continue
            if pair["n_unmatched"]:
                # Expected against a zeroshot reference: it is scored on the
                # whole cohort while the fine-tuned run sees only the held-out
                # split, so most reference rows have no partner.
                logging.info("%s: %d rows unmatched, dropped", tag, pair["n_unmatched"])

            lo, hi = _boot_mean_ci(d, subjs, n_boot=n_boot, rng=rng, resample=ci_resample)
            mean_d = float(d.mean())
            x = i + offset

            if plots:
                bp = ax.boxplot(
                    [d],
                    positions=[x],
                    widths=width,
                    patch_artist=True,
                    showfliers=False,
                    whis=list(whisker_pct),
                    medianprops=dict(color=palette["fg"], lw=_lw("reference")),
                    whiskerprops=dict(color=palette["fg"], lw=_lw("ci_edge")),
                    capprops=dict(color=palette["fg"], lw=_lw("ci_edge")),
                    boxprops=dict(edgecolor=palette["fg"], lw=_lw("ci_edge")),
                )
                bp["boxes"][0].set_facecolor(colors[j % len(colors)])
                bp["boxes"][0].set_alpha(0.65)
                ax.errorbar(
                    x,
                    mean_d,
                    yerr=[[mean_d - lo], [hi - mean_d]],
                    fmt="D",
                    ms=4,
                    color=palette["fg"],
                    capsize=2.5,
                    lw=_lw("reference"),
                    zorder=4,
                )

            records.append(
                {
                    "dataset": ds,
                    "method": m,
                    "reference": reference,
                    "channel": channel,
                    "pooling": "row",
                    "ci_resample": ci_resample,
                    "n_rows": pair["n_rows"],
                    "n_subjects": int(np.unique(subjs).size),
                    "n_unmatched_rows": pair["n_unmatched"],
                    # Row-pooled MAE over the shared rows; by construction
                    # mean_delta == mae_method - mae_reference.
                    "mae_method": pair["mae_method"],
                    "mae_reference": pair["mae_ref"],
                    "mean_delta": mean_d,
                    "median_delta": float(np.median(d)),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "frac_rows_improved": float(np.mean(d < 0)),
                    "beats_ref": bool(hi < 0),
                }
            )

    if not records:
        if plots:
            plt.close(fig)
        logging.warning("nothing comparable against %r", reference)
        return None

    stem = f"ft_delta_mae_{channel}_vs_{reference}_perrow"

    if plots:
        ch_lbl = _CH_LABEL.get(channel, channel.upper())
        ax.axhline(
            0,
            color=palette.get("muted", palette["control"]),
            lw=_lw("reference"),
            ls="--",
            zorder=1,
        )
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, ha="right")
        ax.set_ylabel(f"per-segment $\\Delta$|error| vs {reference}\n" f"{ch_lbl} (mmHg)")

        handles = [
            Line2D(
                [0],
                [0],
                marker="s",
                ls="",
                markersize=8,
                markerfacecolor=colors[j % len(colors)],
                markeredgecolor=palette["fg"],
                label=_DS_LABEL.get(ds, ds),
            )
            for j, ds in enumerate(datasets)
        ]
        ci_lbl = (
            "mean, 95% CI (subject bootstrap)"
            if ci_resample == "subject"
            else "mean, 95% CI (row bootstrap)"
        )
        handles += [
            Line2D(
                [0], [0], color=palette["fg"], lw=_lw("reference"), label="median across segments"
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                ls="-",
                color=palette["fg"],
                ms=4,
                lw=_lw("reference"),
                label=ci_lbl,
            ),
            Line2D(
                [0],
                [0],
                color=palette["fg"],
                lw=_lw("ci_edge"),
                label=f"whiskers: {whisker_pct[0]}–{whisker_pct[1]}th pct",
            ),
        ]
        _legend_right(ax, handles)

        _save_fig(fig, out_dir, stem, png=png)

        # The box plot is at the scale of the segment errors; the effect itself
        # is one to two orders of magnitude smaller, so it gets its own figure.
        plot_ft_mean_ci(
            records,
            out_dir,
            reference=reference,
            channel=channel,
            methods=methods,
            theme=theme,
            png=png,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return records


def plot_ft_mean_ci(
    records, out_dir, *, reference="zeroshot", channel="sbp", methods=None, theme=None, png=False
):
    """Companion figure at the scale of the effect.

    The row-level box plot spans the whole segment-error distribution (tens of
    mmHg), which is one to two orders of magnitude wider than the pooled effect
    it is meant to show, so the mean and its CI are invisible there. This figure
    plots only the pooled mean difference and its bootstrap CI, autoscaled.
    """
    if not records:
        return None
    out_dir = Path(out_dir)
    palette = _init_style(theme)

    datasets = sorted({r["dataset"] for r in records})
    order = methods or sorted({r["method"] for r in records})
    colors = _nominal_colors(len(datasets))
    gap = 0.16

    fig, ax = plt.subplots(figsize=(max(1.35 * len(order) + 2.0, FIGSIZE_BARS[0]), 2.8))
    for j, ds in enumerate(datasets):
        offset = (j - (len(datasets) - 1) / 2) * gap
        for i, m in enumerate(order):
            rec = next((r for r in records if r["dataset"] == ds and r["method"] == m), None)
            if rec is None:
                continue
            lo, hi = rec["ci_lo"], rec["ci_hi"]
            mean_d = rec["mean_delta"]
            yerr = [[mean_d - lo], [hi - mean_d]] if np.isfinite(lo) and np.isfinite(hi) else None
            ax.errorbar(
                i + offset,
                mean_d,
                yerr=yerr,
                fmt="o",
                ms=5,
                color=colors[j % len(colors)],
                markeredgecolor=palette["fg"],
                markeredgewidth=_lw("ci_edge"),
                ecolor=colors[j % len(colors)],
                capsize=3,
                lw=_lw("reference"),
                zorder=3,
            )

    ch_lbl = _CH_LABEL.get(channel, channel.upper())
    ax.axhline(
        0, color=palette.get("muted", palette["control"]), lw=_lw("reference"), ls="--", zorder=1
    )
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel(f"pooled MAE difference vs {reference}\n{ch_lbl} (mmHg)")

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            ls="",
            ms=6,
            markerfacecolor=colors[j % len(colors)],
            markeredgecolor=palette["fg"],
            label=_DS_LABEL.get(ds, ds),
        )
        for j, ds in enumerate(datasets)
    ]
    handles.append(Line2D([0], [0], color=palette["fg"], lw=_lw("reference"), label="95% CI"))
    _legend_right(ax, handles)

    stem = f"ft_delta_mae_{channel}_vs_{reference}_perrow_meanci"
    _save_fig(fig, out_dir, stem, png=png)
    return stem


# ─────────────────────────────────────────────────────────────────────────────
# Absolute stats read back from summary.json
# ─────────────────────────────────────────────────────────────────────────────
def _load_absolute_stats(base_dir, dataset, method, channel):
    """Return me/sd/ccc/cp5/cp10/cp15/skill_train from summary.json.

    RCE's summary carries only mae/me/sd/rmse per channel, so CCC and
    CP5/10/15 always come from the npz. 'skill_train' is the test-anchored skill_0
    from test_predictions.npz; without that file it is None → rendered as '---'.
    """
    run_dir = Path(base_dir) / dataset / method
    sp = run_dir / "summary.json"
    empty = {k: None for k in ("me", "sd", "ccc", "cp5", "cp10", "cp15", "skill_train")}
    if not sp.is_file():
        return empty
    try:
        with open(sp, encoding="utf-8") as f:
            summary = json.load(f)
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as e:
        logging.warning("failed to load %s: %s", sp, e)
        return empty

    stratum_root = None
    for candidate in ("pooled_test", "zeroshot", "postft"):
        if candidate in summary and isinstance(summary[candidate], dict):
            stratum_root = summary[candidate]
            break
    if stratum_root is None:
        return empty

    inner = stratum_root.get("all", stratum_root)
    ch_stats = inner.get(channel, {})
    me = ch_stats.get("me")
    sd = ch_stats.get("sd")

    fb = _test_metrics_from_npz(base_dir, dataset, method, channel)
    return {"me": me, "sd": sd, **fb}


def _test_metrics_from_npz(base_dir, dataset, method, channel):
    """Returns CP5/10/15, CCC and skill_0 from test_predictions.npz.

    RCE's summary.json has none of them. skill_0 is against the zero predictor ON THE SAME
    TEST ROWS (it used to divide by the train zero-predictor MAE). All
    values None if not derivable.
    """
    npz_path = Path(base_dir) / dataset / method / "test_predictions.npz"
    empty = {"cp5": None, "cp10": None, "cp15": None, "ccc": None, "skill_train": None}
    if not npz_path.is_file():
        return empty
    try:
        d = np.load(npz_path, allow_pickle=False)
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as e:
        logging.warning("failed to load %s: %s", npz_path, e)
        return empty
    if "preds" not in d.files or "targets" not in d.files:
        return empty
    col = _CH_COL[channel]
    p = np.asarray(d["preds"][:, col], dtype=np.float64)
    t = np.asarray(d["targets"][:, col], dtype=np.float64)
    err = np.abs(p - t)
    return {
        **{f"cp{k}": float(np.mean(err <= k)) for k in CP_THRESHOLDS},
        "ccc": _ccc(p, t),
        # key kept for the LaTeX writer; the value is the test-anchored skill_0
        "skill_train": _skill(float(err.mean()), float(np.mean(np.abs(t)))),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cell formatters ("--" for a missing value, as report_after_run's tables)
# ─────────────────────────────────────────────────────────────────────────────
def _missing(v):
    return v is None or not np.isfinite(v)


def _fmt_pm(me, sd):
    return "--" if _missing(me) or _missing(sd) else _fmt_me_sd(me, sd)


def _fmt_ccc(ccc):
    return "--" if _missing(ccc) else f"{ccc:+.2f}"


def _fmt_cp(cp5, cp10, cp15):
    if any(_missing(v) for v in (cp5, cp10, cp15)):
        return "--"
    return f"{100 * cp5:.0f} / {100 * cp10:.0f} / {100 * cp15:.0f}"


def _fmt_skill(sk):
    return "--" if _missing(sk) else f"{sk:+.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX
# ─────────────────────────────────────────────────────────────────────────────
def write_ft_delta_latex(
    records,
    out_path,
    reference="zeroshot",
    channel="sbp",
    base_dir=None,
    n_boot=2000,
    caption=None,
    label=None,
):
    """Writes the LaTeX table of paired per-row |error| differences.

    The absolute-stat columns (ME ± SD, CCC, CP5/10/15, Skill_0) are read from summary.json.

    Args:
        records: Paired-comparison records (one dict per dataset/method row).
        out_path: Destination .tex file; parent directories are created.
        reference: Name of the reference run the differences are taken against.
        channel: 'sbp' or 'dbp'.
        base_dir: Root under which <dataset>/<method>/summary.json lives. If None, the
            summary lookup is skipped and those columns render as '---' for every row.
        n_boot: Number of bootstrap resamples quoted in the caption.
        caption: Table caption; None builds the default one.
        label: LaTeX label; None builds tab:ft_delta_row:<channel>:<reference>.
    """
    if not records:
        logging.warning("no records; skipping %s", out_path)
        return

    ch = _CH_TEX.get(channel, channel.upper())
    label = label or f"tab:ft_delta_row:{channel}:{reference}"
    resample = records[0].get("ci_resample", "subject")

    def esc(s):
        return str(s).replace("_", r"\_")

    if caption is None:
        ci_txt = (
            "a percentile bootstrap 95\\,\\% CI of that mean obtained by "
            f"resampling subjects (${n_boot}$ resamples), which accounts "
            "for the correlation between segments of the same subject"
            if resample == "subject"
            else "a percentile bootstrap 95\\,\\% CI of that mean over "
            f"segments (${n_boot}$ resamples)"
        )
        caption = (
            f"Paired per-segment change in {ch} prediction error relative to "
            f"\\texttt{{{esc(reference)}}}. For every segment evaluated by both "
            f"runs the tabulated $\\Delta$ quantity is $|e_{{\\mathrm{{method}}}}| - "
            f"|e_{{\\mathrm{{ref}}}}|$, so negative values indicate the method "
            f"outperforms the reference. Statistics are pooled over segments, "
            f"not averaged per subject, so subjects contribute in proportion to "
            f"their number of segments. Columns give the mean and median of the "
            f"per-segment differences, the row-pooled MAE of each run on the "
            f"shared segments (so that the mean column is exactly their "
            f"difference), {ci_txt}, and the share of segments the "
            f"method improves. ME$\\,\\pm\\,$SD, CCC (Lin's concordance), and "
            f"Skill$_0$ = 1 $-$ MAE$_{{\\text{{method}}}}$/MAE$_{{\\text{{zero}}}}$; "
            f"MAE$_{{\\text{{zero}}}} = $ mean$(|\\Delta \\text{{BP}}|)$ computed on "
            f"the \\emph{{training}} targets (\\texttt{{train\\_baselines}} in each "
            f"run's \\texttt{{summary.json}}). "
            f"Skill $> 0$ means the model beats the constant-zero baseline. "
            f"Runs without train baselines show '---'. "
            f"CP$_{{5/10/15}}$ (cumulative \\% of segments with "
            f"$|{{\\rm err}}|\\leq 5/10/15$\\,mmHg) are absolute for every row, "
            f"computed from each run's \\texttt{{test\\_predictions.npz}} — not "
            f"paired against the reference. $N_{{\\mathrm{{seg}}}}$ and "
            f"$N_{{\\mathrm{{subj}}}}$ count the segments and subjects shared "
            f"by both runs; segments absent from either run are excluded. Rows "
            f"marked \\ding{{51}} have a CI entirely below zero. All values in "
            f"mmHg unless noted."
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrrrcrccccl}",
        r"\toprule",
        (
            r"Dataset & Method & $N_\text{seg}$ & $N_\text{subj}$ "
            r"& MAE$_\text{ref}$ & MAE$_\text{method}$ "
            r"& Mean $\Delta$ & Median $\Delta$ & 95\,\% CI "
            r"& Improved (\%) & ME $\pm$ SD & CCC & CP5/10/15 "
            r"& Skill$_0$ & Better \\"
        ),
        r"\midrule",
    ]

    prev_ds = None
    for r in sorted(records, key=lambda r: (r["dataset"], r["mean_delta"])):
        if prev_ds is not None and r["dataset"] != prev_ds:
            lines.append(r"\midrule")
        prev_ds = r["dataset"]

        # Load absolute stats from the method's summary.json.
        if base_dir is not None:
            stats = _load_absolute_stats(base_dir, r["dataset"], r["method"], channel)
        else:
            stats = {k: None for k in ("me", "sd", "ccc", "cp5", "cp10", "cp15", "skill_train")}

        lines.append(
            " & ".join(
                [
                    esc(r["dataset"]),
                    r"\texttt{" + esc(r["method"]) + "}",
                    f"{r['n_rows']:,}".replace(",", r"\,"),
                    str(r["n_subjects"]),
                    f"{r.get('mae_reference', float('nan')):.2f}",
                    f"{r.get('mae_method', float('nan')):.2f}",
                    f"{r['mean_delta']:+.2f}",
                    f"{r['median_delta']:+.2f}",
                    f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]",
                    f"{100 * r['frac_rows_improved']:.0f}",
                    _fmt_pm(stats["me"], stats["sd"]),
                    _fmt_ccc(stats["ccc"]),
                    _fmt_cp(stats["cp5"], stats["cp10"], stats["cp15"]),
                    _fmt_skill(stats["skill_train"]),
                    r"\ding{51}" if r["beats_ref"] else r"\ding{55}",
                ]
            )
            + r" \\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table*}",
    ]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info("wrote %s", out_path)


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "base_dir",
        type=Path,
        help="A b_transfer directory holding <dataset>/<ft_mode>/ " "run directories.",
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Override the output directory. Default: "
        "<exp>/plots/<path relative to exp>, as in "
        "report_after_run.py.",
    )
    ap.add_argument(
        "--channel",
        default="sbp",
        choices=["sbp", "dbp"],
        help="Which channel to compare. Note summary.json keys "
        "these short while the npz target_cols spell them "
        "delta_sbp / delta_dbp.",
    )
    ap.add_argument(
        "--references",
        nargs="+",
        default=["zeroshot", "full"],
        help="Fine-tuning modes to use as the comparison "
        "reference. One figure pair and one table each.",
    )
    ap.add_argument(
        "--skip_ft_modes",
        nargs="*",
        default=[],
        help="Modes excluded as METHODS. A mode named in "
        "--references is still kept as that reference. "
        "Empty by default so zeroshot appears as a compared "
        "method whenever it is not itself the reference — "
        "which is how far a fine-tuned reference has moved "
        "from the un-adapted model.",
    )
    ap.add_argument(
        "--ci_resample",
        default="subject",
        choices=["subject", "row"],
        help="Bootstrap unit for the CI of the pooled mean. "
        "'subject' respects within-subject correlation.",
    )
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--theme", default=FIGURE_THEME, choices=["white", "dark"], help="figure_config theme."
    )
    ap.add_argument(
        "--png", action="store_true", help="Also emit PNG previews. PDF is always written."
    )
    ap.add_argument(
        "--no_plots",
        action="store_true",
        help="Skip both figures. The .tex tables and the .json "
        "records are written either way, with identical "
        "numbers.",
    )
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    base = args.base_dir
    out_dir = args.out_dir or default_out_dir(base)

    for reference in args.references:
        records = plot_ft_deltas(
            base,
            out_dir,
            reference=reference,
            channel=args.channel,
            skip_ft_modes=tuple(args.skip_ft_modes),
            ci_resample=args.ci_resample,
            n_boot=args.n_boot,
            seed=args.seed,
            theme=args.theme,
            plots=not args.no_plots,
            png=args.png,
        )
        if records:
            write_ft_delta_latex(
                records,
                out_dir / f"ft_delta_mae_{args.channel}_ref_{reference}_perrow.tex",
                reference=reference,
                channel=args.channel,
                base_dir=base,
                n_boot=args.n_boot,
            )


if __name__ == "__main__":
    main()
