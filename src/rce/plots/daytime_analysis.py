"""MAE by time of day for an aurora_amb run.

Aurora anonymises the DATE (everything is stamped 2018-01-01/02) but keeps the
clock time: measurements_{auscultatory,oscillometric}.tsv carry a `date_time`
per measurement, keyed by `waveform_file_path`. Only aurora_amb spans all 24 h
-- aurora_lab is the clinic visit and covers 07:00-16:59 only, so it is not
accepted here.

Store row -> source .tsv is the index array, not the metadata (metadata has no
time column):

    template run   index_with_id.npy  col 0 = uid, col 2 = subject, col 4 = segment
    10 s run       index.npy          row  = uid, col 1 = subject, col 3 = segment

(subject, segment) -> filename is rebuilt from preprocess_aurora.py's walk:
subject_id is first-appearance order over the globally sorted os.walk of both
measurement roots, segment_id is that pid's rank in the same sorted list. The
counter is incremented BEFORE the corrupt/too-short `continue`, so a skipped
file still consumes its index and the rank is the raw file rank. Verified on
load: reconstructed setting_id and sbp/dbp must match the store exactly.

Targets come from the npz, never from store metadata -- dataset_new.py rewrites
delta_sbp/delta_dbp in memory against the SELECTED baseline template.

Usage
-----
    python -m plots.daytime_analysis <run_dir> [-o OUTDIR] [--modes full lp zeroshot]
                            [--layout full|side|stack]   (side/stack drop the rows histogram)

`run_dir` is the b_transfer/aurora_amb directory or one of its mode dirs.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from rce.plots.figure_config import EXPORT_MODES, apply_style, save

# figure_config ships journal (pdf+svg), poster and slide. A paper figure that
# goes straight into \includegraphics wants the pdf alone.
EXPORT_MODES.setdefault("pdf", {"formats": ("pdf",), "dpi": 300})

AURORA_ROOT = "data/Aurora_BP"
TPL_STORE = "data/ppg_3peak_segments/aurora_amb/balanced_delta_sbp_per_subj"
WIN_STORE = "data/ppg_10sec_segments/aurora_amb/segments_znorm_subj_3peak_matched"
CHANNELS = (("SBP", "delta_sbp", 0), ("DBP", "delta_dbp", 1))
DAY_WINDOW = (8, 20)  # hours counted as day; outside it is night


# --------------------------------------------------------------------------- #
# 1. (subject, segment) -> source file -> date_time
# --------------------------------------------------------------------------- #
def aurora_file_map(root=AURORA_ROOT):
    """Map (subject, segment) of the Aurora store back to the measurement .tsv files.

    Returns (subject_map, setting_map, rows) rebuilt from preprocess_aurora.py's walk order.
    """
    tsv = []
    for sub in ("measurements_oscillometric", "measurements_auscultatory"):
        for r, _, files in os.walk(os.path.join(root, sub)):
            tsv += [os.path.join(r, f) for f in files if f.endswith(".tsv")]
    tsv.sort()

    subject_map, seg_counter, setting_map, rows = {}, collections.defaultdict(int), {}, []
    for path in tsv:
        fn = os.path.basename(path)
        pid, _, measurement = fn.split(".", 2)
        measurement = measurement[: -len(".tsv")]
        subject_map.setdefault(pid, len(subject_map))
        seg = seg_counter[pid]
        seg_counter[pid] += 1
        setting = re.sub(r"_\d+$", "", measurement)
        setting_map.setdefault(setting, len(setting_map))
        rows.append((subject_map[pid], seg, setting_map[setting], pid, fn))

    fm = pd.DataFrame(rows, columns=["subject", "segment", "setting_id", "pid", "file"])
    meas = pd.concat(
        [
            pd.read_csv(f"{root}/measurements_{k}.tsv", sep="\t")
            for k in ("auscultatory", "oscillometric")
        ],
        ignore_index=True,
    )
    meas = meas[meas.waveforms_generated == 1].copy()
    meas["file"] = meas.waveform_file_path.str.rsplit("/", n=1).str[-1]
    fm = fm.merge(meas[["file", "date_time", "sbp", "dbp"]], on="file", how="left")
    fm["date_time"] = pd.to_datetime(fm["date_time"])
    return fm, setting_map


def _check(store_settings, store_sbp, store_dbp, joined, setting_map, what):
    """The reconstruction is only trustworthy if it reproduces the store."""
    ref = joblib.load(Path(TPL_STORE).parent / "id_maps.joblib").get("measure_setting_map")
    if ref is not None and ref != setting_map:
        raise RuntimeError("rebuilt measure_setting_map differs from the store's")
    if joined.date_time.isna().any():
        raise RuntimeError(
            f"{what}: {int(joined.date_time.isna().sum())} rows " f"have no source measurement"
        )
    if not (joined.setting_id_raw.to_numpy() == store_settings).all():
        raise RuntimeError(f"{what}: setting_id mismatch -- the walk order is wrong")
    for name, store, raw in (
        ("sbp", store_sbp, joined.sbp.to_numpy()),
        ("dbp", store_dbp, joined.dbp.to_numpy()),
    ):
        bad = ~(np.isclose(store, raw) | (np.isnan(store) & np.isnan(raw)))
        if bad.any():
            raise RuntimeError(f"{what}: {int(bad.sum())} {name} mismatches")


def win_store_of(run_dir, cohort="aurora_amb"):
    """The 10 s store the run actually read, from its own log.

    In the 10 s branch a uid IS a row index into that store, so reading the
    wrong one puts every uid on the wrong window (or, as with the excl15th
    stores, past the end of the array). RCE logs the store it opened as
    '[10s] <path>: ppg=...'; fall back to WIN_STORE for runs predating it.
    """
    for d in (Path(run_dir), *list(Path(run_dir).resolve().parents)[:4]):
        log = d / "run.log"
        if not log.exists():
            continue
        m = re.findall(r"\[10s\] (\S+?): ppg=", log.read_text(errors="ignore"))
        # A run's later transfers (e.g. c_transfer to another cohort) append their own
        # store to the same run.log, so take the last store OF THIS COHORT; only when
        # none names it fall back to the last store logged (the old behaviour).
        mine = [x for x in m if cohort and cohort in x]
        if mine or m:
            return (mine or m)[-1]
    return WIN_STORE


def uid_time_table(uids, fm, setting_map, win_store=None):
    """Returns a uid -> date_time table and the detected store kind ('template' or '10s')."""
    win_store = win_store or WIN_STORE
    tpl_idx = np.load(f"{TPL_STORE}/downsampled_50_template_index_with_id.npy")
    if np.isin(uids, tpl_idx[:, 0]).all():
        md = np.load(f"{TPL_STORE}/downsampled_50_metadata_with_id.npy")
        kind = "template"
        tbl = pd.DataFrame(
            {
                "uid": tpl_idx[:, 0],
                "subject": tpl_idx[:, 2],
                "segment": tpl_idx[:, 4],
                "setting_id": tpl_idx[:, 6],
                "sbp_store": md[:, 8],
                "dbp_store": md[:, 9],
            }
        )
    else:
        win_idx = np.load(f"{win_store}/index.npy")
        md = np.load(f"{win_store}/metadata.npy")
        if uids.max() >= len(win_idx):
            raise RuntimeError(
                f"uid {uids.max()} is past the end of "
                f"{win_store} ({len(win_idx)} windows). Either "
                f"this is not an aurora_amb run, or the run read "
                f"a different 10 s store -- pass --win_store."
            )
        kind = "10s"
        tbl = pd.DataFrame(
            {
                "uid": np.arange(len(win_idx)),
                "subject": win_idx[:, 1],
                "segment": win_idx[:, 3],
                "setting_id": win_idx[:, 5],
                "sbp_store": md[:, 7],
                "dbp_store": md[:, 8],
            }
        )

    j = tbl.merge(
        fm[["subject", "segment", "setting_id", "pid", "file", "date_time", "sbp", "dbp"]],
        on=["subject", "segment"],
        how="left",
        suffixes=("_store", "_raw"),
        validate="many_to_one",
    )
    _check(
        j.setting_id_store.to_numpy(),
        j.sbp_store.to_numpy(),
        j.dbp_store.to_numpy(),
        j,
        setting_map,
        f"aurora_amb {kind} store",
    )
    return j[["uid", "subject", "pid", "file", "date_time"]], kind


# --------------------------------------------------------------------------- #
# 2. predictions + baselines
# --------------------------------------------------------------------------- #
def load_rows(npz_path, fm, setting_map, win_store=None):
    """Row table (uid, hour, targets, predictions) of one *_predictions.npz, stamped via `fm`."""
    d = np.load(npz_path, allow_pickle=True)
    cols = [str(c) for c in d["target_cols"]]
    if cols != [c for _, c, _ in CHANNELS]:
        raise RuntimeError(
            f"{npz_path}: target_cols={cols}, expected " f"{[c for _, c, _ in CHANNELS]}"
        )
    tt, kind = uid_time_table(d["uids"], fm, setting_map, win_store)

    df = pd.DataFrame({"uid": d["uids"], "subj": d["subjs"]})
    df = df.merge(tt, on="uid", how="left", validate="one_to_one")
    if (df.subj != df.subject).any():
        raise RuntimeError("subject id in the npz disagrees with the store index")
    df["hour"] = df.date_time.dt.hour
    # Baseline VALUES come from train (written into the npz); they are scored
    # here, on the plotted test rows.
    mean, median = d["train_target_mean"], d["train_target_median"]
    for name, _, i in CHANNELS:
        t = d["targets"][:, i].astype(np.float64)
        df[f"true_{name}"] = t
        df[f"ae_{name}"] = np.abs(d["preds"][:, i] - t)
        df[f"ae0_{name}"] = np.abs(t)  # predict no change
        df[f"aemean_{name}"] = np.abs(mean[i] - t)
        df[f"aemedian_{name}"] = np.abs(median[i] - t)
    return df, kind


def is_day(hour):
    """Day is DAY_WINDOW; night is everything outside it."""
    return (hour >= DAY_WINDOW[0]) & (hour < DAY_WINDOW[1])


def hourly(df, n_boot=2000, seed=0):
    """Returns the per-hour MAE table (95% CI over SUBJECTS) and the pooled MAE_0 per period.

    One subject supplies many correlated rows, so a row-level bootstrap would be
    anticonservative. The second value is {(channel, is_day): MAE_0}.

    skill_0 is referenced to a POOLED Delta=0 baseline per period -- MAE_0,day
    over all day rows and MAE_0,night over all night rows -- not to the hour's
    own baseline. With 22-73 rows an hour the per-hour denominator is as noisy
    as the numerator, and dividing by it hides exactly the day/night difference
    in Delta size that the reference is there to express. `skill0_perhour_*`
    keeps the per-hour version in the csv for comparison.
    """
    rng = np.random.default_rng(seed)
    day = is_day(df.hour.to_numpy())
    ref = {}  # (channel, is_day) -> MAE_0
    for ch, _, _ in CHANNELS:
        ae0 = df[f"ae0_{ch}"].to_numpy()
        ref[(ch, True)] = ae0[day].mean()
        ref[(ch, False)] = ae0[~day].mean()

    out = []
    for h in range(24):
        g = df[df.hour == h]
        rec = {
            "hour": h,
            "n": len(g),
            "n_subjects": g.subject.nunique(),
            "period": "day" if is_day(h) else "night",
        }
        for ch, _, _ in CHANNELS:
            rec[f"zero_day_{ch}"] = ref[(ch, True)]
            rec[f"zero_night_{ch}"] = ref[(ch, False)]
        if len(g):
            subs = g.subject.to_numpy()
            uniq = np.unique(subs)
            for ch, _, _ in CHANNELS:
                for key, col in (
                    ("mae", f"ae_{ch}"),
                    ("zero", f"ae0_{ch}"),
                    ("mean", f"aemean_{ch}"),
                    ("median", f"aemedian_{ch}"),
                ):
                    rec[f"{key}_{ch}"] = g[col].mean()
                denom = ref[(ch, is_day(h))]
                rec[f"skill0_{ch}"] = 1 - rec[f"mae_{ch}"] / denom
                rec[f"skill0_perhour_{ch}"] = 1 - rec[f"mae_{ch}"] / rec[f"zero_{ch}"]
                by = {s: g[f"ae_{ch}"].to_numpy()[subs == s] for s in uniq}
                draws = np.array(
                    [
                        np.concatenate([by[s] for s in rng.choice(uniq, len(uniq), True)]).mean()
                        for _ in range(n_boot)
                    ]
                )
                rec[f"lo_{ch}"], rec[f"hi_{ch}"] = np.percentile(draws, [2.5, 97.5])
                rec[f"skill_lo_{ch}"] = 1 - rec[f"hi_{ch}"] / denom
                rec[f"skill_hi_{ch}"] = 1 - rec[f"lo_{ch}"] / denom
        out.append(rec)
    return pd.DataFrame(out), ref


# --------------------------------------------------------------------------- #
# 3. figure
# --------------------------------------------------------------------------- #
def _crescent(n=160, d=0.46, ri=0.93, tilt=-35.0):
    """Crescent outline: unit circle minus a circle offset by `d`, radius `ri`.

    Drawn as a polygon rather than a filled disc under a background-coloured
    disc, so it stays a crescent over the shaded night band and in both themes.
    """
    x0 = (1 + d**2 - ri**2) / (2 * d)
    y0 = np.sqrt(1 - x0**2)
    th = np.arctan2(y0, x0)  # meeting angle, outer circle
    ph = np.arctan2(y0, x0 - d)  # meeting angle, inner circle
    t = np.linspace(th, 2 * np.pi - th, n)  # outer arc, the long way
    outer = np.c_[np.cos(t), np.sin(t)]
    t = np.linspace(2 * np.pi - ph, ph, n)  # inner arc, back again
    inner = np.c_[d + ri * np.cos(t), ri * np.sin(t)]
    xy = np.vstack([outer, inner])
    a = np.deg2rad(tilt)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return xy @ rot.T


def _icon(ax, kind, xfrac, yfrac, colour, size=0.075):
    """Draws a sun or moon glyph at (xfrac, yfrac) in axes fraction.

    The glyph is drawn in a square inset so the circles stay round whatever the panel's aspect
    ratio is.
    """
    ia = ax.inset_axes([xfrac, yfrac, size, size])
    ia.set_aspect("equal", adjustable="box")
    ia.set_xlim(-2.1, 2.1)
    ia.set_ylim(-2.1, 2.1)
    ia.axis("off")
    ia.patch.set_alpha(0.0)
    if kind == "moon":
        ia.add_patch(
            plt.Polygon(
                _crescent() * 1.75, closed=True, facecolor=colour, edgecolor="none", zorder=5
            )
        )
    else:
        ia.add_patch(plt.Circle((0, 0), 1.05, facecolor="none", edgecolor=colour, lw=1.5, zorder=5))
        for a in np.arange(0, 2 * np.pi, np.pi / 4):
            ia.plot(
                [1.45 * np.cos(a), 2.05 * np.cos(a)],
                [1.45 * np.sin(a), 2.05 * np.sin(a)],
                color=colour,
                lw=1.3,
                solid_capstyle="round",
                zorder=5,
            )
    return ia


# Model + the baselines that get a LINE, in draw order. Style carries the
# series, colour carries the channel. The train-mean baseline is still scored
# and written to the csv (`mean_<channel>`); it is just not drawn -- it tracks
# the median closely enough that the two together only thicken the panel.
SERIES = (
    ("mae", "RCE", "-", 2.0, 1.00),
    ("zero", "Δ = 0", ":", 1.1, 0.85),
    ("median", "train median", "-.", 1.0, 0.65),
)


LAYOUTS = ("full", "side", "stack", "side_hist", "mae")


LEGENDS = ("panel", "below")


def figure(
    tbl,
    title,
    outdir,
    name,
    theme="white",
    export="journal",
    layout="full",
    legend="panel",
    into=None,
):
    """Draws the hourly MAE / skill_0 figure in one of several layouts.

    Args:
        tbl: Per-hour table as returned by `hourly`.
        title: Figure suptitle.
        outdir: Output directory passed to `save`.
        name: Output file stem passed to `save`.
        theme: Palette name passed to `apply_style`.
        export: Export mode passed to `save`.
        layout: full = MAE on top, skill_0 and the rows/subjects histogram below (default);
            side = MAE left, skill_0 right, no histogram (one row);
            stack = MAE on top, skill_0 below across the full width, no histogram;
            side_hist = MAE left, the rows/subjects histogram right, no skill_0 (one row);
            mae = the MAE panel alone.
        legend: panel = legends inside the MAE and skill panels, MAE_0 note above skill_0;
            below = one row under the figure: channels, series styles and the MAE_0 day/night
            baselines; no in-panel legends.
        into: A Figure or SubFigure to draw into (e.g. one cell of a grid of these figures).
            Nothing is saved and `into` is returned; outdir/name/export are ignored. Default
            None = a new figure, saved as before.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    if legend not in LEGENDS:
        raise ValueError(f"legend must be one of {LEGENDS}, got {legend!r}")
    palette = apply_style(theme)
    hue = {"SBP": palette["ees"], "DBP": palette["rank"][2]}
    grey = palette["control"]
    h = tbl.hour.to_numpy()

    ax_n = ax_skill = None

    def _new(figsize):
        return into if into is not None else plt.figure(figsize=figsize, layout="constrained")

    if layout == "full":
        fig = _new((9.6, 7.0))
        gs = fig.add_gridspec(2, 2, height_ratios=(1.55, 1.0))
        ax_mae = fig.add_subplot(gs[0, :])
        ax_skill = fig.add_subplot(gs[1, 0], sharex=ax_mae)
        ax_n = fig.add_subplot(gs[1, 1], sharex=ax_mae)
    elif layout == "side":
        fig = _new((9.6, 3.6))
        gs = fig.add_gridspec(1, 2, width_ratios=(1.45, 1.0))
        ax_mae = fig.add_subplot(gs[0, 0])
        ax_skill = fig.add_subplot(gs[0, 1], sharex=ax_mae)
    elif layout == "side_hist":
        fig = _new((9.6, 3.6))
        gs = fig.add_gridspec(1, 2, width_ratios=(1.45, 1.0))
        ax_mae = fig.add_subplot(gs[0, 0])
        ax_n = fig.add_subplot(gs[0, 1], sharex=ax_mae)
    elif layout == "mae":
        fig = _new((9.6, 4.2))
        ax_mae = fig.add_subplot(fig.add_gridspec(1, 1)[0, 0])
    else:
        fig = _new((9.6, 6.0))
        gs = fig.add_gridspec(2, 1, height_ratios=(1.55, 1.0))
        ax_mae = fig.add_subplot(gs[0, 0])
        ax_skill = fig.add_subplot(gs[1, 0], sharex=ax_mae)
    panels = [ax for ax in (ax_mae, ax_skill, ax_n) if ax is not None]

    for ax in panels:
        ax.axvspan(-0.5, DAY_WINDOW[0], color=grey, alpha=0.12, lw=0, zorder=0)
        ax.axvspan(DAY_WINDOW[1], 23.5, color=grey, alpha=0.12, lw=0, zorder=0)

    # ── Δ SBP and Δ DBP in one panel ──────────────────────────────────────
    for ch, _, _ in CHANNELS:
        for key, _, ls, lw, alpha in SERIES:
            ax_mae.plot(
                h,
                tbl[f"{key}_{ch}"],
                color=hue[ch],
                ls=ls,
                lw=lw,
                alpha=alpha,
                zorder=4 if key == "mae" else 3,
            )
        ax_mae.fill_between(
            h, tbl[f"lo_{ch}"], tbl[f"hi_{ch}"], color=hue[ch], alpha=0.15, lw=0, zorder=2
        )
    ax_mae.set_ylabel("Mean Absolute Error (mmHg)")
    lo, hi = ax_mae.get_ylim()
    ax_mae.set_ylim(lo, hi + (0.30 if legend == "panel" else 0.12) * (hi - lo))  # icons (+ legend)

    _icon(ax_mae, "moon", 0.030, 0.845, palette["fg"])
    _icon(ax_mae, "sun", 0.430, 0.845, palette["fg"])

    ch_keys = [plt.Line2D([], [], color=hue[c], lw=2.4, label=f"Δ {c}") for c, _, _ in CHANNELS]
    se_keys = [
        plt.Line2D([], [], color=grey, ls=ls, lw=lw, label=lbl) for _, lbl, ls, lw, _ in SERIES
    ]
    if legend == "panel":
        # one legend, every entry on its own line: channels first, then the series styles
        ax_mae.legend(
            handles=ch_keys + se_keys,
            loc="upper right",
            frameon=False,
            fontsize=8,
            ncol=1,
            handlelength=2.4,
            labelspacing=0.35,
        )

    # ── skill over the pooled Δ = 0 baseline of this hour's period, in % ──
    zero_note = [
        f"MAE$_{{0,\\mathrm{{{per}}}}}$  "
        + "  ".join(f"Δ {ch} {tbl[f'zero_{per}_{ch}'][0]:.1f}" for ch, _, _ in CHANNELS)
        for per in ("night", "day")
    ]
    for ch, _, _ in (CHANNELS if ax_skill is not None else ()):
        ax_skill.plot(h, 100 * tbl[f"skill0_{ch}"], color=hue[ch], lw=2.0, label=f"Δ {ch}")
        ax_skill.fill_between(
            h,
            100 * tbl[f"skill_lo_{ch}"],
            100 * tbl[f"skill_hi_{ch}"],
            color=hue[ch],
            alpha=0.15,
            lw=0,
        )
    if ax_skill is not None:
        ax_skill.axvline(DAY_WINDOW[0], color=grey, lw=0.8, ls=":")
        ax_skill.axvline(DAY_WINDOW[1], color=grey, lw=0.8, ls=":")
        ax_skill.axhline(0, color=grey, lw=1.0)
        ax_skill.set_ylabel("skill$_0$  (%)")
        ax_skill.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    if legend == "panel":
        if ax_skill is not None:
            ax_skill.legend(loc="lower left", frameon=False, fontsize=8)
        note_ax = ax_skill if ax_skill is not None else ax_n
        if note_ax is not None:
            note_ax.set_title("\n".join(zero_note) + "   mmHg", fontsize=7, color=grey, loc="left")
    else:
        # everything in one row under the panels; the baselines ride along as text-only entries
        note = plt.Line2D([], [], ls="none", label="   ·   ".join(zero_note) + " mmHg")
        fig.legend(
            handles=ch_keys + se_keys + [note],
            loc="outside lower center",
            ncol=len(ch_keys) + len(se_keys) + 1,
            frameon=False,
            fontsize=7.5,
            handlelength=2.2,
            columnspacing=1.3,
            handletextpad=0.6,
        )

    if ax_n is not None:
        ax_n.bar(h, tbl["n"], color=grey, alpha=0.45, width=0.8, label="rows")
        # PulseDB gives thousands of rows but ~100 subjects an hour; on one
        # shared axis the subject line flattens onto zero. Split the axis only
        # when the scales really differ, so the aurora panels are unchanged.
        twin = tbl["n"].max() > 20 * max(int(tbl["n_subjects"].max()), 1)
        ax_s = ax_n.twinx() if twin else ax_n
        if twin:
            ax_s.spines["top"].set_visible(False)
            ax_s.set_ylabel("subjects per hour", color=palette["spr"])
            ax_s.tick_params(axis="y", colors=palette["spr"])
        ax_s.plot(
            h, tbl["n_subjects"], color=palette["spr"], lw=1.6, marker="o", ms=3, label="subjects"
        )
        ax_n.set_ylabel("test rows per hour" if twin else "test rows / subjects per hour")
        handles = ax_n.get_legend_handles_labels()[0] + (
            ax_s.get_legend_handles_labels()[0] if twin else []
        )
        if twin:
            ax_n.legend(handles, ["rows", "subjects"], loc="upper left", frameon=False, fontsize=8)
        else:
            ax_n.legend(loc="upper left", frameon=False, fontsize=8)

    # x labels on every bottom-row panel; the MAE panel is bottom-row only when side by side
    one_row = layout in ("side", "side_hist", "mae")
    for ax in panels[1:] + ([ax_mae] if one_row else []):
        ax.set_xlabel("Time of day")
    if not one_row:
        plt.setp(ax_mae.get_xticklabels(), visible=False)
    ax_mae.set_xlim(-0.5, 23.5)
    ax_mae.set_xticks(range(0, 24, 2))
    fig.suptitle(title, fontsize=9)
    if into is not None:
        return into
    return save(fig, name, palette, mode=export, outdir=outdir)


# --------------------------------------------------------------------------- #
def main():
    """CLI: MAE by time of day for the mode dirs under <run_dir> (see module docstring)."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("run_dir", type=Path, help="b_transfer/aurora_amb, or one mode dir under it")
    p.add_argument("-o", "--outdir", type=Path, default=None)
    p.add_argument("--modes", nargs="*", default=["zeroshot", "lp", "full"])
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--theme", default="white", choices=("white", "dark"))
    p.add_argument(
        "--export",
        default="journal",
        choices=sorted(EXPORT_MODES),
        help="journal=pdf+svg, pdf=pdf only, poster, slide",
    )
    p.add_argument(
        "--layout",
        default="full",
        choices=LAYOUTS,
        help="full = MAE + skill_0 + rows/subjects histogram (default); "
        "side = MAE left, skill_0 right, no histogram; "
        "stack = MAE over skill_0, no histogram; "
        "side_hist = MAE left, rows/subjects histogram right; "
        "mae = the MAE panel alone",
    )
    p.add_argument(
        "--legend",
        default="panel",
        choices=LEGENDS,
        help="panel = legends inside the panels (default); "
        "below = one row under the figure incl. the MAE_0 baselines",
    )
    p.add_argument(
        "--stem",
        default=None,
        help="output filename stem. The fine-tuning mode is ALWAYS "
        "appended -- a figure that does not name its mode is "
        "not safe to cite. Default tod_mae_aurora_amb.",
    )
    p.add_argument(
        "--win_store",
        default=None,
        help="10 s window store this run read. Default: the store named "
        "in the run's own run.log, else "
        "aurora_amb/segments_znorm_subj_3peak_matched.",
    )
    a = p.parse_args()

    if "aurora_amb" not in a.run_dir.resolve().parts:
        p.error(
            f"{a.run_dir} is not an aurora_amb run. aurora_lab covers "
            f"07:00-16:59 only (the clinic visit) and has no 24 h curve."
        )

    runs = (
        [(a.run_dir.name, a.run_dir)]
        if (a.run_dir / "test_predictions.npz").exists()
        else [
            (m, a.run_dir / m) for m in a.modes if (a.run_dir / m / "test_predictions.npz").exists()
        ]
    )
    if not runs:
        p.error(f"no test_predictions.npz under {a.run_dir}")

    csv_dir = a.run_dir / "tod"  # tables always live with the run
    outdir = a.outdir or csv_dir
    for d in dict.fromkeys((Path(outdir), csv_dir)):
        d.mkdir(parents=True, exist_ok=True)
    fm, setting_map = aurora_file_map()
    win_store = a.win_store or win_store_of(a.run_dir)
    if win_store != WIN_STORE:
        print(f"[10s store] {win_store}")
    for mode, d in runs:
        df, kind = load_rows(d / "test_predictions.npz", fm, setting_map, win_store)
        tbl, ref = hourly(df, n_boot=a.n_boot)
        stem = f"{a.stem or 'tod_mae_aurora_amb'}_{mode}"
        paths = figure(
            tbl,
            f"aurora_amb · {kind} · fine-tuning: {mode} · "
            f"{len(df)} rows / {df.subject.nunique()} subjects",
            outdir,
            stem,
            theme=a.theme,
            export=a.export,
            layout=a.layout,
            legend=a.legend,
        )
        # The table belongs with the run, not in whatever directory the figure
        # was aimed at (a latex tree wants the pdf alone).
        tbl.to_csv(csv_dir / f"{stem}.csv", index=False)
        day = is_day(df.hour.to_numpy())
        print(f"[{mode}] {kind} | {len(df)} rows, {df.subject.nunique()} subjects")
        for ch, _, _ in CHANNELS:
            row = [f"  Δ {ch}:"]
            for lbl, m in (("night", ~day), ("day", day), ("all", np.ones_like(day))):
                m = m.astype(bool)
                mae = df.loc[m, f"ae_{ch}"].mean()
                base = ref[(ch, lbl == "day")] if lbl != "all" else df[f"ae0_{ch}"].mean()
                row.append(
                    f"{lbl} MAE {mae:5.2f} / MAE_0 {base:5.2f} "
                    f"= skill {100 * (1 - mae / base):+5.1f}%"
                )
            print("  |  ".join(row))
        for pth in paths:
            print("   ", pth)


if __name__ == "__main__":
    main()
