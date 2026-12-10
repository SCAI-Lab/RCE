"""report_runs.py — LaTeX stratified table + Bland-Altman plots for RCE-BP.

Takes run directories DIRECTLY. No tree walking, no nested result structure:

    from report_runs import report_tree, report_run
    report_tree("/path/to/rce_attn_excl_base")   # every run underneath
    report_run("R4_huber_rnc_dist_recon/a_pretraining")  # just one

or from the shell — ONE path, a run or any ancestor of several:

    python report_runs.py /path/to/rce_attn_excl_base
    python report_runs.py R1_huber_only/b_transfer/aurora_lab/full

A run directory must contain `test_predictions.npz` and
`train_predictions.npz`. Both are required — see below.

THE BASELINE IS ALWAYS FROM THE TRAINING PREDICTIONS
----------------------------------------------------
Every skill score here is

    skill_i = 1 - MAE_model(test stratum i) / MAE_zero(TRAIN stratum i)

where MAE_zero(TRAIN stratum i) = mean(|y|) over the TRAINING rows whose
|target| falls in stratum i. The stratification is applied to train and test
independently, then stratum i of one is compared against stratum i of the
other.

This differs from the usual within-test-stratum baseline, and the difference
matters. A zero baseline computed inside test stratum i is bounded by that
stratum's own edges — in the |Δ|<20 bin it is roughly the stratum mean of |y|,
so it moves with the test set and a model can score well on it simply because
the test stratum happens to be narrow. Anchoring to the training distribution
makes the denominator a property of the data the model was fit on, so skill is
comparable across cohorts, folds and runs. It also means skill can be negative
if a test stratum is harder than the matching train stratum, which is
information you want rather than an artifact to hide.

Both the train and the test constant-predictor MAEs are reported per stratum
(`mae_zero_train` and `mae_zero_test`) so the gap is visible.

BLAND-ALTMAN — TWO COLOURINGS, ALWAYS BOTH
------------------------------------------
Model predictions on the TEST set are plotted against the loci of the
constant predictors derived from the TRAINING set: the dashed loci are the
train mean / train median / zero predictors applied to the TEST targets. So
the plotted comparison is always "test predictions vs train-derived baseline",
per the spec.

Every channel gets TWO figures, matching report_after_run.py:

    bland_altman_<channel>_by_target.pdf   points coloured by |reference| stratum
    bland_altman_<channel>_by_pred.pdf     points coloured by |prediction| stratum

and the two use DIFFERENT edges, deliberately:

    target strata   <20, 20-40, 40-60, >60     (same as the tables)
    pred strata     <10, 10-20, 20-40, >40

Predictions are shrunk toward the mean, so reusing the target edges for the
pred colouring puts essentially every point in bin 0 and the figure carries no
information. Colour-by-pred is the one that exposes shortcut collapse: if Δz
has collapsed, the pred strata degenerate to a single band regardless of how
wide the reference strata are.

Tables and skill scores always use the TARGET scheme; the pred scheme is a
plotting device only.

OUTPUT LAYOUT
-------------
Runs always live under an `R<N>_<name>` experiment directory, in one of two
shapes:

    <exp>/a_pretraining
    <exp>/b_transfer/<dataset>/<ft_mode>

Outputs go to `<exp>/plots/<same relative path>`, i.e. `plots` sits beside
`a_pretraining` / `b_transfer` inside the experiment directory:

    R1_huber_only/a_pretraining                  -> R1_huber_only/plots/a_pretraining
    R1_huber_only/b_transfer/aurora_lab/full     -> R1_huber_only/plots/b_transfer/aurora_lab/full

Mirroring the relative path means two runs can never share an output
directory, so there is no collision handling and nothing to configure. Pass
`out_dir` explicitly to override for a single run.

All figures are written as PDF (vector). `--png` additionally emits a raster
preview; PDF is always produced.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# pylint: disable=wrong-import-position  # the backend must be chosen before pyplot loads
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Figure standards (Applied Figure Standards V8 — figure_config.py)
# ─────────────────────────────────────────────────────────────────────────────
# Theme, palette, typography, spines, line weights and export spec all come
# from `figure_config`, exactly as in report_after_run.py, so the RCE
# figures are visually interchangeable with the CNN-BiLSTM ones. If the module
# is not importable the fallbacks keep this runnable with the same colours.
try:  # Applied Figure Standards V8 (vendored copy)
    from rce.plots import figure_config as figstyle
except ImportError:
    figstyle = None

FIGURE_THEME = "white"  # "white" | "dark"
FIGURE_EXPORT_MODE = "report"  # PDF + PNG preview; "journal" = PDF only

# Square BA panels (set_box_aspect(1)); bars keep the single-column measure.
FIGSIZE_SCATTER = (5.0, 5.0)
FIGSIZE_BARS = (5.9, 2.7)

# Stratification of the TARGETS (tables, skill scores, colour-by-target plots).
ABS_TARGET_EDGES = (0, 20, 40, 60)
ABS_TARGET_LABELS = ("<20", "20–40", "40–60", ">60")

# Stratification of the PREDICTIONS (colour-by-pred plots). Model output is
# shrunk toward the mean, so the target edges would put ~everything in bin 0.
ABS_PRED_EDGES = (0, 10, 20, 40)
ABS_PRED_LABELS = ("<10", "10–20", "20–40", ">40")

# Luminance-ordered stratum ramp from figure_config: |Δ| strata are ordered AND
# the extreme strata are sparse, so ink strength (not hue) carries the ordering
# — index 0 = smallest |Δ| = lightest. Live values via _stratum_colors().
# getattr: which figure_config.py is found depends on sys.path (plots/daytime_analysis
# adds the parent of RCE), and an older one lacks the stratum ramp.
STRATUM_COLORS = tuple(
    getattr(figstyle, "STRATUM_COLORS_WHITE", None) or ("#7FC8B4", "#3E9E7A", "#A8761F", "#7E1E1E")
)

# Backwards-compatible aliases (the target scheme is the "default" one).
ABS_EDGES = ABS_TARGET_EDGES
ABS_LABELS = ABS_TARGET_LABELS
ABS_DSBP_EDGES = ABS_TARGET_EDGES
ABS_DSBP_LABELS = ABS_TARGET_LABELS
ABS_DSBP_COLORS = STRATUM_COLORS

CP_THRESHOLDS = (5, 10, 15)

# channel key → (column index, pretty label). Unicode, not LaTeX: these labels
# go into figures, and the .tex tables build their own math-mode labels.
CHANNELS = {
    "delta_sbp": (0, "ΔSBP"),
    "delta_dbp": (1, "ΔDBP"),
    "sbp": (0, "SBP"),
    "dbp": (1, "DBP"),
}

_FALLBACK_C = {
    "ees": "#1478C8",
    "fill": "#C8DFFA",
    "brand": None,
    "spr": "#F77A6C",
    "control": "#1A1A1A",
    "fg": "#000000",
    "bg": "#FFFFFF",
    "rank": ("#2f8f7f", "#8fbc9a", "#d4b25c", "#c25a4a"),
}
_FALLBACK_LW = {"data": 2.0, "ci_edge": 0.6, "spine": 0.8, "reference": 1.0}
_FALLBACK_DENSE = {"s": 3.0, "alpha": 0.35, "edgecolors": "none"}

_STYLE: dict = {}

# Which BA colourings and baseline variants to render. Both colourings always;
# with and without the baseline loci, as in report_after_run.py.
COLOR_BY_MODES = ("target", "pred")

# Path components used to disambiguate colliding slugs, in priority order.
FUSIONS = ("subtract", "attention", "concat")
SOURCES = (
    "all_merged",
    "external",
    "pulseDB",
    "aurora",
    "aurora_amb",
    "aurora_lab",
    "wrist",
    "BP_assessment",
    "ptt_ppg",
)


def _init_style(theme=None):
    """Apply the shared rcParams and return the colour dict `C`."""
    theme = theme or FIGURE_THEME
    _STYLE.clear()
    if figstyle is not None:
        _STYLE.update(figstyle.apply_style(theme))
    else:
        _STYLE.update(_FALLBACK_C)
        matplotlib.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
                "axes.labelsize": 9,
                "xtick.labelsize": 8,
                "ytick.labelsize": 8,
                "legend.fontsize": 9,
                "axes.grid": False,
                "legend.frameon": False,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": _FALLBACK_LW["spine"],
                "lines.linewidth": _FALLBACK_LW["data"],
                "savefig.bbox": "tight",
                "savefig.pad_inches": 0.02,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
    # matplotlib's font subsetter and findfont logger are extremely chatty at
    # INFO, which drowns the report's own output.
    for n in (
        "matplotlib",
        "matplotlib.font_manager",
        "fontTools",
        "fontTools.subset",
        "fontTools.ttLib",
        "PIL",
    ):
        logging.getLogger(n).setLevel(logging.WARNING)
    return _STYLE


def _colors():
    return _STYLE or _init_style()


def _lw(key):
    src = figstyle.LINE_WEIGHTS if figstyle is not None else _FALLBACK_LW
    return float(src[key])


def _dense_markers():
    if figstyle is not None:
        return dict(getattr(figstyle, "DENSE_MARKERS", _FALLBACK_DENSE))
    return dict(_FALLBACK_DENSE)


def _stratum_colors():
    """Returns the luminance-ordered stratum colour ramp.

    |Δ| strata are ordered, and the sparse extreme strata must stay visible on top of a dense
    cloud, so ink strength — not hue — carries the ordering. Falls back to the rank scale if
    absent.
    """
    palette = _colors()
    return tuple(palette.get("stratum") or palette.get("rank") or STRATUM_COLORS)


def _typo(key, default):
    src = figstyle.TYPOGRAPHY if figstyle is not None else {}
    return src.get(key, default)


LEGEND_KW = dict(frameon=False, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.35)
TITLE_KW = dict(fontsize=_typo("axes.labelsize", 9))


def _style():
    """Back-compat alias for the style initialiser, which is now ``_init_style``."""
    return _init_style()


def _channel_spec(channel):
    """(column index, pretty label).

    Unknown channels get a passthrough label rather than raising: RCE resolves channel names
    from the npz, so a cohort with different target_cols must still plot.
    """
    if channel in CHANNELS:
        return CHANNELS[channel]
    return 0, channel.replace("_", " ")


def _save_fig(fig, out_dir, stem, mode=None, png=False):
    """Write PDF via the shared export spec; PNG only on request."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = _colors()
    mode = mode or FIGURE_EXPORT_MODE
    if figstyle is not None:
        paths = figstyle.save(fig, stem, palette, mode=mode, outdir=out_dir)
        paths = [Path(p) for p in (paths or [out_dir / f"{stem}.pdf"])]
    else:
        path = out_dir / f"{stem}.pdf"
        fig.savefig(
            path,
            dpi=300,
            format="pdf",
            facecolor=palette["bg"],
            edgecolor=palette["bg"],
            bbox_inches="tight",
            pad_inches=0.02,
        )
        paths = [path]
    if png:
        fig.savefig(
            out_dir / f"{stem}.png",
            dpi=300,
            format="png",
            facecolor=palette["bg"],
            edgecolor=palette["bg"],
            bbox_inches="tight",
            pad_inches=0.02,
        )
    plt.close(fig)
    logging.info("    wrote %s", paths[0])
    return paths[0]


# ─────────────────────────────────────────────────────────────────────────────
# Run slugs and output directories
# ─────────────────────────────────────────────────────────────────────────────
_R_LABEL = re.compile(r"^(R\d+)")


def _exp_dir(run_dir):
    """The `R<N>_<name>` experiment directory a run sits under, plus the run's path relative to it.

    Searched from the right so a parent that happens to start with R<N> loses to the real experiment
    directory.
    """
    run_dir = Path(run_dir).resolve()
    for anc in [run_dir, *run_dir.parents]:
        if _R_LABEL.match(anc.name):
            return anc, run_dir.relative_to(anc)
    return None, None


def run_name(run_dir):
    r"""Human-readable label for titles, captions and \label{}.

        <exp>/a_pretraining                       -> R1_pretraining
        <exp>/b_transfer/aurora_lab/full          -> R1_transfer/aurora_lab/full

    Falls back to the directory name for paths outside the layout.
    """
    exp, rel = _exp_dir(run_dir)
    if exp is None:
        logging.warning(
            "run_name: %s is not under an R<N>_<name> experiment "
            "directory; using the directory name",
            run_dir,
        )
        return Path(run_dir).name
    label = _R_LABEL.match(exp.name).group(1)
    parts = rel.parts
    if parts and parts[0] == "a_pretraining":
        return f"{label}_pretraining"
    if parts and parts[0] == "b_transfer":
        rest = "/".join(parts[1:])
        return f"{label}_transfer" + (f"/{rest}" if rest else "")
    logging.warning(
        "run_name: %s is neither a_pretraining nor b_transfer; " "using the relative path", run_dir
    )
    return f"{label}_" + "/".join(parts)


def default_out_dir(run_dir):
    """`<exp>/plots/<path relative to exp>` — plots beside a_pretraining / b_transfer.

    Falls back to the run directory itself when the run is not under an experiment directory, so
    output never lands somewhere surprising.
    """
    exp, rel = _exp_dir(run_dir)
    if exp is None:
        return Path(run_dir)
    return exp / "plots" / rel


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
def _mae(p, t):
    return float(np.mean(np.abs(p - t)))


def _ccc(p, t):
    if len(p) < 2:
        return float("nan")
    mp, mt = p.mean(), t.mean()
    cov = np.mean((p - mp) * (t - mt))
    d = p.var() + t.var() + (mp - mt) ** 2
    return float(2 * cov / d) if d > 0 else float("nan")


def _skill(mae_model, mae_base):
    if not np.isfinite(mae_base) or mae_base <= 0:
        return float("nan")
    return float(1.0 - mae_model / mae_base)


def _skill0(p, t):
    """Returns skill_0 = 1 - MAE / MAE_0 with the zero predictor scored on the same rows.

    The zero predictor is scored on the SAME rows as the model (test rows for a test skill, train
    rows for a train skill; user rule, 2026-10-21). Before that date this report divided the test
    MAE by the TRAIN zero-predictor MAE.
    """
    return _skill(_mae(p, t), float(np.mean(np.abs(t))))


def _boot_ci(fn, p, t, n_boot=1000, seed=42, alpha=0.05):
    """Percentile CI of fn(p, t) under a row bootstrap.

    The resample indices are drawn in chunks of 256 rows (same random stream as one (n_boot, n)
    call, which was gigabytes at n ~ 1e6).
    """
    if len(p) < 2 or n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n, v = len(p), np.empty(n_boot)
    for s in range(0, n_boot, 256):
        idx = rng.integers(0, n, size=(min(256, n_boot - s), n))
        v[s : s + len(idx)] = [fn(p[i], t[i]) for i in idx]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def _boot_skill(p, t, mae_base, n_boot=1000, seed=42, alpha=0.05):
    """Returns the bootstrap CI for skill against a FIXED baseline MAE.

    The train mean / median predictors are fitted on the training set and are not resampled.
    """
    return _boot_ci(
        lambda a, b: _skill(_mae(a, b), mae_base), p, t, n_boot=n_boot, seed=seed, alpha=alpha
    )


def _bhs_grade(cp5, cp10, cp15):
    for g, thr in (("A", (0.60, 0.85, 0.95)), ("B", (0.50, 0.75, 0.90)), ("C", (0.40, 0.65, 0.85))):
        if all(c >= t for c, t in zip((cp5, cp10, cp15), thr)):
            return g
    return "D"


# ─────────────────────────────────────────────────────────────────────────────
# Binning — two schemes, mirroring report_after_run.py
# ─────────────────────────────────────────────────────────────────────────────
def _bin_scheme(scheme):
    """Returns (edges, labels) for a scheme in {'target', 'pred'}."""
    if scheme == "target":
        return ABS_TARGET_EDGES, ABS_TARGET_LABELS
    if scheme == "pred":
        return ABS_PRED_EDGES, ABS_PRED_LABELS
    raise ValueError(f"scheme must be 'target' or 'pred', got {scheme!r}")


def _bin_index(values, scheme="target"):
    """Stratum index of |values| under the given scheme."""
    edges, _ = _bin_scheme(scheme)
    return np.digitize(np.abs(values), np.asarray(edges[1:], dtype=float))


def _iter_bins(signed_values, scheme="target"):
    """Yield (idx, label, mask) for |signed_values| under the given scheme."""
    _, labels = _bin_scheme(scheme)
    bins = _bin_index(signed_values, scheme)
    for i, lbl in enumerate(labels):
        yield i, lbl, bins == i


def _bin_definition(i, scheme="target"):
    edges, labels = _bin_scheme(scheme)
    if i == 0:
        return f"$|\\Delta| < {edges[1]}$"
    if i == len(labels) - 1:
        return f"$|\\Delta| > {edges[-1]}$"
    return f"${edges[i]}$--${edges[i+1]}$"


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────
def _load_npz(path, required=True):
    path = Path(path)
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return None
    d = np.load(path, allow_pickle=False)
    keys = set(d.files)
    if not {"preds", "targets"} <= keys:
        raise ValueError(f"{path}: needs 'preds' and 'targets', got {sorted(keys)}")

    out = {
        "preds": np.atleast_2d(d["preds"]).astype(np.float64),
        "targets": np.atleast_2d(d["targets"]).astype(np.float64),
    }
    n = len(out["preds"])
    for want, alts in (
        ("uids", ("uids", "template_ids")),
        ("subjs", ("subjs", "subject_ids", "subjects")),
    ):
        for k in alts:
            if k in keys:
                out[want] = np.asarray(d[k]).reshape(-1)
                break
        else:
            out[want] = np.arange(n)
    if "target_cols" in keys:
        out["target_cols"] = [str(x) for x in np.asarray(d["target_cols"])]
    return out


def _resolve_channels(test, train, channels, n_ch):
    if channels:
        chans = list(channels)
    else:
        chans = test.get("target_cols") or train.get("target_cols") or ["delta_sbp", "delta_dbp"]
    chans = [c for c in chans][:n_ch]
    while len(chans) < n_ch:
        chans.append(f"channel_{len(chans)}")
    return chans


_TEX_LABELS = {"delta_sbp": r"$\Delta$SBP", "delta_dbp": r"$\Delta$DBP", "sbp": "SBP", "dbp": "DBP"}


def _channel_label(name):
    """Returns the LaTeX label for tables/captions; figures use _channel_spec (unicode)."""
    return _TEX_LABELS.get(name, name.replace("_", r"\_"))


# ─────────────────────────────────────────────────────────────────────────────
# Stratified metrics — baseline from TRAIN, target scheme always
# ─────────────────────────────────────────────────────────────────────────────
def _metric_block(p, t, y_tr, n_boot, seed, col):
    """Returns every metric reported for one channel on the rows (p, t).

    MAE and CCC with bootstrap CIs, bias / SD, the zero-predictor skill ON THESE ROWS (_skill0),
    the train-fitted mean / median predictors (fitted on `y_tr`, scored on these rows) with their
    skills, CP5/10/15 and the BHS grade. `y_tr` with fewer than 2 rows leaves the train-anchored
    entries NaN.
    """
    mae_model = _mae(p, t)
    lo, hi = _boot_ci(_mae, p, t, n_boot, seed + col)
    clo, chi = _boot_ci(_ccc, p, t, n_boot, seed + col + 7919)
    zlo, zhi = _boot_ci(_skill0, p, t, n_boot, seed + col + 101)
    err = p - t
    blk = {
        "n": int(len(p)),
        "mae_model": mae_model,
        "mae_ci_lo": lo,
        "mae_ci_hi": hi,
        "ccc": _ccc(p, t),
        "ccc_ci_lo": clo,
        "ccc_ci_hi": chi,
        "me": float(err.mean()),
        "sd": float(err.std(ddof=1)) if len(err) > 1 else float("nan"),
        "mae_zero_test": float(np.mean(np.abs(t))),
        "skill_vs_zero": _skill0(p, t),
        "skill_vs_zero_ci_lo": zlo,
        "skill_vs_zero_ci_hi": zhi,
    }
    if y_tr is not None and len(y_tr) >= 2:
        mae_zero_train = float(np.mean(np.abs(y_tr)))
        mu, med = float(y_tr.mean()), float(np.median(y_tr))
        mae_mean_train = float(np.mean(np.abs(mu - t)))
        mae_median_train = float(np.mean(np.abs(med - t)))
        mlo, mhi = _boot_skill(p, t, mae_mean_train, n_boot, seed + col + 4001)
        dlo, dhi = _boot_skill(p, t, mae_median_train, n_boot, seed + col + 8009)
        blk.update(
            {
                "n_train": int(len(y_tr)),
                "train_mean": mu,
                "train_median": med,
                # reported for reference only; skill_vs_zero uses mae_zero_test
                "mae_zero_train": mae_zero_train,
                "mae_mean_train": mae_mean_train,
                "mae_median_train": mae_median_train,
                "skill_vs_mean": _skill(mae_model, mae_mean_train),
                "skill_vs_mean_ci_lo": mlo,
                "skill_vs_mean_ci_hi": mhi,
                "skill_vs_median": _skill(mae_model, mae_median_train),
                "skill_vs_median_ci_lo": dlo,
                "skill_vs_median_ci_hi": dhi,
            }
        )
    else:
        blk.update(
            {
                k: float("nan")
                for k in (
                    "mae_zero_train",
                    "mae_mean_train",
                    "mae_median_train",
                    "skill_vs_mean",
                    "skill_vs_mean_ci_lo",
                    "skill_vs_mean_ci_hi",
                    "skill_vs_median",
                    "skill_vs_median_ci_lo",
                    "skill_vs_median_ci_hi",
                )
            }
        )
    blk.update({f"cp{k}": float(np.mean(np.abs(err) <= k)) for k in CP_THRESHOLDS})
    blk["bhs_grade"] = _bhs_grade(blk["cp5"], blk["cp10"], blk["cp15"])
    return blk


def _stratified(test, train, chans, n_boot, seed, strat_channel=0):
    """Stratifies BOTH sets by |target| of `strat_channel` and scores the model per stratum.

    For each stratum the model is scored on the test rows: skill against the zero predictor on
    those same rows, and against the constant mean / median predictors fitted on the TRAIN rows
    of the same stratum.
    """
    p_te, t_te = test["preds"], test["targets"]
    t_tr = train["targets"]

    bins_te = _bin_index(t_te[:, strat_channel], scheme="target")
    bins_tr = _bin_index(t_tr[:, strat_channel], scheme="target")

    rows = []
    for i, label in enumerate(ABS_TARGET_LABELS):
        m_te = bins_te == i
        m_tr = bins_tr == i
        row = {
            "bin": label,
            "definition": _bin_definition(i, scheme="target"),
            "n_segments": int(m_te.sum()),
            "n_subjects": int(np.unique(test["subjs"][m_te]).size) if m_te.any() else 0,
            "n_train_segments": int(m_tr.sum()),
        }
        if m_te.sum() < 2:
            rows.append(row)
            continue
        if m_tr.sum() < 2:
            row["warning"] = (
                "no training segments in this stratum; the "
                "train mean / median skills are undefined"
            )
            logging.warning(
                "    stratum %s: %d test rows but %d train rows — "
                "mean / median skills left undefined",
                label,
                m_te.sum(),
                m_tr.sum(),
            )
        for col, ch in enumerate(chans):
            row[ch] = _metric_block(
                p_te[m_te, col],
                t_te[m_te, col],
                t_tr[m_tr, col] if m_tr.sum() >= 2 else None,
                n_boot,
                seed,
                col,
            )
        rows.append(row)

    # Pooled row, same convention over all strata.
    pooled = {
        "bin": "all",
        "definition": "all",
        "n_segments": int(len(p_te)),
        "n_subjects": int(np.unique(test["subjs"]).size),
        "n_train_segments": int(len(t_tr)),
    }
    for col, ch in enumerate(chans):
        pooled[ch] = _metric_block(p_te[:, col], t_te[:, col], t_tr[:, col], n_boot, seed, col)
    rows.append(pooled)
    return rows


def _pred_stratum_occupancy(test, chans):
    """Fraction of test rows in each PREDICTION stratum, per channel.

    Recorded in report.json because it is the number the colour-by-pred figure
    is showing: if one pred stratum holds ~all the mass while the reference
    strata are spread out, the head has collapsed toward the mean and the
    per-stratum MAEs in the table are being carried by that collapse.
    """
    out = {}
    for col, ch in enumerate(chans):
        b = _bin_index(test["preds"][:, col], scheme="pred")
        n = max(1, len(b))
        out[ch] = {lbl: float((b == i).sum()) / n for i, lbl in enumerate(ABS_PRED_LABELS)}
    return out


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX
# ─────────────────────────────────────────────────────────────────────────────
def _fmt(mid, lo=None, hi=None, prec=2):
    if mid is None or not np.isfinite(mid):
        return "--"
    if lo is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{mid:.{prec}f}"
    return f"{mid:.{prec}f} [{lo:.{prec}f}, {hi:.{prec}f}]"


def _fmt_me_sd(me, sd, prec=2):
    """Bias and residual SD as one cell.

    Both are needed for AAMI, and the SD is what the Bland-Altman limits of agreement are built
    from, so a table without them cannot be checked against either standard.
    """
    if me is None or not np.isfinite(me):
        return "--"
    if sd is None or not np.isfinite(sd):
        return f"{me:+.{prec}f}"
    return f"{me:+.{prec}f} $\\pm$ {sd:.{prec}f}"


def write_latex(rows, out_path, channel, name="", label="tab:absdsbp"):
    """Write the stratified metrics `rows` of one channel as a LaTeX table to `out_path`."""
    ch_lbl = _channel_label(channel)
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\begin{tabular}{lrrrccccc}",
        r"\toprule",
        (
            r"Stratum & $N_{\text{seg}}$ & $N_{\text{sub}}$ & $N^{\text{tr}}_{\text{seg}}$ "
            r"& MAE (95\% CI) & ME $\pm$ SD & Skill$_0^{\text{tr}}$ "
            r"& CP5/10/15 (\%) & BHS \\"
        ),
        r"\midrule",
    ]
    for r in rows:
        ch = r.get(channel)
        if r["bin"] == "all":
            lines.append(r"\midrule")
        if ch is None:
            lines.append(
                f"{r['bin']} & {r['n_segments']} & {r['n_subjects']} & "
                f"{r.get('n_train_segments', 0)} & -- & -- & -- & -- "
                f"& -- \\\\"
            )
            continue
        cp = f"{ch['cp5']*100:.0f}/{ch['cp10']*100:.0f}/{ch['cp15']*100:.0f}"
        lines.append(
            " & ".join(
                [
                    r["bin"],
                    str(r["n_segments"]),
                    str(r["n_subjects"]),
                    str(r.get("n_train_segments", 0)),
                    _fmt(ch["mae_model"], ch["mae_ci_lo"], ch["mae_ci_hi"]),
                    _fmt_me_sd(ch["me"], ch["sd"]),
                    _fmt(
                        ch["skill_vs_zero"],
                        ch["skill_vs_zero_ci_lo"],
                        ch["skill_vs_zero_ci_hi"],
                        prec=3,
                    ),
                    cp,
                    ch["bhs_grade"],
                ]
            )
            + r" \\"
        )

    cap = (
        f"Stratified performance{' for ' + name.replace('_', chr(92)+'_') if name else ''}. "
        f"Channel: {ch_lbl}. Strata are $|\\Delta|$ bins of the target. "
        r"Skill$_0^{\text{tr}} = 1 - \text{MAE} / \text{MAE}_0^{\text{tr}}$, "
        r"where $\text{MAE}_0^{\text{tr}}$ is the zero-predictor MAE computed on the "
        r"\emph{training} segments of the same stratum "
        r"($N^{\text{tr}}_{\text{seg}}$), not on the test rows. Values $>0$ "
        r"indicate the model beats predicting no change; $\le 0$ indicates it "
        r"does not. ME $\pm$ SD is the mean error (bias) and standard "
        r"deviation of the residuals, i.e.\ the Bland-Altman bias and the "
        r"half-width of the limits of agreement divided by $1.96$; AAMI "
        r"requires $|$ME$| \le 5$ and SD $\le 8$ mmHg."
    )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{cap}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info("    wrote %s", out_path)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Bland-Altman — ported from report_after_run.py
# ─────────────────────────────────────────────────────────────────────────────
# Same panel format and palette as the CNN-BiLSTM report: square axes, the
# luminance-ordered stratum ramp, constant-predictor loci drawn as slope-−2
# lines, bias / ±1.96 SD annotated inline, strata legend upper-right inside the
# axes, loci legend in a rounded box lower-left, PDF via the shared exporter.
#
# ONE DELIBERATE DIFFERENCE from report_after_run.py: there, the test figure's
# loci are test-derived. Here they are always TRAIN-derived, because that is
# this report's whole premise (see the module docstring). The locus labels are
# prefixed "train " so the reader can see which split the reference came from.
def _draw_ba_axis(
    ax,
    preds,
    targets,
    *,
    channel,
    col,
    color_by,
    show_baselines,
    baseline_stat,
    const_mean,
    const_median,
    split="test",
    s=None,
    alpha=None,
):
    """Render one BA panel.

    Returns (stratum_handles, stratum_labels, title) so a caller building a multi-panel figure can
    lift the strata into a shared legend.
    """
    if baseline_stat not in ("mean", "median", "both", "none", None):
        raise ValueError(
            "baseline_stat must be 'mean', 'median', 'both' or " f"'none', got {baseline_stat!r}"
        )
    if color_by not in ("target", "pred"):
        raise ValueError(f"color_by must be 'target' or 'pred', got {color_by!r}")

    _, ch_lbl = _channel_spec(channel)
    if len(preds) == 0:
        return [], [], ""

    palette = _colors()
    mk = _dense_markers()
    colors = _stratum_colors()
    s = (mk["s"] * 1.4) if s is None else s  # slightly larger dots
    alpha = mk["alpha"] if alpha is None else alpha

    p = np.asarray(preds, dtype=np.float64)[:, col]
    t = np.asarray(targets, dtype=np.float64)[:, col]
    diff = p - t
    mean = (p + t) / 2.0

    # Very light grid behind everything.
    ax.grid(True, which="major", linewidth=0.4, alpha=0.25, zorder=0)
    ax.set_axisbelow(True)

    # Scatter, coloured by stratum of the chosen basis under its own scheme.
    stratum_handles, stratum_labels = [], []
    basis = t if color_by == "target" else p
    for i, label, mask in _iter_bins(basis, color_by):
        if not mask.any():
            continue
        sc = ax.scatter(
            mean[mask],
            diff[mask],
            s=s,
            alpha=alpha,
            color=colors[i % len(colors)],
            edgecolors=mk["edgecolors"],
            rasterized=True,
        )
        stratum_handles.append(sc)
        stratum_labels.append(f"{label}  (n={int(mask.sum())})")

    # Constant-predictor loci. For a constant c, diff = c - t and
    # mean = (c + t)/2, so the locus is the line of slope -2 through (c, 0);
    # two points suffice. Drawn from the TRAIN constants.
    loci_handles, loci_labels = [], []
    if show_baselines and baseline_stat not in ("none", None):
        locus_color = palette.get("muted", palette["control"])
        locus_prefix = "train "

        loci = [(0.0, (0, ()), f"zero (MAE={np.abs(t).mean():.2f})")]
        wanted = ("mean", "median") if baseline_stat == "both" else (baseline_stat,)
        dashes = {"mean": (0, (6, 3)), "median": (0, (2, 2))}
        for stat in wanted:
            const = {"mean": const_mean, "median": const_median}.get(stat)
            if const is None:
                continue
            c = float(np.asarray(const).reshape(-1)[col])
            loci.append(
                (
                    c,
                    dashes[stat],
                    f"{locus_prefix}{stat}={c:+.2f} " f"(MAE={np.abs(c - t).mean():.2f})",
                )
            )
        for c, dash, lbl in loci:
            xs = np.array([(c + t.min()) / 2.0, (c + t.max()) / 2.0])
            (ln,) = ax.plot(
                xs,
                -2.0 * xs + 2.0 * c,
                color=locus_color,
                ls=dash,
                lw=_lw("reference") * 0.9,
                alpha=0.95,
                zorder=20,
            )
            loci_handles.append(ln)
            loci_labels.append(lbl)

    # Bias + ±1.96 SD — lines only, values annotated inline.
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    mae_v = _mae(p, t)
    ax.axhline(0.0, color=palette["control"], lw=_lw("ci_edge"), alpha=0.5, zorder=1)
    ax.axhline(bias, color=palette.get("muted", palette["control"]), lw=_lw("reference"), zorder=3)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    ax.axhline(lo, color=palette["spr"], lw=_lw("reference"), ls="--", zorder=3)
    ax.axhline(hi, color=palette["spr"], lw=_lw("reference"), ls="--", zorder=3)

    x_left, x_right = mean.min(), mean.max()
    for y, txt, cc, xa, ha in (
        (bias, f"bias={bias:+.2f}", palette.get("muted", palette["fg"]), x_right, "right"),
        (hi, f"+1.96 SD={hi:+.2f}", palette["spr"], x_right, "right"),
        (lo, f"−1.96 SD={lo:+.2f}", palette["spr"], x_left, "left"),
    ):
        ax.annotate(
            txt,
            xy=(xa, y),
            xytext=(2 if ha == "left" else -2, 2),
            textcoords="offset points",
            ha=ha,
            va="bottom",
            fontsize=6,
            color=cc,
            zorder=4,
        )

    # Rounded box for the loci legend only.
    if loci_handles:
        loci_leg = ax.legend(
            loci_handles,
            loci_labels,
            loc="lower left",
            fontsize="xx-small",
            title_fontsize="xx-small",
            framealpha=0.9,
            fancybox=True,
            edgecolor="#cccccc",
            borderpad=0.4,
            handlelength=1.6,
        )
        loci_leg.get_frame().set_linewidth(0.5)
        ax.add_artist(loci_leg)

    ax.set_xlabel(f"mean(pred, true) {ch_lbl} (mmHg)")
    ax.set_ylabel(f"pred − true {ch_lbl} (mmHg)")
    ax.set_title(
        f"{ch_lbl} ({split})   MAE={mae_v:.2f}   " f"bias={bias:+.2f}   SD={sd:.2f}", **TITLE_KW
    )
    ax.set_box_aspect(1)

    legend_title = f"|true {ch_lbl}| stratum" if color_by == "target" else f"predicted {ch_lbl}"
    return stratum_handles, stratum_labels, legend_title


def _bland_altman(
    test,
    out_dir,
    name,
    *,
    channel,
    col,
    color_by="target",
    show_baselines=True,
    baseline_stat="mean",
    const_mean=None,
    const_median=None,
    split="test",
    s=None,
    alpha=None,
    figsize=None,
    png=False,
):
    """Single-channel Bland-Altman (one PDF)."""
    if len(np.asarray(test["preds"])) == 0:
        logging.info("[%s] BA (%s): empty predictions; skipped", name, channel)
        return None

    fig, ax = plt.subplots(figsize=FIGSIZE_SCATTER if figsize is None else figsize)
    handles, labels, legend_title = _draw_ba_axis(
        ax,
        test["preds"],
        test["targets"],
        channel=channel,
        col=col,
        color_by=color_by,
        show_baselines=show_baselines,
        baseline_stat=baseline_stat,
        const_mean=const_mean,
        const_median=const_median,
        split=split,
        s=s,
        alpha=alpha,
    )

    if handles:
        ax.legend(
            handles,
            labels,
            title=legend_title,
            loc="upper right",
            fontsize="x-small",
            title_fontsize="x-small",
            framealpha=0.9,
            handlelength=1.2,
            borderpad=0.4,
            ncol=1,
        )

    suffix = "baselines" if show_baselines else "nobaselines"
    return _save_fig(
        fig, out_dir, f"bland_altman_{split}_{channel}_by_{color_by}_{suffix}", png=png
    )


def _bland_altman_combined(
    test,
    out_dir,
    name,
    *,
    chans,
    color_by="target",
    show_baselines=True,
    baseline_stat="mean",
    const_mean=None,
    const_median=None,
    split="test",
    png=False,
):
    """Multi-channel BA (SBP + DBP side by side) with a shared bottom legend.

    Filename carries no channel token.
    """
    del name  # same signature as the other panel writers
    if len(np.asarray(test["preds"])) == 0:
        return None
    n = len(chans)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.4))
    if n == 1:
        axes = [axes]

    shared_handles, shared_labels, legend_title = [], [], ""
    for ax, (col, ch) in zip(axes, enumerate(chans)):
        h, l, _ = _draw_ba_axis(
            ax,
            test["preds"],
            test["targets"],
            channel=ch,
            col=col,
            color_by=color_by,
            show_baselines=show_baselines,
            baseline_stat=baseline_stat,
            const_mean=const_mean,
            const_median=const_median,
            split=split,
        )
        # Take the strata from the first panel that has any. If SBP and DBP end
        # up with different non-empty strata sets, this legend represents the
        # first panel — worth revisiting if that ever happens in practice.
        if not shared_handles and h:
            shared_handles, shared_labels = h, l
            legend_title = "|true Δ| stratum" if color_by == "target" else "predicted Δ"

    if shared_handles:
        fig.legend(
            shared_handles,
            shared_labels,
            title=legend_title,
            loc="lower center",
            ncol=len(shared_handles),
            fontsize="medium",
            title_fontsize="medium",
            frameon=False,
            bbox_to_anchor=(0.5, -0.08),
            markerscale=3.5,
            scatterpoints=1,
            handletextpad=0.6,
            columnspacing=1.6,
        )

    fig.tight_layout(rect=[0, 0.12, 1, 0.97])
    suffix = "baselines" if show_baselines else "nobaselines"
    return _save_fig(fig, out_dir, f"bland_altman_{split}_combined_by_{color_by}_{suffix}", png=png)


def plot_bland_altman(
    test,
    train,
    chans,
    out_dir,
    name,
    png=False,
    color_by=COLOR_BY_MODES,
    baseline_stat="mean",
    variants=(True, False),
    combined=True,
    split="test",
    max_points=200_000,
    seed=42,
):
    """Draws all BA variants: {channel} × {target, pred} × {baselines, nobaselines}.

    The combined two-panel figure is added when `combined` is set and there is more than one
    channel. Constants come from TRAIN.

    Returns:
        Dict mapping each color_by mode to the list of paths written, {color_by: [paths]}.
    """
    if isinstance(color_by, str):
        color_by = (color_by,)
    _init_style()

    const_mean = train["targets"].mean(axis=0)
    const_median = np.median(train["targets"], axis=0)

    # Rasterised scatter still embeds every point; a pretraining split can be
    # millions of rows, which makes an unreadable figure and a slow PDF.
    view = test
    n = len(test["preds"])
    if max_points and n > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_points, replace=False)
        view = {**test, "preds": test["preds"][idx], "targets": test["targets"][idx]}
        logging.info(
            "    BA: subsampled %d -> %d points for plotting only " "(metrics use all rows)",
            n,
            max_points,
        )

    paths = {}
    for cb in color_by:
        paths[cb] = []
        for col, ch in enumerate(chans):
            for show in variants:
                pth = _bland_altman(
                    view,
                    out_dir,
                    name,
                    channel=ch,
                    col=col,
                    color_by=cb,
                    show_baselines=show,
                    baseline_stat=baseline_stat,
                    const_mean=const_mean,
                    const_median=const_median,
                    split=split,
                    png=png,
                )
                if pth:
                    paths[cb].append(pth)
        if combined and len(chans) > 1:
            for show in variants:
                pth = _bland_altman_combined(
                    view,
                    out_dir,
                    name,
                    chans=chans,
                    color_by=cb,
                    show_baselines=show,
                    baseline_stat=baseline_stat,
                    const_mean=const_mean,
                    const_median=const_median,
                    split=split,
                    png=png,
                )
                if pth:
                    paths[cb].append(pth)
    return paths


def plot_abs_error_vs_abs_delta(
    test,
    chans,
    out_dir,
    name,
    *,
    color_by=COLOR_BY_MODES,
    max_points=200_000,
    seed=42,
    figsize=None,
    png=False,
):
    """|error| vs |true Δ| per channel, coloured by discrete strata.

    color_by="target": |true Δ| strata (<20, 20–40, 40–60, >60)
    color_by="pred":   |pred Δ| strata (<10, 10–20, 20–40, >40)

    No colorbar: the same discrete palette and edges as the Bland-Altman
    figures, so the two can be read against each other. The dotted diagonal is
    the zero-predictor locus — a point above it means the model did worse on
    that segment than predicting no change at all, which is the per-segment
    version of a negative skill score in the table.

    Returns {color_by: [paths]}.
    """
    if isinstance(color_by, str):
        color_by = (color_by,)
    _init_style()

    preds = np.asarray(test["preds"], dtype=np.float64)
    targets = np.asarray(test["targets"], dtype=np.float64)
    if len(preds) == 0:
        logging.info("[%s] abs-error plot: empty predictions; skipped", name)
        return {}

    palette = _colors()
    mk = _dense_markers()
    colors = _stratum_colors()
    rng = np.random.default_rng(seed)
    figsize = FIGSIZE_SCATTER if figsize is None else figsize

    paths = {}
    for cb in color_by:
        paths[cb] = []
        for col, ch in enumerate(chans):
            _, ch_lbl = _channel_spec(ch)
            p, t = preds[:, col], targets[:, col]
            abs_t, abs_e = np.abs(t), np.abs(p - t)

            # Random draw + shuffle: with ~10^6 points, plot order otherwise
            # decides which colour sits on top, and the sparse extreme strata
            # would be buried under the mode.
            idx = np.arange(len(p))
            if len(idx) > max_points:
                idx = rng.choice(idx, max_points, replace=False)
            rng.shuffle(idx)
            drawn = np.zeros(len(p), dtype=bool)
            drawn[idx] = True

            basis = t if cb == "target" else p

            fig, ax = plt.subplots(figsize=figsize)
            ax.set_box_aspect(1)
            ax.grid(True, which="major", linewidth=0.4, alpha=0.25, zorder=0)
            ax.set_axisbelow(True)

            for i, label, mask_full in _iter_bins(basis, cb):
                mask = drawn & mask_full
                if not mask.any():
                    continue
                ax.scatter(
                    abs_t[mask],
                    abs_e[mask],
                    s=mk["s"] * 2.5,
                    alpha=min(1.0, mk["alpha"] * 1.6),
                    color=colors[i % len(colors)],
                    label=f"{label}  (n={int(mask.sum())})",
                    edgecolors=mk["edgecolors"],
                    rasterized=True,
                )

            lim = float(np.nanmax(abs_t)) if abs_t.size else 1.0
            ax.plot(
                [0, lim],
                [0, lim],
                color=palette["fg"],
                lw=_lw("reference"),
                ls=":",
                zorder=4,
                label=f"zero-pred (|err|=|true {ch_lbl}|)",
            )

            legend_title = f"|true {ch_lbl}| stratum" if cb == "target" else f"predicted {ch_lbl}"
            ax.set_xlabel(f"|true {ch_lbl}| (mmHg)")
            ax.set_ylabel(f"|error| {ch_lbl} (mmHg)")
            ax.set_title(ch_lbl, **TITLE_KW)
            ax.legend(
                title=legend_title,
                loc="upper left",
                fontsize="small",
                title_fontsize="small",
                framealpha=0.9,
                handlelength=1.2,
                borderpad=0.4,
            )
            paths[cb].append(
                _save_fig(fig, out_dir, f"abs_error_vs_abs_delta_{ch}_by_{cb}", png=png)
            )
    return paths


# Age bands and AHA blood-pressure categories of the EVENT (reference) BP.
AGE_GROUPS = (("<40", 0, 40), ("40–59", 40, 60), ("60–74", 60, 75), ("≥75", 75, 200))
BP_GROUPS = ("Hypotensive", "Normal", "Elevated", "Hypertension S1", "Hypertension S2")
IEEE_GRADES = ((5.0, "A"), (6.0, "B"), (7.0, "C"))  # IEEE 1708 MAE grade limits


def bp_group(sbp, dbp):
    """Returns the AHA category per row (index into BP_GROUPS, -1 = missing BP).

    The category is the highest of S2 / S1 / elevated / normal that the row meets; hypotensive
    (SBP < 90 or DBP < 60) only when none of those applies.
    """
    sbp, dbp = np.asarray(sbp, float), np.asarray(dbp, float)
    g = np.full(len(sbp), -1)
    ok = np.isfinite(sbp) & np.isfinite(dbp)
    g[ok & (sbp >= 140) | ok & (dbp >= 90)] = 4
    g[(g < 0) & ok & (((sbp >= 130) & (sbp < 140)) | ((dbp >= 80) & (dbp < 90)))] = 3
    g[(g < 0) & ok & (sbp >= 120) & (sbp < 130) & (dbp < 80)] = 2
    g[(g < 0) & ok & (sbp >= 90) & (sbp < 120) & (dbp >= 60) & (dbp < 80)] = 1
    g[(g < 0) & ok & ((sbp < 90) | (dbp < 60))] = 0
    return g


def plot_mae_violin_by_group(test, meta, chans, out_dir, name, *, png=False, min_subjects=3):
    """Per-subject MAE violins by (a) age group and (b) AHA BP group.

    One point per subject: that subject's MAE over its rows in the group. Each
    violin is split, ΔSBP on the left half and ΔDBP on the right, so both
    channels share one shape per group. `meta` holds row-aligned arrays
    `age`, `sbp`, `dbp` (reference BP of the event); rows with NaN are left out.
    Groups with fewer than `min_subjects` subjects are labelled, not drawn.
    Dashed lines mark the IEEE 1708 MAE grades (A < 5, B < 6, C < 7 mmHg).
    """
    _init_style()
    palette = _colors()
    preds, targets = np.asarray(test["preds"], float), np.asarray(test["targets"], float)
    subjs = np.asarray(test["subjs"])
    err = np.abs(preds - targets)
    colors = (palette.get("ees", "#1478C8"), palette.get("spr", "#F77A6C"))

    panels = []
    age = np.asarray(meta.get("age", np.full(len(subjs), np.nan)), float)
    if np.isfinite(age).any():
        panels.append(
            (
                "Age group",
                [(lbl, np.isfinite(age) & (age >= lo) & (age < hi)) for lbl, lo, hi in AGE_GROUPS],
            )
        )
    g = bp_group(
        meta.get("sbp", np.full(len(subjs), np.nan)), meta.get("dbp", np.full(len(subjs), np.nan))
    )
    if (g >= 0).any():
        panels.append(("Blood pressure group", [(lbl, g == i) for i, lbl in enumerate(BP_GROUPS)]))
    if not panels:
        logging.info("[%s] violin: no age or BP metadata; skipped", name)
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.2), squeeze=False)
    for ax, (title, groups) in zip(axes[0], panels):
        groups = groups + [("All", np.ones(len(subjs), bool) if title == "Age group" else g >= 0)]
        ticks, ymax = [], 0.0
        for k, (lbl, mask) in enumerate(groups):
            su = np.unique(subjs[mask])
            ticks.append(f"{lbl}\nn_subj={len(su):,}\nn_seg={int(mask.sum()):,}")
            if len(su) < min_subjects:
                ax.text(k, 0.5, "n<3", ha="center", color=palette.get("control", "k"), fontsize=8)
                continue
            _, inv = np.unique(subjs[mask], return_inverse=True)
            cnt = np.bincount(inv)
            for col in range(min(2, err.shape[1])):
                per_subj = np.bincount(inv, weights=err[mask, col]) / cnt
                ymax = max(ymax, float(np.percentile(per_subj, 99)))
                v = ax.violinplot(per_subj, positions=[k], widths=0.8, showextrema=False)
                body = v["bodies"][0]
                path = body.get_paths()[0].vertices
                path[:, 0] = (
                    np.clip(path[:, 0], -np.inf, k) if col == 0 else np.clip(path[:, 0], k, np.inf)
                )
                body.set_facecolor(colors[col])
                body.set_edgecolor("none")
                body.set_alpha(0.75)
                q1, med, q3 = np.percentile(per_subj, [25, 50, 75])
                x = k - 0.06 if col == 0 else k + 0.06
                ax.plot(
                    [x, x],
                    [q1, q3],
                    color=palette.get("control", "k"),
                    lw=2.2,
                    solid_capstyle="butt",
                )
                ax.plot(x, med, "o", color="white", ms=2.6, zorder=5)
        for lim, grade in IEEE_GRADES:
            ax.axhline(
                lim, ls="--", lw=_lw("reference"), color=palette.get("control", "k"), alpha=0.45
            )
            ax.text(
                len(groups) - 0.45, lim, f" {grade} <{lim:g}", va="center", fontsize=7, alpha=0.7
            )
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(ticks, fontsize=7)
        ax.set_xlim(-0.6, len(groups) - 0.1)
        ax.set_ylim(0, max(ymax * 1.08, 8.0))
        ax.set_ylabel("per-subject MAE (mmHg)")
        ax.set_title(title, **TITLE_KW)
    handles = [
        Line2D([], [], color=colors[i], lw=6, alpha=0.75, label=_channel_spec(ch)[1])
        for i, ch in enumerate(chans[:2])
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
        title="left half / right half",
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "mae_violin_by_group", png=png)


def plot_skill_by_stratum(rows, chans, out_dir, name, png=False):
    """Bar chart of the train-anchored skill per stratum."""
    strata = [r for r in rows if r["bin"] != "all"]
    x = np.arange(len(strata))
    w = 0.8 / max(1, len(chans))
    palette, colors = _colors(), _stratum_colors()
    fig, ax = plt.subplots(figsize=FIGSIZE_BARS)
    for j, ch in enumerate(chans):
        vals, los, his = [], [], []
        for r in strata:
            b = r.get(ch, {})
            v = b.get("skill_vs_zero", np.nan)
            vals.append(v)
            los.append(v - b.get("skill_vs_zero_ci_lo", np.nan))
            his.append(b.get("skill_vs_zero_ci_hi", np.nan) - v)
        err = np.abs(np.vstack([los, his]))
        err[~np.isfinite(err)] = 0.0
        ax.bar(
            x + j * w - 0.4 + w / 2,
            vals,
            width=w * 0.9,
            color=colors[j % len(colors)],
            label=_channel_label(ch),
            zorder=2,
        )
        ax.errorbar(
            x + j * w - 0.4 + w / 2,
            vals,
            yerr=err,
            fmt="none",
            ecolor=palette["control"],
            elinewidth=_lw("ci_edge"),
            capsize=2,
            zorder=3,
        )
    ax.axhline(0, color=palette["control"], lw=_lw("reference"), zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['bin']}\n(n={r['n_segments']})" for r in strata])
    ax.set_xlabel(r"$|\Delta|$ stratum (mmHg)")
    ax.set_ylabel("Skill vs train zero-predictor")
    ax.set_title(f"{name} — skill by stratum" if name else "Skill by stratum", **TITLE_KW)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(True, axis="y", lw=0.4, alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    return _save_fig(fig, out_dir, "skill_by_stratum", png=png)


def plot_cp_by_stratum(rows, chans, out_dir, name, channel=None, png=False):
    """Coverage probabilities per stratum, with BHS grade-A thresholds."""
    channel = channel or chans[0]
    strata = [r for r in rows if r["bin"] != "all"]
    x = np.arange(len(strata))
    _colors()
    colors = _stratum_colors()
    fig, ax = plt.subplots(figsize=FIGSIZE_BARS)
    for j, (thr, c) in enumerate(zip(CP_THRESHOLDS, colors)):
        vals = [r.get(channel, {}).get(f"cp{thr}", np.nan) * 100 for r in strata]
        ax.bar(x + j * 0.27 - 0.27, vals, width=0.25, color=c, label=f"CP{thr}", zorder=2)
    for y, c in zip((60, 85, 95), colors):
        ax.axhline(y, color=c, lw=_lw("ci_edge"), ls="--", alpha=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([r["bin"] for r in strata])
    ax.set_xlabel(r"$|\Delta|$ stratum (mmHg)")
    ax.set_ylabel("Coverage probability (%)")
    ax.set_ylim(0, 105)
    ax.set_title(
        f"{name} — {_channel_label(channel)} coverage (dashed: BHS A)" if name else "Coverage",
        **TITLE_KW,
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(True, axis="y", lw=0.4, alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    return _save_fig(fig, out_dir, f"coverage_{channel}", png=png)


# ─────────────────────────────────────────────────────────────────────────────
# Cluster assignments from the clustering export (anchor.npz)
# ─────────────────────────────────────────────────────────────────────────────
# This model has no gate, so its prediction npz carries no cluster column. The
# assignments come from the clustering run that produced the anchor, joined on
# uid.
#
# The keyspace is the whole problem. Merged preprocessing rewrote every id as
#     merged_uid = template_id + ds_id * UID_STRIDE
# and the clustering export is keyed in THAT space. A run on an original
# dataset carries unshifted template ids, so the query has to be shifted
# forward by the same amount before it can hit the table. pulseDB is ds_id 0,
# so its shift is zero and the two keyspaces coincide — which is convenient but
# also means a wrong-dataset guess fails silently for pulseDB alone. Coverage
# is therefore always measured and reported, never assumed.
UID_STRIDE = 10**8

# ds_id per dataset, in the merged build's source_datasets order (the
# id_maps.joblib dataset_map of the merged store; training reads that file).
MERGED_DATASET_IDS = {
    "pulseDB": 0,
    "aurora": 1,
    "BP_assessment": 2,
    "ptt_ppg": 3,
    "pediatric_transmissive": 4,
    "capnobase": 5,
}

# Below this hit rate the offset is treated as wrong rather than the data as
# sparse: a correct join on this data is essentially total.
ANCHOR_MIN_COVERAGE = 0.50

# A cluster/stratum cell below this many subjects is drawn but flagged.
MIN_CELL_SUBJECTS = 3

_CLUSTER_FALLBACK = (
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
)


def _cluster_colors():
    palette = _colors()
    return tuple(palette.get("qualitative") or _CLUSTER_FALLBACK)


def load_merged_dataset_ids(root_dir, merged_dataset="all_merged"):
    """{name: ds_id} from the merged build's dataset_ids.json, falling back to the built-in table.

    Same file dataset_new reads, so a rebuild that renumbers the cohorts is picked up instead of
    silently mis-joining.
    """
    p = Path(root_dir) / merged_dataset / "dataset_ids.json"
    if not p.exists():
        return dict(MERGED_DATASET_IDS)
    try:
        with open(p, encoding="utf-8") as f:
            raw = json.load(f)
        table = {n: int(v["id"] if isinstance(v, dict) else v) for n, v in raw.items()}
        logging.info("    [anchor] ds_ids from %s: %s", p, table)
        return table
    # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
    except Exception as e:
        logging.warning("    [anchor] %s unreadable (%s); using built-in table", p, e)
        return dict(MERGED_DATASET_IDS)


def merged_uid_offset(dataset, uid_stride=UID_STRIDE, dataset_ids=None):
    """Shift to add to this dataset's uids to reach the merged keyspace.

    A merged run's ids already carry the shift, so it needs none. aurora_lab and
    aurora_amb templates live inside the unified `aurora` entry and take
    aurora's id; that is the only aliasing case.
    """
    if dataset is None or "merged" in str(dataset):
        return 0, None
    name = "aurora" if dataset in ("aurora_lab", "aurora_amb") else dataset
    table = dataset_ids or MERGED_DATASET_IDS
    if name not in table:
        raise KeyError(f"dataset {dataset!r} has no merged ds_id " f"(known: {sorted(table)})")
    return int(table[name]) * uid_stride, name


def infer_anchor_dataset(run_dir):
    """Guess the dataset a run was trained on from its path.

    Longest match wins so `aurora_lab` is not swallowed by `aurora`.
    """
    parts = {p for p in Path(run_dir).resolve().parts}
    hits = [s for s in SOURCES if s in parts]
    if not hits:
        return None
    return max(hits, key=len)


def load_cluster_anchor(npz_path):
    """Read the clustering export: uids -> soft q(c|z).

    Accepts `q_c_z` or `probs`, and normalises the legacy `(ds_id << 32) | uid`
    keying into the plain merged keyspace so there is one keyspace downstream.
    """
    npz_path = Path(npz_path)
    d = np.load(npz_path, allow_pickle=False)
    q_key = "q_c_z" if "q_c_z" in d.files else "probs"
    if "uids" not in d.files or q_key not in d.files:
        raise KeyError(
            f"{npz_path} has {sorted(d.files)}; " f"need 'uids' and 'q_c_z' (or 'probs')"
        )

    uids = np.asarray(d["uids"]).reshape(-1).astype(np.int64)
    q = np.asarray(d[q_key], dtype=np.float64)
    if len(uids) != len(q):
        raise RuntimeError(
            f"{npz_path}: uids ({len(uids)}) and {q_key} " f"({len(q)}) are not row-aligned"
        )

    if (uids >> 32).any():
        n_tagged = int((uids >> 32 != 0).sum())
        stripped = uids & ((1 << 32) - 1)
        if len(np.unique(stripped)) != len(stripped):
            raise RuntimeError(
                f"{npz_path}: stripping the ds_id<<32 tag collided "
                f"{len(stripped) - len(np.unique(stripped))} uids, so the tag "
                "carried information the low bits do not. Re-export it."
            )
        logging.warning("    [anchor] stripped ds_id<<32 tag from %d/%d uids", n_tagged, len(uids))
        uids = stripped

    order = np.argsort(uids)
    uids, q = uids[order], q[order]
    logging.info(
        "    [anchor] %s | N=%d K=%d | uid range [%d .. %d] | " "stride buckets %s",
        npz_path.name,
        len(uids),
        q.shape[1],
        int(uids.min()),
        int(uids.max()),
        np.unique(uids // UID_STRIDE).tolist(),
    )
    return {"uids": uids, "q": q, "K": int(q.shape[1]), "path": str(npz_path)}


def _coverage(anchor_uids, query):
    return float(np.isin(query, anchor_uids).mean()) if query.size else 0.0


def diagnose_offset(anchor, uids, dataset_ids=None):
    """Hit rate for every candidate ds_id shift, best first.

    When a join comes back empty this says which cohort's keyspace the uids
    actually belong to, which is the difference between a five-minute fix and
    an afternoon.
    """
    table = dataset_ids or MERGED_DATASET_IDS
    uids = np.asarray(uids, dtype=np.int64)
    out = []
    for name, ds_id in sorted(table.items(), key=lambda kv: kv[1]):
        cov = _coverage(anchor["uids"], uids + int(ds_id) * UID_STRIDE)
        out.append(
            {
                "dataset": name,
                "ds_id": int(ds_id),
                "offset": int(ds_id) * UID_STRIDE,
                "coverage": cov,
            }
        )
    out.sort(key=lambda r: -r["coverage"])
    return out


def assign_clusters(
    uids, anchor, dataset=None, dataset_ids=None, min_coverage=ANCHOR_MIN_COVERAGE, diagnose=True
):
    """Maps uids to (hard cluster, found mask, info).

    `hard` is the argmax of the stored soft assignment; rows the anchor does not
    know are -1 and are excluded everywhere downstream rather than being folded
    into a cluster they were never assigned to.
    """
    uids = np.asarray(uids, dtype=np.int64)
    offset, aligned_to = merged_uid_offset(dataset, UID_STRIDE, dataset_ids)
    if aligned_to and aligned_to != dataset:
        logging.info(
            "    [anchor] %s lives inside the unified %s — aligning " "under %s",
            dataset,
            aligned_to,
            aligned_to,
        )

    query = uids + offset
    pos = np.clip(np.searchsorted(anchor["uids"], query), 0, len(anchor["uids"]) - 1)
    found = anchor["uids"][pos] == query
    cov = float(found.mean()) if found.size else 0.0

    info = {
        "dataset": dataset,
        "offset": int(offset),
        "coverage": cov,
        "n_rows": int(len(uids)),
        "n_found": int(found.sum()),
        "K": anchor["K"],
        "anchor": anchor["path"],
    }

    if cov < min_coverage:
        logging.warning(
            "    [anchor] coverage %.1f%% (%d/%d) with "
            "dataset=%r offset=%d — the offset is probably wrong",
            100 * cov,
            int(found.sum()),
            len(uids),
            dataset,
            offset,
        )
        if diagnose:
            cand = diagnose_offset(anchor, uids, dataset_ids)
            info["offset_diagnosis"] = cand
            top = cand[0]
            logging.warning(
                "    [anchor] best candidate: dataset=%r "
                "(ds_id=%d, offset=%d) -> %.1f%% coverage",
                top["dataset"],
                top["ds_id"],
                top["offset"],
                100 * top["coverage"],
            )
            for c in cand[:4]:
                logging.info(
                    "    [anchor]   %-24s offset=%-12d %5.1f%%",
                    c["dataset"],
                    c["offset"],
                    100 * c["coverage"],
                )
    else:
        logging.info(
            "    [anchor] coverage %.1f%% (%d/%d rows) | dataset=%r " "offset=%d",
            100 * cov,
            int(found.sum()),
            len(uids),
            dataset,
            offset,
        )

    hard = np.full(len(uids), -1, dtype=np.int64)
    if found.any():
        hard[found] = np.argmax(anchor["q"][pos[found]], axis=1)
        usage = np.bincount(hard[found], minlength=anchor["K"]) / int(found.sum())
        info["cluster_usage"] = usage.tolist()
        empty = [k for k in range(anchor["K"]) if usage[k] == 0]
        if empty:
            logging.warning("    [anchor] clusters %s hold no rows on this " "split", empty)
        info["empty_clusters"] = empty
    return hard, found, info


# ─────────────────────────────────────────────────────────────────────────────
# Cluster x stratum grids
# ─────────────────────────────────────────────────────────────────────────────
def _train_zero_by_stratum(train_targets, col, strat_channel=0):
    """MAE of the zero predictor on TRAIN, within each |target| stratum.

    Same convention as `_stratified`: the baseline is fitted on the train split
    and stratified by the same channel, so a cell's skill is comparable with the
    stratified table's. Strata with no train rows give NaN and blank the row
    rather than borrowing a baseline from elsewhere.
    """
    t = np.asarray(train_targets, dtype=float)
    if t.ndim != 2 or col >= t.shape[1]:
        return None
    ok = np.isfinite(t).all(axis=1)
    t = t[ok]
    if len(t) == 0:
        return None
    idx = _bin_index(t[:, strat_channel], scheme="target")
    out = np.full(len(ABS_TARGET_LABELS), np.nan)
    for i in range(len(ABS_TARGET_LABELS)):
        m = idx == i
        if m.any():
            out[i] = float(np.mean(np.abs(t[m, col])))
    missing = [ABS_TARGET_LABELS[i] for i in range(len(out)) if not np.isfinite(out[i])]
    if missing:
        logging.warning(
            "    [cluster] no TRAIN rows in stratum/strata %s — "
            "those rows have no train-anchored baseline",
            missing,
        )
    return out


def cluster_stratum_grids(test, train, hard, n_clusters, col, strat_channel=0):
    """(skill, mae, n_subjects, n_segments), each shaped (n_strata, K).

    skill = 1 - MAE_test(cell) / MAE_zero_train(stratum), the same
    train-anchored definition the stratified table uses.
    """
    zero_train = _train_zero_by_stratum(train["targets"], col, strat_channel)
    if zero_train is None:
        return None

    p, t = test["preds"], test["targets"]
    subjs = np.asarray(test["subjs"])
    strat = _bin_index(t[:, strat_channel], scheme="target")
    n_strata = len(ABS_TARGET_LABELS)

    skill = np.full((n_strata, n_clusters), np.nan)
    mae = np.full((n_strata, n_clusters), np.nan)
    n_sub = np.zeros((n_strata, n_clusters), dtype=int)
    n_seg = np.zeros((n_strata, n_clusters), dtype=int)

    for i in range(n_strata):
        base = zero_train[i]
        for k in range(n_clusters):
            m = (strat == i) & (hard == k)
            n = int(m.sum())
            n_seg[i, k] = n
            if n == 0:
                continue
            n_sub[i, k] = int(np.unique(subjs[m]).size)
            cell = _mae(p[m, col], t[m, col])
            mae[i, k] = cell
            if np.isfinite(base) and base > 1e-9:
                skill[i, k] = 1.0 - cell / base
    return {
        "skill": skill,
        "mae": mae,
        "n_subjects": n_sub,
        "n_segments": n_seg,
        "zero_train": zero_train,
    }


def _diverging_cmap():
    """Teal / white / brick, centred on zero — skill has a real zero crossing.

    positive beats the train zero predictor, negative loses to it.
    """
    palette = _colors()
    return LinearSegmentedColormap.from_list(
        "skill",
        [
            (0.0, "#A03A32"),
            (0.35, palette.get("spr", "#B4544A")),
            (0.5, "#F7F4F2"),
            (0.65, _stratum_colors()[0]),
            (1.0, "#1F6F5C"),
        ],
    )


def _sequential_cmap():
    """Pale to dark brick.

    MAE is bounded below at 0 and lower is simply better, so it takes a single-hue ramp rather than
    a diverging one.
    """
    return LinearSegmentedColormap.from_list(
        "mae", ["#F7F4F2", "#E8C4BC", "#D08878", "#B4544A", "#8E2F28"]
    )


def _grid_heatmap(
    values,
    n_sub,
    n_seg,
    row_labels,
    col_labels,
    out_dir,
    stem,
    *,
    kind="skill",
    vlim=None,
    cbar_label=None,
    png=False,
):
    """Rounded-cell heatmap, clusters on x (labelled along the bottom), strata on y.

    No title and no formula subtitle — both belong in the caption.

    Cell annotation is the value over the SUBJECT count: segments are
    pseudo-replicated within a subject, so a segment count reads as far stronger
    evidence than it is.
    """
    values = np.asarray(values, dtype=float)
    n_sub = np.asarray(n_sub)
    n_seg = np.asarray(n_seg)
    n_rows, n_cols = values.shape
    if not n_rows or not n_cols:
        return None
    palette = _colors()

    if kind == "skill":
        if vlim is None:
            ok = np.isfinite(values) & (n_sub >= MIN_CELL_SUBJECTS)
            pool = np.abs(values[ok]) if ok.any() else np.abs(values[np.isfinite(values)])
            vlim = float(np.max(pool)) if pool.size else 0.5
            vlim = max(vlim, 0.1)
        norm = Normalize(vmin=-vlim, vmax=vlim)
        cmap = _diverging_cmap()
        cbar_label = cbar_label or "skill"
        fmt = "{:+.2f}"
    else:
        ok = np.isfinite(values) & (n_sub >= MIN_CELL_SUBJECTS)
        pool = values[ok] if ok.any() else values[np.isfinite(values)]
        vmax = float(np.max(pool)) if pool.size else 1.0
        norm = Normalize(vmin=0.0, vmax=max(vmax, 1e-6))
        cmap = _sequential_cmap()
        cbar_label = cbar_label or "MAE (mmHg)"
        fmt = "{:.1f}"

    longest = max((len(str(label)) for label in row_labels), default=0)
    left_pad = 0.9 + 0.062 * longest
    fig, ax = plt.subplots(figsize=(1.15 * n_cols + left_pad, 0.70 * n_rows + 1.1))

    pad = 0.06
    for i in range(n_rows):
        for j in range(n_cols):
            v = values[i, j]
            empty = n_seg[i, j] == 0
            face = "#EDEDED" if (empty or not np.isfinite(v)) else cmap(norm(v))
            ax.add_patch(
                FancyBboxPatch(
                    (j - 0.5 + pad, i - 0.5 + pad),
                    1 - 2 * pad,
                    1 - 2 * pad,
                    boxstyle="round,pad=0,rounding_size=0.13",
                    linewidth=0,
                    facecolor=face,
                    mutation_aspect=1.0,
                )
            )
            if empty:
                ax.text(j, i, "\u2014", ha="center", va="center", fontsize=10, color="#9A9A9A")
                continue
            if not np.isfinite(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=9, color="#9A9A9A")
                continue
            lum = abs(norm(v) - 0.5) * 2 if kind == "skill" else norm(v)
            txt_c = "#FFFFFF" if lum > 0.55 else palette.get("fg", "#000000")
            low = n_sub[i, j] < MIN_CELL_SUBJECTS
            ax.text(
                j,
                i - 0.14,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=txt_c,
            )
            ax.text(
                j,
                i + 0.24,
                f"n={n_sub[i, j]}" + ("\u2020" if low else ""),
                ha="center",
                va="center",
                fontsize=9.5,
                color=txt_c,
                alpha=0.9,
            )

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.xaxis.set_ticks_position("bottom")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=9.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.030, pad=0.02)
    cb.set_label(cbar_label, fontsize=9)
    cb.ax.tick_params(labelsize=8.5)
    cb.outline.set_visible(False)
    return _save_fig(fig, out_dir, stem, png=png)


def plot_cluster_stratum(
    test,
    train,
    chans,
    out_dir,
    name,
    *,
    anchor,
    dataset=None,
    dataset_ids=None,
    min_coverage=ANCHOR_MIN_COVERAGE,
    png=False,
):
    """Per-cluster skill and MAE heatmaps, one pair per channel.

    Returns {"info": join diagnostics, "grids": ..., "figures": ...} or None
    when the anchor cannot be joined.
    """
    del name  # same signature as the other plot_* entry points
    hard, found, info = assign_clusters(
        test["uids"], anchor, dataset=dataset, dataset_ids=dataset_ids, min_coverage=min_coverage
    )
    if not found.any():
        logging.warning(
            "    [cluster] anchor matched no test rows — " "per-cluster figures skipped"
        )
        return None

    n_clusters = anchor["K"]
    col_labels = [f"C{k+1}" for k in range(n_clusters)]
    row_labels = list(ABS_TARGET_LABELS)
    figures, grids = {}, {}

    for col, ch in enumerate(chans):
        g = cluster_stratum_grids(test, train, hard, n_clusters, col)
        if g is None:
            logging.warning("    [cluster] no usable TRAIN targets for %s — " "skipping", ch)
            continue
        figures[ch] = {
            "skill": str(
                _grid_heatmap(
                    g["skill"],
                    g["n_subjects"],
                    g["n_segments"],
                    row_labels,
                    col_labels,
                    out_dir,
                    f"cluster_stratum_skill_{ch}",
                    kind="skill",
                    png=png,
                )
            ),
            "mae": str(
                _grid_heatmap(
                    g["mae"],
                    g["n_subjects"],
                    g["n_segments"],
                    row_labels,
                    col_labels,
                    out_dir,
                    f"cluster_stratum_mae_{ch}",
                    kind="mae",
                    png=png,
                )
            ),
        }
        grids[ch] = {
            "rows": row_labels,
            "clusters": col_labels,
            "skill": [[None if not np.isfinite(v) else float(v) for v in r] for r in g["skill"]],
            "mae": [[None if not np.isfinite(v) else float(v) for v in r] for r in g["mae"]],
            "n_subjects": g["n_subjects"].tolist(),
            "n_segments": g["n_segments"].tolist(),
            "mae_zero_train_by_stratum": [
                None if not np.isfinite(v) else float(v) for v in g["zero_train"]
            ],
        }

    return {"info": info, "grids": grids, "figures": figures}


# ─────────────────────────────────────────────────────────────────────────────
# Entry points
# ─────────────────────────────────────────────────────────────────────────────
def report_run(
    run_dir,
    name=None,
    out_dir=None,
    channels=None,
    n_boot=1000,
    seed=42,
    png=False,
    plots=True,
    color_by=COLOR_BY_MODES,
    baseline_stat="mean",
    ba_variants=(True, False),
    ba_combined=True,
    max_points=200_000,
    test_npz="test_predictions.npz",
    train_npz="train_predictions.npz",
    anchor=None,
    anchor_dataset=None,
    anchor_root=None,
    anchor_min_coverage=ANCHOR_MIN_COVERAGE,
    meta=None,
):
    """Full report for ONE run directory. Returns the record dict.

    `meta`: optional dict of test-row-aligned arrays (age, sbp, dbp); when
    given, mae_violin_by_group.pdf is written too. Omitted => unchanged output.

    Writes into `out_dir` (default: run_dir):
        stratified_<channel>.tex               LaTeX table, skill anchored to TRAIN
        report.json                            every number in the table
        bland_altman_<channel>_by_target.pdf   coloured by |reference| stratum
        bland_altman_<channel>_by_pred.pdf     coloured by |prediction| stratum
        skill_by_stratum.pdf
        coverage_<channel>.pdf
        cluster_stratum_skill_<channel>.pdf    (only with --anchor)
        cluster_stratum_mae_<channel>.pdf      (only with --anchor)

    `anchor` is the clustering export (anchor.npz). This model has no gate, so
    cluster identity is joined in from that file on uid. `anchor_dataset` names
    the dataset the run was trained on, which fixes the uid offset into the
    merged keyspace; it is inferred from the run path when omitted.

    `color_by` defaults to BOTH colourings; the metrics are computed once and
    reused, so the second colouring costs one extra scatter per channel rather
    than a second bootstrap.
    """
    _init_style()
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else default_out_dir(run_dir)
    name = name or run_name(run_dir)
    logging.info("[%s] %s", name, run_dir)

    test = _load_npz(run_dir / test_npz)
    train = _load_npz(run_dir / train_npz)  # REQUIRED — baselines come from it

    if test["preds"].shape[1] != train["preds"].shape[1]:
        raise ValueError(
            f"{name}: test has {test['preds'].shape[1]} channels, "
            f"train has {train['preds'].shape[1]}"
        )
    chans = _resolve_channels(test, train, channels, test["preds"].shape[1])
    logging.info(
        "    test n=%d | train n=%d | channels=%s | out=%s",
        len(test["preds"]),
        len(train["preds"]),
        chans,
        out_dir,
    )

    rows = _stratified(test, train, chans, n_boot, seed)

    record = {
        "name": name,
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "channels": chans,
        "baseline_source": "train_predictions.npz (stratified by |target|)",
        "target_strata": {"edges": list(ABS_TARGET_EDGES), "labels": list(ABS_TARGET_LABELS)},
        "pred_strata": {"edges": list(ABS_PRED_EDGES), "labels": list(ABS_PRED_LABELS)},
        "pred_stratum_occupancy": _pred_stratum_occupancy(test, chans),
        "n_test": int(len(test["preds"])),
        "n_train": int(len(train["preds"])),
        "rows": rows,
    }

    tex_paths = []
    for ch in chans:
        tex_paths.append(
            str(
                write_latex(
                    rows,
                    out_dir / f"stratified_{ch}.tex",
                    ch,
                    name=name,
                    label=f"tab:{name.replace('/', '_')}_{ch}",
                )
            )
        )
    record["tex"] = tex_paths

    if plots:
        ba = plot_bland_altman(
            test,
            train,
            chans,
            out_dir,
            name,
            png=png,
            color_by=color_by,
            baseline_stat=baseline_stat,
            variants=ba_variants,
            combined=ba_combined,
            max_points=max_points,
            seed=seed,
        )
        ae = plot_abs_error_vs_abs_delta(
            test, chans, out_dir, name, color_by=color_by, max_points=max_points, seed=seed, png=png
        )
        record["figures"] = {
            "bland_altman": {cb: [str(p) for p in ps] for cb, ps in ba.items()},
            "abs_error_vs_abs_delta": {cb: [str(p) for p in ps] for cb, ps in ae.items()},
            "skill_by_stratum": str(plot_skill_by_stratum(rows, chans, out_dir, name, png=png)),
            "coverage": str(plot_cp_by_stratum(rows, chans, out_dir, name, png=png)),
        }
        if meta is not None:
            record["figures"]["mae_violin_by_group"] = str(
                plot_mae_violin_by_group(test, meta, chans, out_dir, name, png=png)
            )

        if anchor is not None:
            ds = anchor_dataset or infer_anchor_dataset(run_dir)
            if ds is None:
                logging.warning(
                    "    [anchor] could not infer the dataset from "
                    "%s — assuming the merged keyspace (offset 0). "
                    "Pass --anchor_dataset if the join comes back "
                    "empty.",
                    run_dir,
                )
            ids = load_merged_dataset_ids(anchor_root) if anchor_root else None
            cl = plot_cluster_stratum(
                test,
                train,
                chans,
                out_dir,
                name,
                anchor=anchor,
                dataset=ds,
                dataset_ids=ids,
                min_coverage=anchor_min_coverage,
                png=png,
            )
            if cl is not None:
                record["cluster_anchor"] = cl["info"]
                record["cluster_stratum"] = cl["grids"]
                record["figures"]["cluster_stratum"] = cl["figures"]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=float)

    pooled = next(r for r in rows if r["bin"] == "all")[chans[0]]
    logging.info(
        "    POOLED %s | MAE %.2f [%.2f, %.2f] | skill vs train-zero " "%+.3f | BHS %s",
        chans[0],
        pooled["mae_model"],
        pooled["mae_ci_lo"],
        pooled["mae_ci_hi"],
        pooled["skill_vs_zero"],
        pooled["bhs_grade"],
    )
    occ = record["pred_stratum_occupancy"][chans[0]]
    logging.info(
        "    pred strata %s: %s", chans[0], "  ".join(f"{k} {v*100:.0f}%" for k, v in occ.items())
    )
    return record


def discover_runs(run_dir):
    """Find every reportable run under `run_dir`.

    A reportable run is a directory holding BOTH `test_predictions.npz` and
    `train_predictions.npz` — the baselines come from the train split, so a
    run without one (zero-shot) cannot be reported under this convention and is
    listed as skipped rather than raising mid-batch.

    `run_dir` may be a single run or any ancestor of several: the experiment
    directory, or the root holding all of them. `plots` is excluded from the
    search so a previous invocation's outputs are never re-reported.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise NotADirectoryError(run_dir)

    if (run_dir / "test_predictions.npz").exists():
        found = [run_dir]
    else:
        found = [
            p.parent
            for p in sorted(run_dir.rglob("test_predictions.npz"))
            if "plots" not in p.parts
        ]
        if not found:
            logging.error("no test_predictions.npz anywhere under %s", run_dir)
            return []
        logging.info("found %d run(s) under %s", len(found), run_dir)

    keep, skipped = [], []
    for d in found:
        (keep if (d / "train_predictions.npz").exists() else skipped).append(d)
    for d in skipped:
        logging.warning(
            "skipping %s: no train_predictions.npz (zero-shot?)",
            d.relative_to(run_dir) if d != run_dir else d,
        )
    if skipped:
        logging.info(
            "reporting %d run(s), skipped %d without a train split", len(keep), len(skipped)
        )
    return keep


def report_tree(run_dir, **kw):
    """Report every run under `run_dir`. Returns the list of records."""
    return report_runs(discover_runs(run_dir), **kw)


def report_runs(
    run_dirs,
    channels=None,
    n_boot=1000,
    seed=42,
    png=False,
    plots=True,
    color_by=COLOR_BY_MODES,
    baseline_stat="mean",
    out_dir=None,
    **kw,
):
    """Report several run directories.

    Each run writes to `<exp>/plots/<relative path>` (see default_out_dir), so
    runs never overwrite each other and there is nothing to configure. An
    explicit `out_dir` overrides that, and is therefore only valid for a single
    run — with several it would make every run overwrite the previous one's
    report.json and .tex files.
    """
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    run_dirs = [Path(d) for d in run_dirs]

    if out_dir is not None and len(run_dirs) > 1:
        raise ValueError(
            f"out_dir={out_dir} with {len(run_dirs)} runs would make every run "
            f"overwrite the previous one's report.json and .tex files. Omit it "
            f"to get <exp>/plots/<relative path> per run."
        )

    records = []
    for d in run_dirs:
        try:
            records.append(
                report_run(
                    d,
                    out_dir=out_dir,
                    channels=channels,
                    n_boot=n_boot,
                    seed=seed,
                    png=png,
                    plots=plots,
                    color_by=color_by,
                    baseline_stat=baseline_stat,
                    **kw,
                )
            )
        # logged, not propagated (Google 2.4)  pylint: disable-next=broad-exception-caught
        except Exception as e:
            logging.error("[fail] %s: %s", d, e, exc_info=True)
    return records


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "run_dir",
        type=Path,
        help="A single run directory, or any ancestor of several "
        "(an experiment dir, or the root holding all of "
        "them). Searched for test/train_predictions.npz. "
        "Outputs go to <exp>/plots/<relative path>.",
    )
    ap.add_argument(
        "--out_dir", type=Path, default=None, help="Override the output directory. ONE run only."
    )
    ap.add_argument(
        "--channels",
        nargs="*",
        default=None,
        help="Override channel names (default: from the npz).",
    )
    ap.add_argument(
        "--color_by",
        nargs="*",
        default=list(COLOR_BY_MODES),
        choices=["target", "pred"],
        help="Which colourings to render. Default: both.",
    )
    ap.add_argument(
        "--baseline_stat",
        default="mean",
        choices=["mean", "median", "both", "none"],
        help="Which TRAIN constant to draw beside the zero locus.",
    )
    ap.add_argument(
        "--theme", default=FIGURE_THEME, choices=["white", "dark"], help="figure_config theme."
    )
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--png", action="store_true", help="Also emit PNG previews. PDF is always written."
    )
    ap.add_argument("--no_plots", action="store_true")
    ap.add_argument(
        "--anchor",
        type=Path,
        default=None,
        help="Clustering export (anchor.npz) with 'uids' and "
        "'q_c_z'. Enables the per-cluster skill and MAE "
        "heatmaps; this model has no gate of its own, so "
        "cluster identity is joined in on uid.",
    )
    ap.add_argument(
        "--anchor_dataset",
        default=None,
        choices=sorted(set(SOURCES) | set(MERGED_DATASET_IDS)),
        help="Dataset the run was trained on, which fixes the uid "
        "offset into the merged keyspace. Inferred per run "
        "from the path when omitted — which is what you want "
        "for a tree spanning several cohorts, since this flag "
        "applies to EVERY run it reaches. SOURCES (path "
        "slugs) and MERGED_DATASET_IDS (offset keys) are not "
        "the same set, so both are accepted.",
    )
    ap.add_argument(
        "--anchor_root",
        type=Path,
        default=None,
        help="Preprocessing root holding <all_merged>/"
        "dataset_ids.json, read for the ds_id table. Falls "
        "back to the built-in MERGED_DATASET_IDS.",
    )
    ap.add_argument(
        "--anchor_min_coverage",
        type=float,
        default=ANCHOR_MIN_COVERAGE,
        help="Hit rate below which the join is treated as a wrong "
        "offset and every candidate is reported.",
    )
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    globals()["FIGURE_THEME"] = args.theme
    _init_style(args.theme)

    # Loaded once and shared: the export is large and identical for every run.
    anchor = load_cluster_anchor(args.anchor) if args.anchor else None

    report_tree(
        args.run_dir,
        channels=args.channels,
        n_boot=args.n_boot,
        seed=args.seed,
        png=args.png,
        plots=not args.no_plots,
        color_by=tuple(args.color_by),
        baseline_stat=args.baseline_stat,
        out_dir=args.out_dir,
        anchor=anchor,
        anchor_dataset=args.anchor_dataset,
        anchor_root=args.anchor_root,
        anchor_min_coverage=args.anchor_min_coverage,
    )


if __name__ == "__main__":
    main()
