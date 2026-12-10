"""Subject-subspace sweep: project out the training subjects' mean directions, refit the probe.

Ported from ``latent_leace.py`` (``subject_sweep_case`` and its closed-form
helpers; 22 Oct 2026) without the file I/O. LEACE on one-hot subject identity is degenerate here
(more training subjects per fold than latent dimensions), so per outer fold the training
subjects' mean latents give principal directions (centred across subjects, unweighted) and the
top r of them are projected out, r = 0 .. rank. The paper probe (StandardScaler + Ridge) is then
fit on the projected latent with the fixed alpha and the tuned alpha (GridSearchCV rule: mean
inner GroupKFold(3) R², first best alpha on ties, refit on all training rows). Everything is
computed in closed form from per-fold sufficient statistics (identical to sklearn's scaler +
cholesky ridge; r = 0 reproduces the label probe).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from rce.latent.evaluations.leace.protocol import (
    ALPHA,
    ALPHAS,
    INNER_FOLDS,
    N_FOLDS,
    WINDOW_TXT,
    macro_skill,
)

SWEEP_TARGETS = ["delta_sbp", "delta_dbp", "sbp"]
MAX_R_POINTS = 129  # every r for d <= 128; an even grid of 129 r values above
SWEEP_LEVELS = (0.0, 0.5, 0.9, 1.0)  # fractions of the training between-subject variance tabulated


def sufficient_statistics(latent: np.ndarray, target: np.ndarray) -> dict:
    """Returns the sums a linear fit needs: n, Σx, Σxxᵀ, Σy, Σxy, Σy².

    Args:
        latent: (n, d) rows.
        target: (n,) targets.
    """
    return dict(
        n=len(target),
        sx=latent.sum(0),
        sxx=latent.T @ latent,
        sy=target.sum(),
        sxy=latent.T @ target,
        syy=float(target @ target),
    )


def add_statistics(*statistics: dict) -> dict:
    """Returns the sufficient statistics of the union of disjoint row sets."""
    return {key: sum(part[key] for part in statistics) for key in statistics[0]}


def fit_projected_ridge(
    statistics: dict, projection: np.ndarray, alphas: Sequence[float]
) -> list[tuple[np.ndarray, float]]:
    """Fits StandardScaler + ridge on projected training rows, from their sufficient statistics.

    Args:
        statistics: ``sufficient_statistics`` of the (unprojected) training rows.
        projection: (d, d) symmetric projection applied to the rows before the fit.
        alphas: Ridge penalties.

    Returns:
        One (beta, intercept) per alpha, in the RAW latent space: prediction = intercept + x·beta.
    """
    n = statistics["n"]
    mean_latent, mean_target = statistics["sx"] / n, statistics["sy"] / n
    covariance = statistics["sxx"] / n - np.outer(mean_latent, mean_latent)
    cross_covariance = statistics["sxy"] / n - mean_latent * mean_target
    projected_covariance = projection @ covariance @ projection
    projected_cross = projection @ cross_covariance
    scale = np.sqrt(np.clip(np.diag(projected_covariance), 0, None))
    scale[scale < 10 * np.finfo(float).eps] = 1.0  # sklearn _handle_zeros_in_scale
    gram = n * (projected_covariance / scale[:, None] / scale[None, :])
    rhs = n * (projected_cross / scale)
    fits = []
    for alpha in alphas:
        weights = np.linalg.solve(gram + alpha * np.eye(len(rhs)), rhs)
        beta = projection @ (weights / scale)
        fits.append((beta, mean_target - mean_latent @ beta))
    return fits


def sum_squared_errors(statistics: dict, beta: np.ndarray, intercept: float) -> float:
    """Returns the exact sum of squared errors of y ≈ intercept + x·beta on the given rows."""
    return (
        statistics["syy"]
        - 2 * (intercept * statistics["sy"] + beta @ statistics["sxy"])
        + statistics["n"] * intercept * intercept
        + 2 * intercept * (beta @ statistics["sx"])
        + beta @ statistics["sxx"] @ beta
    )


def total_sum_of_squares(statistics: dict) -> float:
    """Returns Σ(y - ȳ)² of the rows of ``statistics``."""
    return statistics["syy"] - statistics["sy"] ** 2 / statistics["n"]


def subject_sums(latent: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns per-subject row sums (subjects in ``np.unique`` order) and row counts.

    Args:
        latent: (n, d) rows.
        groups: (n,) subject of each row.
    """
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), latent.shape[1]))
    np.add.at(sums, inverse, latent)
    return sums, counts


def between_subject_fraction(subject_means: np.ndarray, directions: np.ndarray) -> float:
    """Returns the share of the subject means' between-subject variance lying in span(directions).

    The variance is unweighted (one point per subject) and centred across subjects.

    Args:
        subject_means: (subjects, d) mean latent of each subject.
        directions: (d, r) orthonormal directions.
    """
    centred = subject_means - subject_means.mean(0)
    total = (centred**2).sum()
    return float(((centred @ directions) ** 2).sum() / total) if total > 0 else float("nan")


def subject_sum_of_squares(
    heldout_latent: np.ndarray, groups: np.ndarray, projection: np.ndarray
) -> tuple[float, float]:
    """Returns (between-subject SS, total SS) of the projected held-out latent, row-weighted.

    Absolute amounts, not the 'R² subj' ratio: these latents are near low-rank, so the top
    subject-mean directions also hold most of the within-subject variance and the ratio stays
    ~0.4 after 99.8 % of the between-subject variance is gone (checked 22 Oct 2026).

    Args:
        heldout_latent: (n, d) held-out rows (raw space).
        groups: (n,) subject of each row.
        projection: (d, d) projection applied before the sums.
    """
    projected = heldout_latent @ projection
    projected = projected - projected.mean(0)
    sums, counts = subject_sums(projected, groups)
    return float(((sums**2) / counts[:, None]).sum()), float((projected**2).sum())


def subject_sweep_run(
    latent: np.ndarray,
    labels: dict[str, np.ndarray],
    groups: np.ndarray,
    targets: Optional[list[str]] = None,
    n_folds: int = N_FOLDS,
    alpha: float = ALPHA,
    alphas: np.ndarray = ALPHAS,
    max_r_points: int = MAX_R_POINTS,
    tag: str = "",
    log: Callable[[str], None] = print,
) -> dict:
    """Runs the subject-subspace sweep on one latent (``latent_leace.subject_sweep_case``).

    The latent is centred over all rows first (a shift only: every fit is affine-invariant to it;
    it keeps the sufficient statistics exact), then each target uses its own finite rows.

    Args:
        latent: (N, D) float64 latent rows.
        labels: Label arrays of length N (NaN where missing); needs every target and
            ``delta_sbp`` (the macro-skill strata).
        groups: (N,) subject key of each row.
        targets: Probed labels (default ``SWEEP_TARGETS``).
        n_folds: Outer GroupKFold folds.
        alpha: Ridge alpha of the fixed probe.
        alphas: Alpha grid of the tuned probe.
        max_r_points: Most r values evaluated (an even grid above it).
        tag: Case name prefixed to the progress lines.
        log: Receives one progress line per target.

    Returns:
        ``{"n", "d", "n_subj", "targets"}``; ``targets[target]`` holds the r grid, the rank per
        fold, the between-subject variance removed (train / held-out) and left (held-out), the
        median tuned alpha and, per probe (fixed / tuned), fold-mean R², fold SD, pooled R² and
        macro skill per r, under the keys of the original cache.
    """
    from sklearn.model_selection import GroupKFold

    targets = SWEEP_TARGETS if targets is None else targets
    latent = latent - latent.mean(0)
    dimension = latent.shape[1]
    result = {
        "n": int(len(latent)),
        "d": int(dimension),
        "n_subj": int(len(np.unique(groups))),
        "targets": {},
    }
    for target in targets:
        finite = np.isfinite(labels[target])
        rows, y, row_groups = latent[finite], labels[target][finite], groups[finite]
        delta_sbp = labels["delta_sbp"][finite]
        folds = list(GroupKFold(n_folds).split(rows, y, row_groups))
        # principal directions of the training subjects' mean latents, per fold
        fold_bases, ranks = [], []
        for train, _ in folds:
            sums, counts = subject_sums(rows[train], row_groups[train])
            means = sums / counts[:, None]
            _, singular_values, right_vectors = np.linalg.svd(
                means - means.mean(0), full_matrices=False
            )
            rank = int((singular_values > singular_values[0] * 1e-10).sum())
            fold_bases.append((right_vectors[:rank].T, means, singular_values[:rank] ** 2))
            ranks.append(rank)
        r_max = min(min(ranks), dimension)
        r_grid = sorted(
            set(np.round(np.linspace(0, r_max, min(r_max + 1, max_r_points))).astype(int).tolist())
        )
        sse = {probe: np.zeros(len(r_grid)) for probe in ("fixed", "tuned")}
        fold_r2 = {probe: np.zeros((len(folds), len(r_grid))) for probe in ("fixed", "tuned")}
        frac_train, frac_heldout, between_left, total_left, alpha_selected = (
            np.zeros((len(folds), len(r_grid))) for _ in range(5)
        )
        # held-out predictions, pooled over folds
        prediction = {probe: np.zeros((len(r_grid), len(y))) for probe in ("fixed", "tuned")}
        for i, (train, test) in enumerate(folds):
            directions, _, explained = fold_bases[i]
            stats_train = sufficient_statistics(rows[train], y[train])
            stats_test = sufficient_statistics(rows[test], y[test])
            inner = list(GroupKFold(INNER_FOLDS).split(rows[train], y[train], row_groups[train]))
            parts = [sufficient_statistics(rows[train][part], y[train][part]) for _, part in inner]
            sums_test, counts_test = subject_sums(rows[test], row_groups[test])
            means_test = sums_test / counts_test[:, None]
            between_intact, total_intact = subject_sum_of_squares(
                rows[test], row_groups[test], np.eye(dimension)
            )
            for j, r in enumerate(r_grid):
                removed = directions[:, :r]
                projection = np.eye(dimension) - removed @ removed.T
                frac_train[i, j] = float(explained[:r].sum() / explained.sum())
                frac_heldout[i, j] = between_subject_fraction(means_test, removed) if r else 0.0
                between_r, total_r = subject_sum_of_squares(
                    rows[test], row_groups[test], projection
                )
                between_left[i, j] = between_r / between_intact
                total_left[i, j] = total_r / total_intact
                # tuned: GridSearchCV(scoring r2) = mean inner-fold R², first best alpha on ties,
                # refit on all training rows
                inner_r2 = np.zeros(len(alphas))
                for k in range(INNER_FOLDS):
                    fits = fit_projected_ridge(
                        add_statistics(*[parts[m] for m in range(INNER_FOLDS) if m != k]),
                        projection,
                        alphas,
                    )
                    inner_r2 += (
                        np.array(
                            [
                                1
                                - sum_squared_errors(parts[k], beta, intercept)
                                / total_sum_of_squares(parts[k])
                                for beta, intercept in fits
                            ]
                        )
                        / INNER_FOLDS
                    )
                best = int(np.argmax(inner_r2))
                alpha_selected[i, j] = alphas[best]
                for probe, probe_alpha in (("fixed", alpha), ("tuned", alphas[best])):
                    ((beta, intercept),) = fit_projected_ridge(
                        stats_train, projection, [probe_alpha]
                    )
                    error = sum_squared_errors(stats_test, beta, intercept)
                    prediction[probe][j, test] = intercept + rows[test] @ beta
                    sse[probe][j] += error
                    fold_r2[probe][i, j] = 1 - error / total_sum_of_squares(stats_test)
        sst_all = float(((y - y.mean()) ** 2).sum())
        result["targets"][target] = {
            "r": r_grid,
            "rank_per_fold": ranks,
            "frac_removed_train": frac_train.mean(0).tolist(),
            "frac_removed_heldout": frac_heldout.mean(0).tolist(),
            "between_left_heldout": between_left.mean(0).tolist(),
            "total_left_heldout": total_left.mean(0).tolist(),
            "alpha_tuned_median": np.median(alpha_selected, 0).tolist(),
            **{f"r2_fold_{probe}": fold_r2[probe].mean(0).tolist() for probe in fold_r2},
            **{f"r2_sd_{probe}": fold_r2[probe].std(0, ddof=1).tolist() for probe in fold_r2},
            **{f"r2_pooled_{probe}": (1 - sse[probe] / sst_all).tolist() for probe in sse},
            **{
                f"macro_skill_{probe}": [
                    macro_skill(y, prediction[probe][j], delta_sbp) for j in range(len(r_grid))
                ]
                for probe in prediction
            },
        }
        summary = result["targets"][target]
        log(
            f"  {tag} {target:10s} r 0..{r_grid[-1]}  fixed R² {summary['r2_fold_fixed'][0]:+.3f}"
            f" -> {summary['r2_fold_fixed'][-1]:+.3f} | tuned {summary['r2_fold_tuned'][0]:+.3f}"
            f" -> {summary['r2_fold_tuned'][-1]:+.3f} | held-out between left "
            f"{summary['between_left_heldout'][-1]:.3f}, total left "
            f"{summary['total_left_heldout'][-1]:.3f}"
        )
    return result


def sweep_table_rows(results: list[dict]) -> list[dict]:
    """Returns the ``subject_sweep.csv`` rows: each target at 0 / 50 / 90 / 100 % removed.

    Args:
        results: Case results, each ``subject_sweep_run``'s dict plus ``cohort``, ``name`` and
            ``window``.
    """
    rows = []
    for result in results:
        for target, sweep in result["targets"].items():
            fraction = np.array(sweep["frac_removed_train"])
            for level in SWEEP_LEVELS:
                # fraction tops out just below 1.0: argmax of an all-False mask would give r = 0
                reached = fraction >= level - 1e-9
                if level == 0:
                    j = 0
                else:
                    j = int(np.argmax(reached)) if reached.any() else len(fraction) - 1
                rows.append(
                    dict(
                        cohort=result["cohort"],
                        case=result["name"],
                        window=WINDOW_TXT[result["window"]],
                        d=result["d"],
                        target=target,
                        level=level,
                        r=sweep["r"][j],
                        frac_train=fraction[j],
                        frac_heldout=sweep["frac_removed_heldout"][j],
                        between_left_heldout=sweep["between_left_heldout"][j],
                        total_left_heldout=sweep["total_left_heldout"][j],
                        r2_fixed=sweep["r2_fold_fixed"][j],
                        r2_fixed_sd=sweep["r2_sd_fixed"][j],
                        r2_tuned=sweep["r2_fold_tuned"][j],
                        r2_tuned_sd=sweep["r2_sd_tuned"][j],
                        macro_skill_fixed=sweep["macro_skill_fixed"][j],
                        macro_skill_tuned=sweep["macro_skill_tuned"][j],
                        alpha_tuned=sweep["alpha_tuned_median"][j],
                    )
                )
    return rows


def sweep_table(results: list[dict]) -> pd.DataFrame:
    """Returns the subject-sweep table (``latent_leace.sweep_table`` without the csv write)."""
    return pd.DataFrame(sweep_table_rows(results))
