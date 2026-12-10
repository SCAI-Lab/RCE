"""LEACE concept erasure inside subject-disjoint folds, then ridge probes of the erased latent.

Ported from ``latent_leace.py`` (``leace_case``, ``long_table``,
``macro_skill``; 22-24 Oct 2026) without the file I/O. Protocol per target: rows with a finite
target; GroupKFold(5) over subjects (the label probe's folds); per fold and concept a LEACE eraser
fit on the training subjects' rows (concept columns z-scored on those rows), applied to training
and held-out rows; StandardScaler + Ridge(alpha=10) on the erased training rows (fixed probe) and
the tuned probe (GridSearchCV over ``ALPHAS``, inner GroupKFold(3) over the training subjects,
scoring R², refit on all training rows). Concept ``none`` is no erasure (= the label probe).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from rce.latent.evaluations.leace.eraser import apply, fit_eraser

N_FOLDS = 5  # fig_latent_heatmaps.N_FOLDS
ALPHA = 10.0  # fig_latent_heatmaps.ALPHA, the fixed-alpha probe
ALPHAS = np.logspace(-1, 7, 9)  # fig_latent_pulse_focus.ALPHAS, the tuned probe's grid
INNER_FOLDS = 3  # inner GroupKFold of the tuned probe
STRATA = (0, 20, 40, 60, np.inf)  # |ΔSBP| strata of the macro skill (mmHg)
SUBJECT_LABELS = [
    "age",
    "baseline_sbp",
    "baseline_dbp",
    "bmi",
    "height",
    "weight",
]  # fig_latent_heatmaps.SUBJ_LABELS, constant per subject
WINDOW_TXT = {"3peak": "3-peak", "10s": "10 s"}  # fig_latent_heatmaps.WINDOW_TXT

CONCEPTS = {
    "none": [],
    "delta_sbp": ["delta_sbp"],
    "sbp": ["sbp"],
    "baseline_bp": ["baseline_sbp", "baseline_dbp"],
    "demographics": ["age", "bmi", "height", "weight"],
    "subject_level": list(SUBJECT_LABELS),
}
CONCEPT_TXT = {
    "none": "no erasure",
    "delta_sbp": "ΔSBP",
    "sbp": "SBP",
    "baseline_bp": "baseline BP",
    "demographics": "demographics",
    "subject_level": "all subject-level",
}
TARGETS = ["delta_sbp", "delta_dbp", "sbp", "dbp", "baseline_sbp", "age"]


def macro_skill(target: np.ndarray, prediction: np.ndarray, delta_sbp: np.ndarray) -> float:
    """Returns the macro skill: mean over non-empty |ΔSBP| strata of 1 - MAE(pred) / MAE(zero).

    Args:
        target: Target values (the zero predictor predicts 0 for every row).
        prediction: Predictions for the same rows.
        delta_sbp: ΔSBP of the rows, which defines the strata.

    Returns:
        The macro skill, NaN when no stratum has rows and a non-zero zero-predictor MAE.
    """
    skills = []
    for low, high in zip(STRATA[:-1], STRATA[1:]):
        in_stratum = (np.abs(delta_sbp) >= low) & (np.abs(delta_sbp) < high)
        zero_mae = np.abs(target[in_stratum]).mean() if in_stratum.any() else 0.0
        if in_stratum.any() and zero_mae > 0:
            skills.append(
                1.0 - np.abs(prediction[in_stratum] - target[in_stratum]).mean() / zero_mae
            )
    return float(np.mean(skills)) if skills else float("nan")


def _r2(target: np.ndarray, prediction: np.ndarray) -> float:
    """R² of ``prediction`` against ``target`` relative to the target's own mean."""
    return 1 - ((target - prediction) ** 2).sum() / ((target - target.mean()) ** 2).sum()


def leace_run(
    latent: np.ndarray,
    labels: dict[str, np.ndarray],
    groups: np.ndarray,
    concepts: Optional[dict[str, list[str]]] = None,
    targets: Optional[list[str]] = None,
    n_folds: int = N_FOLDS,
    alpha: float = ALPHA,
    alphas: np.ndarray = ALPHAS,
    tag: str = "",
    log: Callable[[str], None] = print,
) -> dict:
    """Runs LEACE erasure + subject-disjoint fixed and tuned ridge probes on one latent.

    Args:
        latent: (N, D) float64 latent rows.
        labels: Label arrays of length N (NaN where missing); needs every target and every
            concept column.
        groups: (N,) subject key of each row.
        concepts: Concept name -> label columns erased together (default ``CONCEPTS``).
        targets: Probed labels (default ``TARGETS``); a target with fewer than ``n_folds``
            subjects or zero variance is skipped.
        n_folds: Outer GroupKFold folds.
        alpha: Ridge alpha of the fixed probe.
        alphas: Alpha grid of the tuned probe.
        tag: Case name prefixed to the progress lines.
        log: Receives one progress line per target and concept.

    Returns:
        ``{"n", "d", "n_subj", "concepts"}``; ``concepts[concept]`` holds per target ``r2_fold``,
        ``sd``, ``r2_pooled``, ``n``, ``erasure`` (per fold: kept columns, rows fit, rank) and
        ``r2_fold_tuned``, ``sd_tuned``, ``r2_pooled_tuned``, ``alpha_tuned`` (per fold), as
        ``latent_leace.leace_case`` stores them.
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    concepts = CONCEPTS if concepts is None else concepts
    targets = TARGETS if targets is None else targets
    result = {
        "n": int(len(latent)),
        "d": int(latent.shape[1]),
        "n_subj": int(len(np.unique(groups))),
        "concepts": {},
    }
    erasers = {}  # (concept, train-row hash) -> eraser: targets sharing a mask share folds
    for target in targets:
        target_all = labels[target]
        finite = np.isfinite(target_all)
        latent_rows, y, row_groups = latent[finite], target_all[finite], groups[finite]
        if len(np.unique(row_groups)) < n_folds or y.std() == 0:
            continue
        folds = list(GroupKFold(n_folds).split(latent_rows, y, row_groups))
        for concept, columns in concepts.items():
            concept_matrix = (
                np.stack([labels[column][finite] for column in columns], 1) if columns else None
            )
            scores, prediction, erasure_info = [], np.zeros(len(y)), []
            scores_tuned, prediction_tuned, alpha_tuned = [], np.zeros(len(y)), []
            for train, test in folds:
                assert not np.intersect1d(row_groups[train], row_groups[test]).size
                if columns:
                    key = (concept, hash(np.flatnonzero(finite)[train].tobytes()))
                    if key not in erasers:
                        erasers[key] = fit_eraser(latent_rows[train], concept_matrix[train])
                    eraser, info = erasers[key]
                    erasure_info.append(dict(info, cols=[columns[j] for j in info["cols"]]))
                    latent_train = apply(eraser, latent_rows[train])
                    latent_test = apply(eraser, latent_rows[test])
                else:
                    latent_train, latent_test = latent_rows[train], latent_rows[test]
                model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(
                    latent_train, y[train]
                )
                prediction[test] = model.predict(latent_test)
                y_test = y[test]
                scores.append(_r2(y_test, prediction[test]))
                tuned = GridSearchCV(
                    make_pipeline(StandardScaler(), Ridge()),
                    {"ridge__alpha": alphas},
                    cv=GroupKFold(INNER_FOLDS),
                    scoring="r2",
                ).fit(latent_train, y[train], groups=row_groups[train])
                prediction_tuned[test] = tuned.predict(latent_test)
                alpha_tuned.append(float(tuned.best_params_["ridge__alpha"]))
                scores_tuned.append(_r2(y_test, prediction_tuned[test]))
            concept_result = result["concepts"].setdefault(
                concept,
                {
                    "r2_fold": {},
                    "sd": {},
                    "r2_pooled": {},
                    "n": {},
                    "erasure": {},
                    "r2_fold_tuned": {},
                    "sd_tuned": {},
                    "r2_pooled_tuned": {},
                    "alpha_tuned": {},
                },
            )
            concept_result["r2_fold_tuned"][target] = float(np.mean(scores_tuned))
            concept_result["sd_tuned"][target] = float(np.std(scores_tuned, ddof=1))
            concept_result["r2_pooled_tuned"][target] = float(_r2(y, prediction_tuned))
            concept_result["alpha_tuned"][target] = alpha_tuned
            concept_result["r2_fold"][target] = float(np.mean(scores))
            concept_result["sd"][target] = float(np.std(scores, ddof=1))
            concept_result["r2_pooled"][target] = float(_r2(y, prediction))
            concept_result["n"][target] = int(len(y))
            if erasure_info:
                concept_result["erasure"][target] = erasure_info
            log(
                f"  {tag}  {target:13s} erase {concept:14s} R² {np.mean(scores):+.3f} "
                f"± {np.std(scores, ddof=1):.3f} | tuned {np.mean(scores_tuned):+.3f} "
                f"± {np.std(scores_tuned, ddof=1):.3f} (alpha {np.median(alpha_tuned):g})"
            )
    return result


def long_table_rows(results: list[dict]) -> list[dict]:
    """Returns one row per (case, erased concept, target), the columns of ``leace_long.csv``.

    Args:
        results: Case results, each ``leace_run``'s dict plus ``cohort``, ``name`` and
            ``window``.
    """
    rows = []
    for result in results:
        for concept, concept_result in result["concepts"].items():
            for target in concept_result["r2_fold"]:
                erasure = concept_result["erasure"].get(target, [])
                alpha_tuned = concept_result.get("alpha_tuned", {})
                rows.append(
                    dict(
                        cohort=result["cohort"],
                        case=result["name"],
                        window=WINDOW_TXT[result["window"]],
                        d=result["d"],
                        n=concept_result["n"][target],
                        n_subj=result["n_subj"],
                        erased=concept,
                        target=target,
                        r2_fold=concept_result["r2_fold"][target],
                        r2_sd=concept_result["sd"][target],
                        r2_pooled=concept_result["r2_pooled"][target],
                        r2_fold_tuned=concept_result.get("r2_fold_tuned", {}).get(target, np.nan),
                        r2_sd_tuned=concept_result.get("sd_tuned", {}).get(target, np.nan),
                        r2_pooled_tuned=concept_result.get("r2_pooled_tuned", {}).get(
                            target, np.nan
                        ),
                        alpha_tuned_median=(
                            float(np.median(alpha_tuned[target]))
                            if target in alpha_tuned
                            else np.nan
                        ),
                        erased_cols=";".join(
                            sorted({column for fold in erasure for column in fold["cols"]})
                        ),
                        erasure_rank=max((fold["rank"] for fold in erasure), default=0),
                    )
                )
    return rows


def long_table(results: list[dict]) -> pd.DataFrame:
    """Returns the long LEACE table (``latent_leace.long_table``) of ``results``."""
    return pd.DataFrame(long_table_rows(results))
