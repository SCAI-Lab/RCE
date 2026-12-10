"""Physiological read-out and identity dependence of a latent, with a tuned ridge probe.

The delta-SBP read-out is the pooled out-of-fold R² of a standardised ridge probe whose alpha
is tuned inside each training fold. It is computed twice: with subject-disjoint outer and inner
folds (unseen subjects) and with row-random folds (subjects seen in training). Identity
dependence is the share of the seen-subject read-out that is lost on unseen subjects,
``1 - R²_disjoint / R²_seen``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

ALPHAS = np.logspace(-1, 7, 9)
OUTER_FOLDS = 5
INNER_FOLDS = 3
OUTER_SEED = 0
INNER_SEED = 1


def ridge_path(
    train_rows: np.ndarray, train_target: np.ndarray, test_rows: np.ndarray
) -> np.ndarray:
    """Returns the predictions of a standardised ridge for every alpha in ``ALPHAS``.

    All alphas are solved from one singular value decomposition of the training rows.

    Args:
        train_rows: (n_train, d) training latent rows.
        train_target: (n_train,) training targets.
        test_rows: (n_test, d) held-out latent rows.

    Returns:
        (n_alpha, n_test) predictions.
    """
    mean, scale = train_rows.mean(0), train_rows.std(0) + 1e-8
    train_scaled, test_scaled = (train_rows - mean) / scale, (test_rows - mean) / scale
    target_mean = train_target.mean()
    left, singular_values, right = np.linalg.svd(train_scaled, full_matrices=False)
    projected_target = left.T @ (train_target - target_mean)
    predictions = np.empty((len(ALPHAS), len(test_rows)))
    for i, alpha in enumerate(ALPHAS):
        coefficients = right.T @ (singular_values / (singular_values**2 + alpha) * projected_target)
        predictions[i] = test_scaled @ coefficients + target_mean
    return predictions


def _splits(
    number_of_rows: int, groups: Optional[np.ndarray], folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Returns subject-disjoint folds when ``groups`` is given, row-random folds otherwise."""
    if groups is not None:
        return list(GroupKFold(folds).split(np.zeros(number_of_rows), groups=groups))
    return list(KFold(folds, shuffle=True, random_state=seed).split(np.zeros(number_of_rows)))


def tuned_probe_r2(latent: np.ndarray, target: np.ndarray, groups: Optional[np.ndarray]) -> float:
    """Returns the pooled out-of-fold R² of the ridge probe with alpha tuned per training fold.

    Args:
        latent: (N, D) latent rows.
        target: (N,) probed label, e.g. delta-SBP.
        groups: (N,) subject key for subject-disjoint outer and inner folds; None for
            row-random folds (subjects seen in training).
    """
    prediction = np.zeros(len(target))
    for train, test in _splits(len(target), groups, OUTER_FOLDS, OUTER_SEED):
        inner_r2 = np.zeros(len(ALPHAS))
        inner_groups = None if groups is None else groups[train]
        for inner_train, inner_test in _splits(len(train), inner_groups, INNER_FOLDS, INNER_SEED):
            inner_prediction = ridge_path(
                latent[train][inner_train], target[train][inner_train], latent[train][inner_test]
            )
            inner_target = target[train][inner_test]
            inner_r2 += (
                1
                - ((inner_target - inner_prediction) ** 2).sum(1)
                / ((inner_target - inner_target.mean()) ** 2).sum()
            )
        best = int(np.argmax(inner_r2))
        prediction[test] = ridge_path(latent[train], target[train], latent[test])[best]
    return float(1 - ((target - prediction) ** 2).sum() / ((target - target.mean()) ** 2).sum())


def between_subject_share(latent: np.ndarray, groups: np.ndarray) -> float:
    """Returns the between-subject share of the latent variance, summed over dimensions.

    Args:
        latent: (N, D) latent rows.
        groups: (N,) subject key.
    """
    centred = latent - latent.mean(0)
    _, subject_index = np.unique(groups, return_inverse=True)
    counts = np.bincount(subject_index).astype(float)
    means = np.zeros((len(counts), latent.shape[1]))
    np.add.at(means, subject_index, centred)
    means /= counts[:, None]
    return float((counts[:, None] * means**2).sum() / (centred**2).sum())


def identity_dependence(
    latent: np.ndarray, target: np.ndarray, groups: np.ndarray
) -> dict[str, float]:
    """Returns the read-out on unseen and seen subjects and the identity dependence.

    Rows with a non-finite target or latent are dropped first.

    Args:
        latent: (N, D) latent rows.
        target: (N,) delta-SBP.
        groups: (N,) subject key.

    Returns:
        ``n``, ``n_subj``, ``r2_disjoint``, ``r2_seen``, ``identity_dependence``
        (``max(0, 1 - r2_disjoint / r2_seen)``; NaN when ``r2_seen`` is not positive) and
        ``between_subject_share``.
    """
    finite = np.isfinite(target) & np.isfinite(latent).all(1)
    latent, target, groups = latent[finite], target[finite], groups[finite]
    r2_disjoint = tuned_probe_r2(latent, target, groups)
    r2_seen = tuned_probe_r2(latent, target, None)
    dependence = max(0.0, 1 - r2_disjoint / r2_seen) if r2_seen > 0 else float("nan")
    return {
        "n": int(len(target)),
        "n_subj": int(len(np.unique(groups))),
        "r2_disjoint": r2_disjoint,
        "r2_seen": r2_seen,
        "identity_dependence": float(dependence),
        "between_subject_share": between_subject_share(latent, groups),
    }
