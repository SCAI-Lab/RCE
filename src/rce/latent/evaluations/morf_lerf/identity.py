"""Subject identity per latent component and the tuned ridge probe of the MoRF / LeRF read-out.

Ported from ``latent_morf_lerf.py`` (``identity_scores``, ``tuned_probe``;
25 Oct 2026). The probe is the subject sweep's tuned probe at r = 0, computed with the same
closed-form functions (``evaluations.leace.subject_sweep``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from rce.latent.evaluations.leace.protocol import ALPHAS, INNER_FOLDS
from rce.latent.evaluations.leace.subject_sweep import (
    add_statistics,
    fit_projected_ridge,
    subject_sums,
    sufficient_statistics,
    sum_squared_errors,
    total_sum_of_squares,
)


def identity_scores(latent: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Returns eta² per column: between-subject sum of squares over total sum of squares.

    Row-weighted; a column with zero total sum of squares scores 0.

    Args:
        latent: (n, d) latent rows (or component scores).
        groups: (n,) subject of each row.
    """
    centred = latent - latent.mean(0)
    sums, counts = subject_sums(centred, groups)
    between = (sums**2 / counts[:, None]).sum(0)
    total = (centred**2).sum(0)
    return np.divide(between, total, out=np.zeros_like(total), where=total > 0)


def tuned_probe(
    latent: np.ndarray, target: np.ndarray, groups: np.ndarray, alphas: Sequence[float] = ALPHAS
) -> tuple[np.ndarray, float, float]:
    """Fits the subject sweep's tuned probe (its r = 0 case) on intact rows.

    alpha = the first best mean inner-fold R² over ``alphas`` with GroupKFold(3) over the
    subjects, then StandardScaler + ridge refit on all rows.

    Args:
        latent: (n, d) training rows.
        target: (n,) training targets.
        groups: (n,) subject of each row.
        alphas: Alpha grid (``leace.protocol.ALPHAS``).

    Returns:
        (beta, intercept, alpha), beta in the raw latent space.
    """
    from sklearn.model_selection import GroupKFold

    no_projection = np.eye(latent.shape[1])
    inner = list(GroupKFold(INNER_FOLDS).split(latent, target, groups))
    parts = [sufficient_statistics(latent[part], target[part]) for _, part in inner]
    inner_r2 = np.zeros(len(alphas))
    for k in range(INNER_FOLDS):
        fits = fit_projected_ridge(
            add_statistics(*[parts[m] for m in range(INNER_FOLDS) if m != k]),
            no_projection,
            alphas,
        )
        inner_r2 += (
            np.array(
                [
                    1
                    - sum_squared_errors(parts[k], beta, intercept) / total_sum_of_squares(parts[k])
                    for beta, intercept in fits
                ]
            )
            / INNER_FOLDS
        )
    alpha = float(alphas[int(np.argmax(inner_r2))])
    ((beta, intercept),) = fit_projected_ridge(
        sufficient_statistics(latent, target), no_projection, [alpha]
    )
    return beta, intercept, alpha
