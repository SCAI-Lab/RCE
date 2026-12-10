"""MoRF / LeRF read-out with half of the latent variance permuted (the paper's headline test).

Principal components of the latent are ranked by their between-subject variance share (eta²).
MoRF permutes, across rows, the components with the highest share until at least half of the
latent variance is covered; LeRF does the same from the lowest share. The tuned ridge probe is
fit once per subject-disjoint fold on the intact training rows and is not refit, so the result
is the delta-SBP read-out that survives the perturbation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from rce.latent.evaluations.leace.protocol import N_FOLDS
from rce.latent.evaluations.morf_lerf.identity import identity_scores, tuned_probe

VARIANCE_SHARE = 0.5
RANK_TOLERANCE = 1e-10
PERMUTATION_SEED = 0
CHUNK_ROWS = 100_000


def variance_share_readout(
    latent: np.ndarray, target: np.ndarray, groups: np.ndarray
) -> dict[str, Any]:
    """Returns the intact read-out and the read-out after each permutation arm.

    Args:
        latent: (N, D) latent rows.
        target: (N,) delta-SBP (NaN where missing).
        groups: (N,) subject key of each row.

    Returns:
        ``d``, ``rank``, ``n``, ``r2_intact`` and, for ``morf_var`` / ``lerf_var`` (half of the
        variance) and ``morf_count`` / ``lerf_count`` (half of the components), ``r2``,
        ``n_components`` and ``variance_share``.
    """
    centred = np.asarray(latent, np.float32)
    centred = centred - centred.mean(0)
    finite = np.isfinite(target)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(centred.T).astype(np.float64))
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    rank = int((eigenvalues > eigenvalues[0] * RANK_TOLERANCE).sum())
    components, eigenvalues = eigenvectors[:, :rank], eigenvalues[:rank]
    order = np.argsort(-identity_scores(centred @ components, groups), kind="stable")
    share = eigenvalues / eigenvalues.sum()
    permutation = np.random.default_rng(PERMUTATION_SEED).permutation(len(centred))
    half = round(0.5 * rank)
    chosen = {"morf_count": order[:half], "lerf_count": order[::-1][:half]}
    for name, arm_order in (("morf_var", order), ("lerf_var", order[::-1])):
        count = int(np.searchsorted(np.cumsum(share[arm_order]), VARIANCE_SHARE) + 1)
        chosen[name] = arm_order[:count]

    labels, row_groups = target[finite], groups[finite]
    intact = centred if finite.all() else centred[finite]
    probes = []
    for train, test in GroupKFold(N_FOLDS).split(intact, labels, row_groups):
        beta, intercept, _ = tuned_probe(intact[train], labels[train], row_groups[train])
        probes.append((test, beta, intercept))
    total = ((labels - labels.mean()) ** 2).sum()

    def pooled_r2(rows: np.ndarray) -> float:
        prediction = np.zeros(len(labels))
        for test, beta, intercept in probes:
            prediction[test] = intercept + rows[test] @ beta
        return float(1 - ((prediction - labels) ** 2).sum() / total)

    result: dict[str, Any] = {
        "d": int(centred.shape[1]),
        "rank": rank,
        "n": int(finite.sum()),
        "r2_intact": pooled_r2(intact),
    }
    for name, index in chosen.items():
        basis = components[:, index].astype(np.float32)
        projection = centred @ basis
        shift = projection[permutation] - projection
        permuted = np.empty_like(centred)
        for start in range(0, len(centred), CHUNK_ROWS):
            stop = start + CHUNK_ROWS
            permuted[start:stop] = centred[start:stop] + shift[start:stop] @ basis.T
        if not finite.all():
            permuted = permuted[finite]
        result[name] = {
            "r2": pooled_r2(permuted),
            "n_components": int(len(index)),
            "variance_share": float(share[index].sum()),
        }
    return result
