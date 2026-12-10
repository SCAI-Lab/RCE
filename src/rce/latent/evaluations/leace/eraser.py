"""LEACE eraser fit on training rows and applied to any rows (concept-erasure 0.2.4).

Ported from ``latent_leace.py`` (``fit_eraser``, ``apply``). torch and
concept_erasure are imported inside the functions: they are installed in the
``transfer_learning`` environment only.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def fit_eraser(
    training_latent: np.ndarray, concept_matrix: np.ndarray
) -> tuple[Optional[Any], dict]:
    """Fits a LEACE eraser of the concept columns on training rows.

    A column finite on fewer than half of the rows, or constant, is dropped from the concept
    instead of discarding every row. The kept columns are z-scored on the rows where all of them
    are finite, and the eraser is fit on those rows only.

    Args:
        training_latent: (n, d) float64 training rows.
        concept_matrix: (n, k) concept values of the same rows (may hold NaN).

    Returns:
        (eraser, info): the fitted ``concept_erasure.LeaceEraser`` or None when no column is kept
        or fewer than two rows are complete; ``info`` = ``{"cols": kept column indices,
        "n_fit": rows used, "rank": eraser rank}``.
    """
    import torch
    from concept_erasure import LeaceEraser

    kept = [
        j
        for j in range(concept_matrix.shape[1])
        if np.isfinite(concept_matrix[:, j]).mean() >= 0.5 and np.nanstd(concept_matrix[:, j]) > 0
    ]
    complete = (
        np.isfinite(concept_matrix[:, kept]).all(1) if kept else np.zeros(len(concept_matrix), bool)
    )
    if not kept or complete.sum() < 2:
        return None, {"cols": [], "n_fit": 0, "rank": 0}
    concept_fit = concept_matrix[complete][:, kept]
    concept_fit = (concept_fit - concept_fit.mean(0)) / concept_fit.std(0)
    eraser = LeaceEraser.fit(
        torch.from_numpy(training_latent[complete]), torch.from_numpy(concept_fit)
    )
    return eraser, {
        "cols": kept,
        "n_fit": int(complete.sum()),
        "rank": int(eraser.proj_left.shape[1]),
    }


def apply(eraser: Optional[Any], latent: np.ndarray) -> np.ndarray:
    """Returns ``latent`` with the concept erased (``latent`` itself when ``eraser`` is None).

    Args:
        eraser: A fitted ``LeaceEraser`` from ``fit_eraser``, or None.
        latent: (n, d) float64 rows.
    """
    import torch

    if eraser is None:
        return latent
    with torch.no_grad():
        return eraser(torch.from_numpy(latent)).numpy()
