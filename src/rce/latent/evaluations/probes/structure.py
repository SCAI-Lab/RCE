"""Label-free subject structure of a latent and the width-matched (PCA) inputs of the probes.

Two families of neighbour metrics exist and differ numerically, so both are kept:

* ``knn_metrics`` (subject_disjoint_table.py): StandardScaler, a 300-neighbour pool without the
  row itself, cross-subject mean over exactly 10 other-subject neighbours (NaN when fewer), and
  the between-subject variance share against ``(Zs ** 2).sum()``.
* the "order metrics" of the probe_analysis scripts (order_metrics.py, baselines_latent.py and
  the other ``*_probe.py``): ``(Z - mean) / (std + 1e-8)``, 60 neighbours including the row itself,
  cross-subject mean over up to 10 other-subject neighbours when at least 3 exist, and the
  variance share against the centred sum of squares.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from rce.latent.evaluations.probes.ridge import ridge_pooled_r2

K_NN = 10  # subject_disjoint_table.K_NN
POOL = 300  # subject_disjoint_table.POOL
ORDER_NEIGHBOURS = 60  # NearestNeighbors(n_neighbors=60) of the order-metric scripts
MIN_OTHER = 3  # cross-subject mean needs at least this many other-subject neighbours
MIN_ROWS_WITHIN = 10  # within-subject r: subjects with at least this many rows


def knn_metrics(Z: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, float]:
    """Returns the subject_disjoint_table neighbour metrics of one latent.

    Reproduces ``knn_metrics`` of subject_disjoint_table.py.

    Args:
        Z: (N, D) latent.
        y: (N,) label (ΔSBP).
        g: (N,) subject key.

    Returns:
        ``subject_nn`` (share of the 10 nearest neighbours from the same subject), ``xsubj_r``
        (corr of y with the mean y of the 10 nearest OTHER-subject rows in a 300-row pool),
        ``xsubj_cover`` (share of rows with 10 such neighbours) and ``var_subject`` (share of the
        z-scored latent's variance between subjects).
    """
    Zs = StandardScaler().fit_transform(Z)
    _, neighbours = NearestNeighbors(n_neighbors=POOL + 1).fit(Zs).kneighbors(Zs)
    neighbours = neighbours[:, 1:]
    same = g[neighbours] == g[:, None]
    other = np.full(len(y), np.nan)
    for i in range(len(y)):
        others = neighbours[i][~same[i]][:K_NN]
        if len(others) == K_NN:
            other[i] = y[others].mean()
    ok = np.isfinite(other)
    within = sum(((Zs[g == u] - Zs[g == u].mean(0)) ** 2).sum() for u in np.unique(g))
    return dict(
        subject_nn=float(same[:, :K_NN].mean()),
        xsubj_r=float(np.corrcoef(y[ok], other[ok])[0, 1]),
        xsubj_cover=float(ok.mean()),
        var_subject=float(1 - within / (Zs**2).sum()),
    )


def within_subject_r(pred: np.ndarray, y: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Returns corr(prediction, label) per subject with ≥ 10 rows and a non-constant label.

    Reproduces the ``wr`` array of subject_disjoint_table.main (subjects in ``np.unique`` order).

    Args:
        pred: (N,) out-of-fold predictions.
        y: (N,) label.
        g: (N,) subject key.
    """
    return np.array(
        [
            np.corrcoef(pred[g == u], y[g == u])[0, 1]
            for u in np.unique(g)
            if (g == u).sum() >= MIN_ROWS_WITHIN and y[g == u].std() > 0
        ]
    )


def standardise(Z: np.ndarray) -> np.ndarray:
    """Returns ``(Z - Z.mean(0)) / (Z.std(0) + 1e-8)`` (the probe_analysis scripts' z-score)."""
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-8)


def pca_standardised(Zs: np.ndarray, k: int) -> np.ndarray:
    """Returns the first ``min(k, D)`` principal components, each z-scored.

    Reproduces ``Zk = PCA(n_components=min(k, D), random_state=0).fit_transform(Zs)`` followed by
    ``Zk = (Zk - Zk.mean(0)) / (Zk.std(0) + 1e-8)`` of pca_probe*.py, latent_dist,
    contrastive_probe, recon_probe and rnc_probe. The PCA is fit on all rows (not inside the
    folds), as there.

    Args:
        Zs: (N, D) standardised latent.
        k: Number of components wanted.
    """
    Zk = PCA(n_components=min(k, Zs.shape[1]), random_state=0).fit_transform(Zs)
    return (Zk - Zk.mean(0)) / (Zk.std(0) + 1e-8)


def pca_probe_r2(Zs: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int = 16) -> float:
    """Returns the pooled R² of the width-matched PCA-k ridge probe.

    ``pca_standardised`` then ``ridge.ridge_pooled_r2``: the per-k body of pca_probe.py,
    pca_probe_10s.py, pca_probe_transfer.py and latent_dist.py.

    Args:
        Zs: (N, D) standardised latent.
        y: (N,) label.
        groups: (N,) subject key.
        k: Common width.
    """
    return ridge_pooled_r2(pca_standardised(Zs, k), y, groups)


def order_neighbours(Zs: np.ndarray, subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the 60-neighbour index matrix (row itself first) and its same-subject mask.

    Reproduces ``_, I = NearestNeighbors(n_neighbors=60).fit(Zs).kneighbors(Zs)`` and
    ``same = S[I] == S[:, None]`` of the order-metric scripts.

    Args:
        Zs: (N, D) standardised latent.
        subjects: (N,) subject key.
    """
    _, neighbours = NearestNeighbors(n_neighbors=ORDER_NEIGHBOURS).fit(Zs).kneighbors(Zs)
    return neighbours, subjects[neighbours] == subjects[:, None]


def same_subject_nn_share(same: np.ndarray) -> float:
    """Returns ``same[:, 1:11].mean()``, the same-subject share of the 10 nearest neighbours.

    Column 0 (the row itself) is excluded.
    """
    return float(same[:, 1:11].mean())


def cross_subject_r(y: np.ndarray, neighbours: np.ndarray, same: np.ndarray) -> float:
    """Returns corr(y, mean y of up to 10 nearest other-subject neighbours) over covered rows.

    Reproduces the ``xs`` / ``xr`` computation of the order-metric scripts: a row is covered when
    at least 3 of its 60 neighbours come from other subjects.

    Args:
        y: (N,) label.
        neighbours: (N, 60) neighbour indices from ``order_neighbours``.
        same: (N, 60) same-subject mask from ``order_neighbours``.
    """
    xs = np.array(
        [
            y[neighbours[i][~same[i]][:10]].mean() if (~same[i]).sum() >= MIN_OTHER else np.nan
            for i in range(len(y))
        ]
    )
    ok = ~np.isnan(xs)
    return float(np.corrcoef(y[ok], xs[ok])[0, 1])


def between_subject_variance_share(Zs: np.ndarray, subjects: np.ndarray) -> float:
    """Returns ``1 - within-subject SS / centred total SS`` of a standardised latent.

    Reproduces ``var_subject`` of baselines_latent, e512_probe, r1c10s_probe, rnc_probe and
    recon_probe (denominator ``((Zs - Zs.mean(0)) ** 2).sum()``; subject_disjoint_table's
    ``knn_metrics`` uses ``(Zs ** 2).sum()`` instead).

    Args:
        Zs: (N, D) standardised latent.
        subjects: (N,) subject key.
    """
    within = sum(
        ((Zs[subjects == u] - Zs[subjects == u].mean(0)) ** 2).sum() for u in np.unique(subjects)
    )
    return float(1 - within / ((Zs - Zs.mean(0)) ** 2).sum())
