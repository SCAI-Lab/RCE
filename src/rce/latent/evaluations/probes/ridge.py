"""Subject-disjoint ridge probes: how much of a label a latent carries linearly for unseen subjects.

Every probe splits the rows with ``GroupKFold`` on the subject key, so no subject is in both the
training and the held-out part of a fold, and fits every step (scaler, PCA, ridge) on the training
subjects only. The variants below come from different scripts and differ numerically (scaler or
not, fold R² vs pooled R², NaN filtering, alpha grid); they are kept apart on purpose and each
docstring names the original function it reproduces line for line.

sklearn version note: ``GroupKFold`` (shuffle=False), ``Ridge`` and ``GridSearchCV`` behave the same
in sklearn 1.1 (transfer_learning env) and 1.6 (vae_clustering env). ``PCA`` with the default
``svd_solver="auto"`` does NOT: from 1.5 on it picks ``covariance_eigh`` for tall data with few
features, where 1.1 picked ``randomized`` / ``full``; numbers that involve a default PCA therefore
depend on the environment, exactly as they did in the originals.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS = 5  # fig_latent_heatmaps.N_FOLDS and subject_disjoint_table.FOLDS
ALPHA = 10.0  # fig_latent_heatmaps.ALPHA (the probe_analysis scripts pass the int 10)
K_PCA = 16  # subject_disjoint_table.K_PCA
TUNED_ALPHAS = np.logspace(-1, 7, 9)  # fig_latent_pulse_focus.ALPHAS
TUNED_PROBE_ALPHAS = (-1, 5, 7)  # latent_metrics_table.tuned_probe: np.logspace(-1, 5, 7)


def r2_against_own_mean(t: np.ndarray, p: np.ndarray) -> float:
    """Returns ``1 - SSE / SST`` with SST around the mean of ``t`` itself.

    Reproduces ``r2`` of subject_disjoint_table.py.

    Args:
        t: True values.
        p: Predictions.
    """
    return 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()


def ridge_fixed_alpha(
    Z: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = N_FOLDS, alpha: float = ALPHA
) -> dict[str, Any]:
    """Returns the fold mean ± SD and pooled R² of a scaler + fixed-alpha ridge probe.

    Reproduces ``probe_r2`` of fig_latent_heatmaps.py. Rows with a non-finite
    label are dropped first; fewer subjects than folds or a constant label give NaN.

    Args:
        Z: (N, D) latent.
        y: (N,) label, NaN where missing.
        groups: (N,) subject key.
        n_folds: Outer ``GroupKFold`` splits.
        alpha: Ridge penalty.

    Returns:
        ``fold`` (mean per-fold R², each fold against its own mean), ``sd`` (fold SD, ddof 1),
        ``pooled`` (one R² over all out-of-fold predictions vs the global mean) and ``n`` (rows).
    """
    ok = np.isfinite(y)
    Z, y, g = Z[ok], y[ok], groups[ok]
    nan = dict(fold=float("nan"), sd=float("nan"), pooled=float("nan"), n=int(ok.sum()))
    if len(np.unique(g)) < n_folds or y.std() == 0:
        return nan
    scores, pred = [], np.zeros(len(y))
    for tr, te in GroupKFold(n_folds).split(Z, y, g):
        assert not np.intersect1d(g[tr], g[te]).size
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Z[tr], y[tr])
        pred[te] = model.predict(Z[te])
        t = y[te]
        scores.append(1 - ((t - pred[te]) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return dict(
        fold=float(np.mean(scores)),
        sd=float(np.std(scores, ddof=1)),
        pooled=float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        n=int(ok.sum()),
    )


def ridge_fixed_alpha_oof(
    Z: np.ndarray, y: np.ndarray, g: np.ndarray, pca: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Returns out-of-fold predictions and per-fold R² of the subject_disjoint_table probe.

    Reproduces ``probe`` of subject_disjoint_table.py: 5-fold
    ``GroupKFold``; z-score (+ ``PCA(min(16, D), random_state=0)`` + z-score when ``pca``) + ridge
    (alpha 10), every step fit on the fold's training subjects. No NaN filtering.

    Args:
        Z: (N, D) latent.
        y: (N,) label.
        g: (N,) subject key.
        pca: Insert the width-matching PCA-16 step.

    Returns:
        (N,) out-of-fold predictions and the (5,) per-fold R² (each against the fold's own mean).
    """
    pred, scores = np.zeros(len(y)), []
    for tr, te in GroupKFold(N_FOLDS).split(Z, y, g):
        assert not np.intersect1d(g[tr], g[te]).size
        steps = [StandardScaler()] + (
            [PCA(min(K_PCA, Z.shape[1]), random_state=0), StandardScaler()] if pca else []
        )
        model = make_pipeline(*steps, Ridge(alpha=10)).fit(Z[tr], y[tr])
        pred[te] = model.predict(Z[te])
        scores.append(r2_against_own_mean(y[te], pred[te]))
    return pred, np.array(scores)


def ridge_pooled_r2(matrix: np.ndarray, target: np.ndarray, groups: np.ndarray) -> float:
    """Returns the pooled out-of-fold R² of a bare ridge (alpha 10) on an already scaled matrix.

    Reproduces the inline ``probe`` closures of the probe_analysis scripts contrastive_probe,
    recon_probe and rnc_probe, and the probe loops of pca_probe, pca_probe_10s,
    pca_probe_transfer, latent_dist and order_metrics: 5-fold ``GroupKFold`` on ``groups``,
    ``Ridge(alpha=10)`` without a scaler (the callers z-score the whole matrix beforehand), one R²
    over all out-of-fold predictions vs the global mean. No NaN filtering.

    Args:
        matrix: (N, K) standardised latent or standardised principal components.
        target: (N,) label.
        groups: (N,) subject key.
    """
    pred = np.zeros(len(target))
    for tr, te in GroupKFold(5).split(matrix, target, groups):
        pred[te] = Ridge(alpha=10).fit(matrix[tr], target[tr]).predict(matrix[te])
    return float(1 - ((target - pred) ** 2).sum() / ((target - target.mean()) ** 2).sum())


def ridge_pooled_r2_finite(matrix: np.ndarray, target: np.ndarray, groups: np.ndarray) -> float:
    """Returns ``ridge_pooled_r2`` on the rows whose target is finite.

    Reproduces the inline ``probe(t)`` closures of the probe_analysis scripts baselines_latent,
    e512_probe and r1c10s_probe (``good = np.isfinite(t)`` first, then the same fit).

    Args:
        matrix: (N, K) standardised latent.
        target: (N,) label, NaN where missing.
        groups: (N,) subject key.
    """
    good = np.isfinite(target)
    return ridge_pooled_r2(matrix[good], target[good], groups[good])


def ridge_fold_r2(matrix: np.ndarray, target: np.ndarray, groups: np.ndarray) -> list[float]:
    """Returns the per-fold R² of a bare ridge (alpha 10), each fold against its own mean.

    Reproduces the probe loop of probe_analysis/pca_probe_arch.py (5-fold ``GroupKFold``,
    ``Ridge(alpha=10)`` on the given matrix, no scaler).

    Args:
        matrix: (N, K) design matrix (pca_probe_arch passes un-standardised principal components).
        target: (N,) label.
        groups: (N,) subject key.
    """
    scores = []
    for tr, te in GroupKFold(5).split(matrix, target, groups):
        model = Ridge(alpha=10).fit(matrix[tr], target[tr])
        p = model.predict(matrix[te])
        t = target[te]
        scores.append(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return scores


def ridge_tuned_alpha_cv(steps: Sequence[Any] = (), groups: bool = True) -> GridSearchCV:
    """Returns an unfitted pipeline (steps + Ridge) whose alpha is chosen by an inner 3-fold split.

    Reproduces ``tuned_ridge`` of fig_latent_pulse_focus.py: ``GridSearchCV``
    over ``alpha`` in ``np.logspace(-1, 7, 9)``, ``scoring="r2"``, refit on all training rows. The
    inner split is ``GroupKFold(3)`` (fit with ``groups=``) for the subject-disjoint probe and
    ``KFold(3, shuffle=True, random_state=0)`` for the seen-subject reference.

    Args:
        steps: Pipeline steps before the ridge (e.g. a scaler and a PCA).
        groups: Inner split grouped by subject (True) or row-random (False).
    """
    return GridSearchCV(
        make_pipeline(*steps, Ridge()),
        {"ridge__alpha": TUNED_ALPHAS},
        cv=GroupKFold(3) if groups else KFold(3, shuffle=True, random_state=0),
        scoring="r2",
    )


def ridge_tuned_alpha_cv_probe(Z: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, float]:
    """Returns the fold R² of a scaler + ridge probe with alpha tuned inside each training fold.

    Reproduces ``tuned_probe`` of latent_metrics_table.py: outer 5-fold
    ``GroupKFold`` over subjects; in each training part ``GridSearchCV`` over ``alpha`` in
    ``np.logspace(-1, 5, 7)`` with an inner ``GroupKFold(3)`` on the training subjects,
    ``scoring="r2"``, refit. No NaN filtering (fig_latents_paired.tuned_probe, which drops
    non-finite labels first, is a different function and is not reproduced here).

    Args:
        Z: (N, D) latent.
        y: (N,) label.
        g: (N,) subject key.

    Returns:
        ``r2`` (mean fold R², each fold against its own mean), ``sd`` (ddof 1), ``corr``
        (Pearson r of all out-of-fold predictions with ``y``) and ``alpha`` (median chosen alpha).
    """
    oof, scores, alphas = np.zeros(len(y)), [], []
    for tr, te in GroupKFold(5).split(Z, y, g):
        search = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": np.logspace(*TUNED_PROBE_ALPHAS)},
            cv=GroupKFold(3),
            scoring="r2",
        ).fit(Z[tr], y[tr], groups=g[tr])
        oof[te] = search.predict(Z[te])
        t = y[te]
        alphas.append(float(search.best_params_["ridge__alpha"]))
        scores.append(1 - ((t - oof[te]) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return dict(
        r2=float(np.mean(scores)),
        sd=float(np.std(scores, ddof=1)),
        corr=float(np.corrcoef(oof, y)[0, 1]),
        alpha=float(np.median(alphas)),
    )
