"""Equivalence of evaluations.probes with the original probe code, on synthetic data (CPU).

The reference side is the verbatim copies of the original probe functions in
``tests/reference_probes.py``. Every comparison is exact (``np.array_equal`` / ``==``) on
identical inputs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from rce.latent.evaluations.probes import ridge, structure

import reference_probes as ref


def synthetic(n_rows=640, width=12, n_subjects=24, seed=0, nan_share=0.0):
    """Returns a latent with a subject offset and a label linear in it, plus subject ids."""
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, n_subjects, n_rows).astype(np.int64) * 7 + 3
    offset = rng.normal(size=(n_subjects * 7 + 4, width))[groups]
    latent = offset + rng.normal(size=(n_rows, width))
    target = latent[:, :3] @ np.array([1.5, -0.7, 0.4]) + rng.normal(scale=2.0, size=n_rows)
    baseline = rng.normal(120, 15, n_rows)
    if nan_share:
        target[rng.random(n_rows) < nan_share] = np.nan
        baseline[rng.random(n_rows) < nan_share] = np.nan
    return latent, target, groups, baseline


def same(a, b) -> bool:
    """Exact equality of scalars, arrays or dicts, NaN equal to NaN."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b and type(a) is type(b)


@pytest.mark.parametrize("nan_share", [0.0, 0.1])
@pytest.mark.parametrize("kwargs", [{}, {"n_folds": 3, "alpha": 1.0}])
def test_ridge_fixed_alpha_equals_probe_r2(nan_share, kwargs):
    latent, target, groups, _ = synthetic(nan_share=nan_share)
    assert same(
        ridge.ridge_fixed_alpha(latent, target, groups, **kwargs),
        ref.probe_r2(latent, target, groups, **kwargs),
    )


def test_ridge_fixed_alpha_degenerate_cases():
    latent, target, groups, _ = synthetic(n_subjects=4)
    assert same(
        ridge.ridge_fixed_alpha(latent, target, groups), ref.probe_r2(latent, target, groups)
    )
    flat = np.ones_like(target)
    assert same(ridge.ridge_fixed_alpha(latent, flat, groups), ref.probe_r2(latent, flat, groups))


@pytest.mark.parametrize("grouped", [True, False])
def test_ridge_tuned_alpha_cv_equals_tuned_ridge(grouped):
    latent, target, groups, _ = synthetic(width=30)
    tr = groups < 7 * 16  # subjects 0-15 train, 16-23 held out
    fit_kw = {"groups": groups[tr]} if grouped else {}
    new = ridge.ridge_tuned_alpha_cv((StandardScaler(),), groups=grouped)
    old = ref.tuned_ridge((StandardScaler(),), groups=grouped)
    new.fit(latent[tr], target[tr], **fit_kw)
    old.fit(latent[tr], target[tr], **fit_kw)
    assert new.best_params_ == old.best_params_
    assert np.array_equal(new.cv_results_["mean_test_score"], old.cv_results_["mean_test_score"])
    assert np.array_equal(new.predict(latent[~tr]), old.predict(latent[~tr]))
    assert np.array_equal(ridge.TUNED_ALPHAS, ref.ALPHAS)


def test_ridge_tuned_alpha_cv_probe_equals_tuned_probe():
    latent, target, groups, _ = synthetic(width=30)
    assert same(
        ridge.ridge_tuned_alpha_cv_probe(latent, target, groups),
        ref.tuned_probe(latent, target, groups),
    )


def test_contrastive_block_equals_shared_functions():
    latent, target, groups, baseline = synthetic(width=40)
    Zs = structure.standardise(latent)
    Zk = structure.pca_standardised(Zs, 16)
    neighbours, same_mask = structure.order_neighbours(Zs, groups)
    row = dict(
        D=int(latent.shape[1]),
        n=len(latent),
        sbp16=round(ridge.ridge_pooled_r2(Zk, target, groups), 3),
        dbp16=round(ridge.ridge_pooled_r2(Zk, baseline, groups), 3),
        sbp_raw=round(ridge.ridge_pooled_r2(Zs, target, groups), 3),
        dbp_raw=round(ridge.ridge_pooled_r2(Zs, baseline, groups), 3),
        xsubj_sbp=round(structure.cross_subject_r(target, neighbours, same_mask), 3),
        xsubj_dbp=round(structure.cross_subject_r(baseline, neighbours, same_mask), 3),
        subject_nn=round(structure.same_subject_nn_share(same_mask), 3),
    )
    assert same(row, ref.contrastive_row(latent, groups, target, baseline))
    assert structure.between_subject_variance_share(Zs, groups) == float(
        1
        - sum(((Zs[groups == u] - Zs[groups == u].mean(0)) ** 2).sum() for u in np.unique(groups))
        / ((Zs - Zs.mean(0)) ** 2).sum()
    )


@pytest.mark.parametrize("width", [12, 140])
def test_pca_probe_equals_pca_probe_scripts(width):
    latent, target, groups, _ = synthetic(width=width)
    ks = [8, 16, 32, 64, 128]
    Zs = structure.standardise(latent)
    assert same(
        [structure.pca_probe_r2(Zs, target, groups, k) for k in ks],
        ref.pca_probe_row(latent, groups, target, ks),
    )


def test_ridge_fold_r2_equals_pca_probe_arch():
    from sklearn.decomposition import PCA

    latent, target, groups, _ = synthetic(width=40)
    Zk = PCA(n_components=16, random_state=0).fit_transform(latent)
    r2 = ridge.ridge_fold_r2(Zk, target, groups)
    row = dict(k=16, D=40, r2=float(np.mean(r2)), sd=float(np.std(r2, ddof=1)), n=len(latent))
    assert same(row, ref.pca_arch_row(latent, target, groups, 16))


def test_order_metrics_equal_order_metrics_script():
    latent, target, groups, _ = synthetic()
    Z = structure.standardise(latent)
    neighbours, same_mask = structure.order_neighbours(Z, groups)
    row = dict(
        D=int(Z.shape[1]),
        n=len(target),
        subject_nn=round(structure.same_subject_nn_share(same_mask), 3),
        xsubj_r=round(structure.cross_subject_r(target, neighbours, same_mask), 3),
        probe_r2=round(ridge.ridge_pooled_r2(Z, target, groups), 3),
    )
    assert same(row, ref.order_row(latent, groups, target))


def test_finite_probe_drops_missing_rows_only():
    latent, target, groups, _ = synthetic()
    Zs = structure.standardise(latent)
    holed = target.copy()
    holed[::5] = np.nan
    keep = np.isfinite(holed)
    assert ridge.ridge_pooled_r2_finite(Zs, holed, groups) == ridge.ridge_pooled_r2(
        Zs[keep], holed[keep], groups[keep]
    )


@pytest.mark.parametrize("seed", range(5))
def test_group_k_fold_never_shares_a_subject(seed):
    """Outer and inner (training-subject) splits of the probes are subject-disjoint."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(rng.permutation(40), rng.integers(1, 60, 40))
    latent = rng.normal(size=(len(groups), 5))
    for train, test in GroupKFold(ridge.N_FOLDS).split(latent, groups=groups):
        assert not np.intersect1d(groups[train], groups[test]).size
        assert len(train) + len(test) == len(groups)
        inner_groups = groups[train]
        for inner_train, inner_test in GroupKFold(3).split(latent[train], groups=inner_groups):
            assert not np.intersect1d(inner_groups[inner_train], inner_groups[inner_test]).size
            assert not np.intersect1d(inner_groups[inner_test], groups[test]).size
    search = ridge.ridge_tuned_alpha_cv()
    assert isinstance(search.cv, GroupKFold) and search.cv.n_splits == 3
