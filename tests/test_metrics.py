"""Report metrics: the skill score is scored against the zero predictor on the same rows."""

# the private helpers are the units under test  pylint: disable=protected-access

import numpy as np

from rce.plots import report_after_run as rar


def test_skill_zero_uses_the_scored_rows():
    rng = np.random.default_rng(0)
    target = rng.normal(0, 10, 500)
    pred = target + rng.normal(0, 3, 500)
    mae_model = np.mean(np.abs(pred - target))
    mae_zero = np.mean(np.abs(target))
    assert np.isclose(rar._skill0(pred, target), 1 - mae_model / mae_zero)
    assert np.isclose(rar._skill0(np.zeros_like(target), target), 0.0)


def test_bootstrap_ci_is_deterministic_and_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    target = rng.normal(0, 10, 300)
    pred = target + rng.normal(0, 4, 300)
    lo, hi = rar._boot_ci(rar._skill0, pred, target, n_boot=400, seed=7)
    lo2, hi2 = rar._boot_ci(rar._skill0, pred, target, n_boot=400, seed=7)
    assert (lo, hi) == (lo2, hi2)
    assert lo <= rar._skill0(pred, target) <= hi
