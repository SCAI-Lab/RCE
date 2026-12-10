"""The ported LEACE protocol and subject sweep reproduce latent_leace.py exactly on synthetic data.

The originals are the verbatim copies in ``tests/reference_leace.py`` (importing
``latent_leace.py`` itself would import its figure modules and case lists).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rce.latent.case import Case
from rce.latent.evaluations import get
from rce.latent.evaluations.leace import protocol, subject_sweep
import reference_leace as reference

COHORT, NAME, WINDOW = "vitalDB", "Synthetic case", "10s"
LATENT_FILE = Path("/nonexistent/synthetic__pretrain.npz")  # never opened, only recorded


def synthetic_case(seed: int = 0) -> tuple[np.ndarray, dict, np.ndarray]:
    """Returns a near low-rank latent with subject structure, its labels and subject groups.

    Covers the eraser's column rules: ``weight`` is missing on most rows (dropped), ``height`` is
    constant (dropped), ``age`` and ``delta_dbp`` have NaNs (fewer rows for those targets).
    """
    rng = np.random.default_rng(seed)
    number_of_subjects, dimension, latent_rank = 30, 12, 7
    rows_per_subject = rng.integers(4, 11, number_of_subjects)
    groups = np.repeat(np.arange(100, 100 + number_of_subjects), rows_per_subject).astype(np.int64)
    subject_index = np.repeat(np.arange(number_of_subjects), rows_per_subject)
    rows = len(groups)
    subject_effect = rng.normal(size=(number_of_subjects, latent_rank))
    factors = subject_effect[subject_index] + 0.7 * rng.normal(size=(rows, latent_rank))
    latent = factors @ rng.normal(size=(latent_rank, dimension)) + 1e-6 * rng.normal(
        size=(rows, dimension)
    )
    age = rng.uniform(20, 80, number_of_subjects)[subject_index]
    age[subject_index == 3] = np.nan
    weight = np.where(rng.uniform(size=rows) < 0.7, np.nan, rng.normal(75, 10, rows))
    baseline_sbp = (120 + 10 * subject_effect[:, 0])[subject_index]
    baseline_dbp = (75 + 6 * subject_effect[:, 1])[subject_index]
    delta_sbp = factors @ rng.normal(size=latent_rank) * 8 + rng.normal(0, 6, rows)
    delta_dbp = 0.5 * delta_sbp + rng.normal(0, 4, rows)
    delta_dbp[rng.uniform(size=rows) < 0.1] = np.nan
    labels = {
        "delta_sbp": delta_sbp,
        "delta_dbp": delta_dbp,
        "sbp": baseline_sbp + delta_sbp,
        "dbp": baseline_dbp + np.nan_to_num(delta_dbp),
        "baseline_sbp": baseline_sbp,
        "baseline_dbp": baseline_dbp,
        "age": age,
        "bmi": rng.normal(25, 3, number_of_subjects)[subject_index],
        "height": np.full(rows, 170.0),
        "weight": weight,
    }
    return latent.astype(np.float64), labels, groups


def latent_set(seed: int = 0) -> dict:
    """Returns the ``LatentEvaluator.load``-shaped dict of the synthetic case."""
    latent, labels, groups = synthetic_case(seed)
    case = Case(
        model="RCE_10s",
        run="synthetic",
        cohort=COHORT,
        setting="pretrain",
        window=WINDOW,
        label=NAME,
    )
    return {
        "case": case,
        "latent": latent,
        "labels": labels,
        "groups": groups,
        "latent_file": LATENT_FILE,
    }


def without_seconds(result: dict) -> dict:
    """Returns ``result`` without its wall-clock ``seconds`` entry."""
    return {key: value for key, value in result.items() if key != "seconds"}


@pytest.fixture(scope="module")
def reference_leace_result() -> dict:
    """Original leace_case result of the synthetic case (needs concept-erasure)."""
    pytest.importorskip("concept_erasure")
    reference.CASE_ARRAYS[(COHORT, NAME, WINDOW)] = synthetic_case()
    return reference.leace_case(COHORT, NAME, LATENT_FILE, WINDOW, recompute=True)


@pytest.fixture(scope="module")
def reference_sweep_result() -> dict:
    """Original subject_sweep_case result of the synthetic case."""
    reference.CASE_ARRAYS[(COHORT, NAME, WINDOW)] = synthetic_case()
    return reference.subject_sweep_case(COHORT, NAME, LATENT_FILE, WINDOW, recompute=True)


def test_constants_unchanged() -> None:
    assert protocol.N_FOLDS == reference.N_FOLDS and protocol.ALPHA == reference.ALPHA
    assert np.array_equal(protocol.ALPHAS, reference.ALPHAS)
    assert protocol.CONCEPTS == reference.CONCEPTS and protocol.TARGETS == reference.TARGETS
    assert protocol.CONCEPT_TXT == reference.CONCEPT_TXT
    assert protocol.STRATA == reference.STRATA
    assert subject_sweep.SWEEP_TARGETS == reference.SWEEP_TARGETS
    assert subject_sweep.MAX_R_POINTS == reference.MAX_R_POINTS


def test_macro_skill() -> None:
    rng = np.random.default_rng(1)
    target = rng.normal(0, 25, 500)
    prediction = target + rng.normal(0, 10, 500)
    assert protocol.macro_skill(target, prediction, target) == reference.macro_skill(
        target, prediction, target
    )
    assert np.isnan(protocol.macro_skill(np.zeros(3), np.zeros(3), np.zeros(3)))


def test_eraser_matches() -> None:
    pytest.importorskip("concept_erasure")
    from rce.latent.evaluations.leace.eraser import apply, fit_eraser

    latent, labels, _ = synthetic_case()
    for columns in reference.CONCEPTS.values():
        if not columns:
            continue
        concept = np.stack([labels[column] for column in columns], 1)
        new_eraser, new_info = fit_eraser(latent, concept)
        old_eraser, old_info = reference.fit_eraser(latent, concept)
        assert new_info == old_info
        assert np.array_equal(apply(new_eraser, latent), reference.apply(old_eraser, latent))


def test_leace_run_matches(reference_leace_result: dict) -> None:
    new = get("leace").run(latent_set())
    assert without_seconds(new) == without_seconds(reference_leace_result)
    assert list(new) == list(reference_leace_result)  # same key order in the cached json


def test_long_table_matches(reference_leace_result: dict) -> None:
    results = [reference_leace_result]
    pd.testing.assert_frame_equal(
        get("leace").table(results), reference.long_table(results), check_exact=True
    )


def test_closed_form_helpers_match() -> None:
    latent, labels, groups = synthetic_case()
    target = labels["delta_sbp"]
    half = len(target) // 2
    new_stats = subject_sweep.sufficient_statistics(latent, target)
    old_stats = reference._stats(latent, target)
    assert new_stats.keys() == old_stats.keys()
    assert all(np.array_equal(new_stats[key], old_stats[key]) for key in new_stats)
    parts_new = [
        subject_sweep.sufficient_statistics(latent[s], target[s])
        for s in (slice(None, half), slice(half, None))
    ]
    parts_old = [
        reference._stats(latent[s], target[s]) for s in (slice(None, half), slice(half, None))
    ]
    added_new, added_old = subject_sweep.add_statistics(*parts_new), reference._add(*parts_old)
    assert all(np.array_equal(added_new[key], added_old[key]) for key in added_new)
    directions = np.linalg.qr(np.random.default_rng(2).normal(size=(latent.shape[1], 3)))[0]
    projection = np.eye(latent.shape[1]) - directions @ directions.T
    for new_fit, old_fit in zip(
        subject_sweep.fit_projected_ridge(new_stats, projection, protocol.ALPHAS),
        reference._fit(old_stats, projection, reference.ALPHAS),
    ):
        assert np.array_equal(new_fit[0], old_fit[0]) and new_fit[1] == old_fit[1]
        assert subject_sweep.sum_squared_errors(new_stats, *new_fit) == reference._sse(
            old_stats, *old_fit
        )
    assert subject_sweep.total_sum_of_squares(new_stats) == reference._sst(old_stats)
    sums_new, counts_new = subject_sweep.subject_sums(latent, groups)
    sums_old, counts_old = reference._subject_sums(latent, groups)
    assert np.array_equal(sums_new, sums_old) and np.array_equal(counts_new, counts_old)
    means = sums_new / counts_new[:, None]
    assert subject_sweep.between_subject_fraction(means, directions) == reference._between_frac(
        means, directions
    )
    assert subject_sweep.subject_sum_of_squares(latent, groups, projection) == reference._ss(
        latent, groups, projection
    )


def test_subject_sweep_run_matches(reference_sweep_result: dict) -> None:
    new = get("subject_sweep").run(latent_set())
    assert without_seconds(new) == without_seconds(reference_sweep_result)
    assert list(new) == list(reference_sweep_result)


def test_sweep_table_matches(reference_sweep_result: dict) -> None:
    results = [reference_sweep_result]
    pd.testing.assert_frame_equal(
        get("subject_sweep").table(results), reference.sweep_table(results), check_exact=True
    )


def test_registry_environment() -> None:
    assert get("leace").environment == "transfer_learning"
    assert get("subject_sweep").environment == "transfer_learning"
    assert get("leace").plot is None and get("subject_sweep").plot is None
