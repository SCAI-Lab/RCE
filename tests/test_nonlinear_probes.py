"""CPU tests of the non-linear subject-disjoint probes on synthetic latents."""

from __future__ import annotations

import numpy as np
import pytest

from rce.latent.evaluations.probes import nonlinear

N_SUBJECTS, ROWS_PER_SUBJECT, DIM = 30, 100, 8
FAST_MLP = dict(hidden_sizes=((32,),), weight_decays=(1e-4,), dropouts=(0.0,))


def _latent(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns a synthetic latent, a label that is linear or sinusoidal in it, and subject keys."""
    generator = np.random.default_rng(0)
    latent = generator.normal(size=(N_SUBJECTS * ROWS_PER_SUBJECT, DIM))
    groups = np.repeat(np.arange(N_SUBJECTS), ROWS_PER_SUBJECT)
    signal = latent[:, 0] + 0.5 * latent[:, 1] if kind == "linear" else np.sin(2.0 * latent[:, 0])
    return latent, signal + 0.1 * generator.normal(size=len(signal)), groups


def test_nonlinear_probes_recover_a_nonlinear_label_that_ridge_misses():
    latent, label, groups = _latent("sine")
    ridge = nonlinear.ridge_reference(latent, label, groups)
    mlp = nonlinear.mlp_probe(latent, label, groups, **FAST_MLP)
    kernel = nonlinear.kernel_probe(latent, label, groups)
    assert ridge["r2"] < 0.3
    assert mlp["r2"] > ridge["r2"] + 0.3
    assert kernel["r2"] > ridge["r2"] + 0.2
    assert len(mlp["r2_fold"]) == len(mlp["chosen"]) == nonlinear.N_FOLDS


def test_probes_agree_on_a_linear_label():
    latent, label, groups = _latent("linear")
    ridge = nonlinear.ridge_reference(latent, label, groups)
    mlp = nonlinear.mlp_probe(latent, label, groups, **FAST_MLP)
    assert ridge["r2"] > 0.95
    assert mlp["r2"] == pytest.approx(ridge["r2"], abs=0.05)


def test_mlp_probe_is_deterministic():
    latent, label, groups = _latent("sine")
    first = nonlinear.mlp_probe(latent, label, groups, **FAST_MLP)
    second = nonlinear.mlp_probe(latent, label, groups, **FAST_MLP)
    assert first["r2_fold"] == second["r2_fold"]


def test_cap_rows_per_subject_keeps_every_subject():
    groups = np.repeat(np.arange(N_SUBJECTS), ROWS_PER_SUBJECT)
    rows = nonlinear.cap_rows_per_subject(groups, max_rows=200)
    assert set(groups[rows]) == set(range(N_SUBJECTS))
    per_subject = int(np.ceil(200 / N_SUBJECTS))
    assert len(rows) == per_subject * N_SUBJECTS and np.all(np.diff(rows) > 0)
    np.testing.assert_array_equal(
        nonlinear.cap_rows_per_subject(groups, max_rows=len(groups)), np.arange(len(groups))
    )
