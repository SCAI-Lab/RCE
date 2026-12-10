"""The ported permutation MoRF / LeRF read-out reproduces latent_morf_lerf.py exactly.

The originals are the verbatim copies in ``tests/reference_morf_lerf.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rce.latent.case import Case
from rce.latent.evaluations import get
from rce.latent.evaluations.morf_lerf import identity, readout
import reference_leace
import reference_morf_lerf as reference
from test_leace import synthetic_case, without_seconds

COHORT, NAME, WINDOW = "vitalDB", "Synthetic morf case", "10s"
CHECKPOINT = "/runs/RCE/vitalDB/x/seed_43/best.pt"
REPEATS = 4


@pytest.fixture(scope="module")
def latent_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A latent .npz holding only the checkpoint path (what the original's _seed_of reads)."""
    path = tmp_path_factory.mktemp("morf") / "synthetic__pretrain.npz"
    np.savez(path, ckpt=np.array(CHECKPOINT))
    return path


@pytest.fixture(scope="module")
def reference_result(latent_file: Path) -> dict:
    """Original morf_lerf_case result of the synthetic case."""
    reference_leace.CASE_ARRAYS[(COHORT, NAME, WINDOW)] = synthetic_case(seed=3)
    return reference.morf_lerf_case(
        COHORT, NAME, latent_file, WINDOW, repeats=REPEATS, recompute=True
    )


def test_constants_unchanged() -> None:
    assert readout.K_PERCENT == reference.K_PERCENT and readout.ARMS == reference.ARMS
    assert readout.DEFAULT_SEED == reference.DEFAULT_SEED


def test_identity_scores_match() -> None:
    latent, _, groups = synthetic_case(seed=3)
    assert np.array_equal(
        identity.identity_scores(latent, groups), reference.identity_scores(latent, groups)
    )


def test_tuned_probe_matches() -> None:
    latent, labels, groups = synthetic_case(seed=3)
    beta_new, intercept_new, alpha_new = identity.tuned_probe(latent, labels["delta_sbp"], groups)
    beta_old, intercept_old, alpha_old = reference.tuned_probe(latent, labels["delta_sbp"], groups)
    assert np.array_equal(beta_new, beta_old)
    assert intercept_new == intercept_old and alpha_new == alpha_old


def test_seed_rule_matches(latent_file: Path) -> None:
    assert readout.seed_of_checkpoint(CHECKPOINT) == reference._seed_of(latent_file) == 43
    assert readout.seed_of_checkpoint("/runs/no_seed/best.pt") == readout.DEFAULT_SEED
    assert readout.seed_of_checkpoint("") is None


def test_morf_lerf_run_matches(reference_result: dict, latent_file: Path) -> None:
    latent, labels, groups = synthetic_case(seed=3)
    case = Case(
        model="RCE_10s",
        run="synthetic",
        cohort=COHORT,
        setting="pretrain",
        window=WINDOW,
        ckpt=CHECKPOINT,
        label=NAME,
    )
    latent_set = {
        "case": case,
        "latent": latent,
        "labels": labels,
        "groups": groups,
        "latent_file": latent_file,
        "ckpt": CHECKPOINT,
    }
    new = get("morf_lerf").run(latent_set, repeats=REPEATS)
    assert without_seconds(new) == without_seconds(reference_result)
    assert list(new) == list(reference_result)


def test_morf_lerf_table_matches(reference_result: dict, tmp_path: Path) -> None:
    results = [reference_result]
    pd.testing.assert_frame_equal(
        get("morf_lerf").table(results),
        reference.morf_lerf_table(results, "morf_lerf.csv", tmp_path),
        check_exact=True,
    )


def test_registry_environment() -> None:
    assert get("morf_lerf").environment == "transfer_learning"
    assert get("morf_lerf").plot is None
