"""Permutation MoRF / LeRF read-out, registered as "morf_lerf".

It ran in the ``transfer_learning`` environment (sklearn 1.1.3), next to the subject sweep whose
probe it reuses. Figures stay in ``paper_figs/latent``.

The per-case result dict carries the keys of the original cache
(``latent_morf_lerf.morf_lerf_case``): ``cohort``, ``name`` (the case label), ``window``,
``latent`` (``latent_set["latent_file"]`` when the loader provides it), ``seed`` (from the
``ckpt`` string stored inside the latent npz, as ``_seed_of`` read it), the method's own keys and
``seconds``.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from rce.latent.evaluations import Evaluation, register
from rce.latent.evaluations.morf_lerf.readout import (
    morf_lerf_run,
    morf_lerf_table_rows,
    seed_of_checkpoint,
)

ENVIRONMENT = "transfer_learning"


def run_morf_lerf(latent_set: dict, **options: Any) -> dict:
    """Runs ``morf_lerf_run`` on one loaded case (target ΔSBP) and adds the case header.

    Args:
        latent_set: ``LatentEvaluator.load`` output (see ``rce.latent.evaluations``).
        **options: Passed to ``morf_lerf_run`` (repeats, n_folds, log).
    """
    start = time.time()
    case = latent_set["case"]
    result = {
        "cohort": case.cohort,
        "name": case.label,
        "window": case.window,
        "latent": str(latent_set.get("latent_file", "")),
        "seed": seed_of_checkpoint(latent_set.get("ckpt")),
        **morf_lerf_run(
            latent_set["latent"],
            latent_set["labels"]["delta_sbp"],
            latent_set["groups"],
            tag=f"{case.cohort}/{case.label}@{case.window}",
            **options,
        ),
    }
    result["seconds"] = round(time.time() - start, 1)
    return result


def morf_lerf_table(results: list[dict]) -> pd.DataFrame:
    """Returns the per-k MoRF / LeRF summary (``latent_morf_lerf.morf_lerf_table`` without I/O)."""
    return pd.DataFrame(morf_lerf_table_rows(results))


register("morf_lerf", Evaluation(run=run_morf_lerf, table=morf_lerf_table, environment=ENVIRONMENT))
