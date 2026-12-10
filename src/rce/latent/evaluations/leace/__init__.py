"""LEACE concept erasure and the subject-subspace sweep, registered as "leace" and "subject_sweep".

Both ran in the ``transfer_learning`` environment (python 3.10, concept-erasure 0.2.4, sklearn
1.1.3); concept-erasure is installed only there. Figures stay in ``paper_figs/latent``.

The per-case result dicts carry the keys of the original caches
(``latent_leace.leace_case`` / ``subject_sweep_case``): ``cohort``, ``name`` (the case label),
``window``, ``latent`` (the latent file, ``latent_set["latent_file"]`` when the loader provides
it), the method's own keys and ``seconds``.
"""

from __future__ import annotations

import time
from typing import Any

from rce.latent.evaluations import Evaluation, register
from rce.latent.evaluations.leace.protocol import leace_run, long_table
from rce.latent.evaluations.leace.subject_sweep import subject_sweep_run, sweep_table

ENVIRONMENT = "transfer_learning"


def _case_header(latent_set: dict) -> dict:
    """Returns the cohort / name / window / latent keys that open every cached result."""
    case = latent_set["case"]
    return {
        "cohort": case.cohort,
        "name": case.label,
        "window": case.window,
        "latent": str(latent_set.get("latent_file", "")),
    }


def run_leace(latent_set: dict, **options: Any) -> dict:
    """Runs ``leace_run`` on one loaded case and adds the case header and run time.

    Args:
        latent_set: ``LatentEvaluator.load`` output (see ``rce.latent.evaluations``).
        **options: Passed to ``leace_run`` (concepts, targets, n_folds, alpha, alphas, log).
    """
    start = time.time()
    header = _case_header(latent_set)
    tag = f"{header['cohort']}/{header['name']}@{header['window']}"
    result = {
        **header,
        **leace_run(
            latent_set["latent"], latent_set["labels"], latent_set["groups"], tag=tag, **options
        ),
    }
    result["seconds"] = round(time.time() - start, 1)
    return result


def run_subject_sweep(latent_set: dict, **options: Any) -> dict:
    """Runs ``subject_sweep_run`` on one loaded case and adds the case header and run time.

    Args:
        latent_set: ``LatentEvaluator.load`` output (see ``rce.latent.evaluations``).
        **options: Passed to ``subject_sweep_run`` (targets, n_folds, alpha, alphas,
            max_r_points, log).
    """
    start = time.time()
    header = _case_header(latent_set)
    tag = f"{header['cohort']}/{header['name']}@{header['window']}"
    result = {
        **header,
        **subject_sweep_run(
            latent_set["latent"], latent_set["labels"], latent_set["groups"], tag=tag, **options
        ),
    }
    result["seconds"] = round(time.time() - start, 1)
    return result


register("leace", Evaluation(run=run_leace, table=long_table, environment=ENVIRONMENT))
register(
    "subject_sweep",
    Evaluation(run=run_subject_sweep, table=sweep_table, environment=ENVIRONMENT),
)
