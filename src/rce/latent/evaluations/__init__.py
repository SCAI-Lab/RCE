"""The latent evaluations and the contract each one fulfils.

An evaluation is registered under a name with three callables and the conda environment its
numbers were produced in::

    run(latent_set, **options) -> dict      one case; json-serialisable (numpy -> lists)
    table(results) -> pandas.DataFrame      all cases of a study; today's column names
    plot(table, theme) -> list[Figure]      optional; ``theme`` is the SCAI figure theme dict

``latent_set`` is what ``LatentEvaluator.load`` returns for one case::

    {
        "case": Case,
        "latent": (N, D) float64             the representation the regression head reads
        "groups": (N,) int64                 subject key (PulseDB: subject + source)
        "labels": {name: (N,) float64}       delta_sbp, delta_dbp, sbp, dbp, baseline_sbp,
                                             baseline_dbp, age, bmi, height, weight, shape, ...
                                             NaN where a row has no value
        "saved_prediction": (N,) float64     the run's own delta-SBP prediction
        "latent_file": str                   path of the latent .npz
        "ckpt": str | None                   the ``ckpt`` string stored INSIDE the latent npz
                                             (not the job-file string); None without that key
    }

Sub-packages register themselves when imported; ``get`` imports the module listed in ``MODULES``
on demand so that an environment lacking one evaluation's dependencies can still run the others.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, NamedTuple, Optional


class Evaluation(NamedTuple):
    """One registered evaluation (see the module docstring for the call contracts)."""

    run: Callable[..., dict]
    table: Callable[[list], Any]
    environment: str
    plot: Optional[Callable[..., list]] = None


MODULES = {
    "leace": "rce.latent.evaluations.leace",
    "subject_sweep": "rce.latent.evaluations.leace",
    "morf_lerf": "rce.latent.evaluations.morf_lerf",
}
REGISTRY: dict[str, Evaluation] = {}


def register(name: str, evaluation: Evaluation) -> None:
    """Adds an evaluation under ``name``; registering a name twice is an error."""
    if name in REGISTRY:
        raise KeyError(f"evaluation {name!r} is already registered")
    REGISTRY[name] = evaluation


def get(name: str) -> Evaluation:
    """Returns the evaluation called ``name``, importing its module on first use.

    Raises:
        KeyError: If ``name`` is not listed in ``MODULES``.
    """
    if name not in REGISTRY:
        importlib.import_module(MODULES[name])
    return REGISTRY[name]
