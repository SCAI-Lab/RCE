"""Runs the paper's latent analysis on one extracted latent and writes the results as json.

Three analyses of the delta-SBP read-out of a latent (``rce.latent.extract`` output):

* ``probe``: tuned ridge R² on unseen and on seen subjects, identity dependence and the
  between-subject share of the latent variance (``probes.identity_dependence``);
* ``morf``: read-out after permuting the most / least subject-associated principal components
  that cover half of the latent variance, without refitting the probe
  (``morf_lerf.variance_share``);
* ``curve``: the same permutation for 0 to 100 % of the components against a random order,
  with repeats (``morf_lerf.readout``);
* ``sweep``: read-out after removing the top-r subject directions and refitting
  (``leace.subject_sweep``).

LEACE erasure of subject-level attributes (``leace.protocol.leace_run``) needs those attributes
joined to the rows and the ``concept-erasure`` package; it is called from Python.

Usage:
    python -m rce.latent.analyze --latent latents/RCE_10s/pulseDB__pretrain.npz \
        --out latents/RCE_10s/pulseDB__pretrain.analysis.json [--analyses probe morf curve sweep]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from rce.latent.evaluations.leace.subject_sweep import subject_sweep_run
from rce.latent.evaluations.morf_lerf.readout import morf_lerf_run
from rce.latent.evaluations.morf_lerf.variance_share import variance_share_readout
from rce.latent.evaluations.probes.identity_dependence import identity_dependence

ANALYSES = ("probe", "morf", "curve", "sweep")
DEFAULT_ANALYSES = ("probe", "morf")


def load_latent(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the latent rows, delta-SBP and subject key of a latent npz, as float64 / int64."""
    with np.load(path, allow_pickle=True) as data:
        latent = np.asarray(data["Z"], np.float64)
        delta_sbp = np.asarray(data["delta_sbp"], np.float64)
        subject = np.asarray(data["subject"], np.int64)
    return latent, delta_sbp, subject


def analyze(
    path: Path, analyses: Sequence[str] = DEFAULT_ANALYSES, repeats: int = 20
) -> dict[str, Any]:
    """Runs the requested analyses on one latent file.

    Args:
        path: Latent npz written by ``rce.latent.extract``.
        analyses: Any of ``probe``, ``morf``, ``curve``, ``sweep``.
        repeats: Row permutations per fold of the ``curve`` analysis.
    """
    latent, delta_sbp, subject = load_latent(path)
    results: dict[str, Any] = {"latent": str(path), "n": len(latent), "d": int(latent.shape[1])}
    if "probe" in analyses:
        results["probe"] = identity_dependence(latent, delta_sbp, subject)
    if "morf" in analyses:
        morf = variance_share_readout(latent, delta_sbp, subject)
        morf["retained_after_morf"] = morf["morf_var"]["r2"] / morf["r2_intact"]
        results["morf_lerf"] = morf
    if "curve" in analyses:
        results["morf_lerf_curve"] = morf_lerf_run(
            latent, delta_sbp, subject, repeats=repeats, tag=path.stem
        )
    if "sweep" in analyses:
        results["subject_sweep"] = subject_sweep_run(
            latent, {"delta_sbp": delta_sbp}, subject, targets=["delta_sbp"], tag=path.stem
        )
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parses the command line, runs the analyses and writes the json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--latent", type=Path, required=True, help="latent npz")
    parser.add_argument("--out", type=Path, required=True, help="output json")
    parser.add_argument("--analyses", nargs="+", default=list(DEFAULT_ANALYSES), choices=ANALYSES)
    parser.add_argument("--repeats", type=int, default=20, help="permutations of curve")
    options = parser.parse_args(argv)
    results = analyze(options.latent, options.analyses, options.repeats)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(results, indent=2))
    for name in ("probe", "morf_lerf"):
        if name in results:
            print(name, json.dumps(results[name], indent=2))


if __name__ == "__main__":
    main()
