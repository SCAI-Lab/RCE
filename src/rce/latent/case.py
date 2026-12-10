"""One evaluated run: which checkpoint, which cohort and setting, and how it is named.

A ``Case`` is what the job files (``configs/jobs/*.json``) list and what every evaluation is keyed
by. Extra job keys (``source``, ``window_root``, ``run_dir``, ``out``) are kept in ``extra`` so the
extractors can read them unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

WINDOWS = ("3peak", "10s")
# Families whose latents hold 10 s store rows although their job has no ``window_root``.
WINDOW_MODELS = ("PaPaGei", "PulsePPG", "Tang", "Tang_excl_base")


def window_of_job(job: dict[str, Any]) -> str:
    """Returns ``10s`` for a job whose latent holds window rows, else ``3peak``.

    ``*_10s`` models, RCE jobs with a ``window_root`` and the 10 s baselines (PaPaGei,
    Pulse-PPG, Tang) are window models; the rest are 3-peak template models.
    """
    if job["model"].endswith("_10s") or job.get("window_root") or job["model"] in WINDOW_MODELS:
        return "10s"
    return "3peak"


@dataclass(frozen=True)
class Case:
    """A run's latent to evaluate.

    Attributes:
        model: Model family, the extractor registry key (``RCE``, ``RCE_10s``,
            ``MorVaDE``, ``CNN_BiLSTM``, ``PaPaGei``, ``PulsePPG``, ``Tang``).
        run: Run name as the job file spells it (may contain ``/``).
        cohort: ``vitalDB``, ``pulseDB``, ``aurora_lab`` or ``aurora_amb``.
        setting: ``pretrain``, ``lp``, ``full``, ``ridge_lp`` ... (the checkpoint's stage).
        window: ``3peak`` or ``10s``.
        ckpt: Checkpoint path as written in the job file (resolved through ``paths.resolve``).
        test_predictions: The run's ``test_predictions.npz`` path, same convention.
        label: Display name used in tables, figures and cache stems; defaults to ``model run``.
        extra: Remaining job keys, untouched.
    """

    model: str
    run: str
    cohort: str
    setting: str
    window: str
    ckpt: str = ""
    test_predictions: str = ""
    label: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.window not in WINDOWS:
            raise ValueError(f"window must be one of {WINDOWS}, got {self.window!r}")
        if not self.label:
            object.__setattr__(self, "label", f"{self.model} {self.run}")

    @classmethod
    def from_job(cls, job: dict[str, Any], window: str | None = None) -> "Case":
        """Builds a Case from one job-file entry.

        Args:
            job: One entry of ``runs.json`` / ``jobs_*.json``.
            window: ``3peak`` or ``10s``; when omitted, ``window_of_job(job)`` (the job files
                carry no window key).
        """
        known = {"model", "run", "cohort", "setting", "ckpt", "test_predictions", "label"}
        if window is None:
            window = window_of_job(job)
        return cls(
            model=job["model"],
            run=job["run"],
            cohort=job["cohort"],
            setting=job["setting"],
            window=window,
            ckpt=job.get("ckpt", ""),
            test_predictions=job.get("test_predictions", ""),
            label=job.get("label", ""),
            extra={key: value for key, value in job.items() if key not in known},
        )

    @property
    def latent_name(self) -> str:
        """Latent file stem under ``latents/<model>/<run>/``: ``<cohort>__<setting>``."""
        return f"{self.cohort}__{self.setting}"

    @property
    def run_dir_name(self) -> str:
        """``run`` with ``/`` replaced by ``__`` (the latents directory name)."""
        return self.run.replace("/", "__")

    @property
    def cache_stem(self) -> str:
        """``<cohort>__<slug(label)>__<window>``, the per-case result file stem."""
        return f"{self.cohort}__{slug(self.label)}__{self.window}"


def slug(name: str) -> str:
    """File-safe case label: non-alphanumerics become ``_`` (fig_latent_heatmaps._slug)."""
    return re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")
