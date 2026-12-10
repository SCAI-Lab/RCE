"""Subject-disjoint NON-linear probes: does a flexible read-out recover more of a label than ridge?

Added 19 Nov 2026. The ridge probes of ``ridge.py`` measure what a straight-line read-out of the
latent predicts for unseen subjects. The probes here answer whether a non-linear read-out predicts
more on the SAME outer folds:

* ``mlp_probe``: a small MLP whose width, weight decay and dropout are tuned inside each training
  fold. Early stopping and model choice use held-out TRAINING subjects, never a random row split
  (windows of one subject on both sides would stop too late) and never a test subject.
* ``kernel_probe``: an RBF kernel ridge through a Nystroem feature map, tuned with the same inner
  ``GroupKFold`` as the tuned ridge probe.
* ``ridge_reference``: the tuned ridge probe on the identical rows and folds, so the three numbers
  are directly comparable (it equals ``ridge_tuned_alpha_cv`` with ``TUNED_ALPHAS``).

A non-linear probe that does not beat ridge is evidence, not proof, that no non-linear code of the
label generalises across subjects: it only covers the probe families and settings tried here.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from rce.latent.evaluations.probes.ridge import N_FOLDS, TUNED_ALPHAS, r2_against_own_mean

HIDDEN_SIZES = ((64,), (256,), (256, 64))
WEIGHT_DECAYS = (1e-4, 1e-2, 1.0)
DROPOUTS = (0.0, 0.3)
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 500  # an upper bound; early stopping ends almost every fit long before it
PATIENCE = 15
VALIDATION_SHARE = 0.2  # share of the TRAINING subjects held out for early stopping and tuning
KERNEL_COMPONENTS = 1000
KERNEL_GAMMA_FACTORS = (0.1, 1.0, 10.0)  # times 1 / n_features (sklearn's "scale" on z-scored X)
KERNEL_ALPHAS = np.logspace(-2, 4, 7)


def cap_rows_per_subject(groups: np.ndarray, max_rows: int, seed: int = 0) -> np.ndarray:
    """Returns sorted row indices of a subsample that keeps every subject.

    Each subject keeps at most ``ceil(max_rows / n_subjects)`` randomly chosen rows, so the
    subsample has at most about ``max_rows`` rows and no subject is dropped.

    Args:
        groups: (N,) subject key.
        max_rows: Target size of the subsample; all rows are kept when ``N <= max_rows``.
        seed: Seed of the row draw.

    Returns:
        Sorted indices into the rows.
    """
    if len(groups) <= max_rows:
        return np.arange(len(groups))
    subjects = np.unique(groups)
    per_subject = int(np.ceil(max_rows / len(subjects)))
    generator = np.random.default_rng(seed)
    kept = [
        generator.permutation(np.flatnonzero(groups == subject))[:per_subject]
        for subject in subjects
    ]
    return np.sort(np.concatenate(kept))


def _summary(scores: Sequence[float], out_of_fold: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Returns the fold R² list with its mean, SD (ddof 1) and the out-of-fold correlation."""
    return dict(
        r2_fold=[float(score) for score in scores],
        r2=float(np.mean(scores)),
        sd=float(np.std(scores, ddof=1)),
        corr=float(np.corrcoef(out_of_fold, y)[0, 1]),
    )


def ridge_reference(
    Z: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = N_FOLDS
) -> dict[str, Any]:
    """Returns the tuned ridge probe on the folds the non-linear probes use.

    Args:
        Z: (N, D) latent.
        y: (N,) finite label.
        groups: (N,) subject key.
        n_folds: Outer ``GroupKFold`` splits.

    Returns:
        ``r2_fold``, ``r2``, ``sd``, ``corr`` and ``alpha`` (median chosen alpha).
    """
    out_of_fold, scores, alphas = np.zeros(len(y)), [], []
    for train, test in GroupKFold(n_folds).split(Z, y, groups):
        search = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": TUNED_ALPHAS},
            cv=GroupKFold(3),
            scoring="r2",
        ).fit(Z[train], y[train], groups=groups[train])
        out_of_fold[test] = search.predict(Z[test])
        scores.append(r2_against_own_mean(y[test], out_of_fold[test]))
        alphas.append(float(search.best_params_["ridge__alpha"]))
    return dict(**_summary(scores, out_of_fold, y), alpha=float(np.median(alphas)))


def kernel_probe(
    Z: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = N_FOLDS, seed: int = 0
) -> dict[str, Any]:
    """Returns the fold R² of an RBF kernel ridge probe tuned inside each training fold.

    z-score, Nystroem RBF map (``KERNEL_COMPONENTS`` landmarks) and ridge; gamma and alpha are
    chosen by ``GridSearchCV`` with an inner ``GroupKFold(3)`` on the training subjects.

    Args:
        Z: (N, D) latent.
        y: (N,) finite label.
        groups: (N,) subject key.
        n_folds: Outer ``GroupKFold`` splits.
        seed: Seed of the Nystroem landmarks.

    Returns:
        ``r2_fold``, ``r2``, ``sd``, ``corr`` and ``chosen`` (gamma and alpha per fold).
    """
    out_of_fold, scores, chosen = np.zeros(len(y)), [], []
    gammas = [factor / Z.shape[1] for factor in KERNEL_GAMMA_FACTORS]
    for train, test in GroupKFold(n_folds).split(Z, y, groups):
        # at most half the training rows: the inner folds (2/3 of them) can always supply them
        components = min(KERNEL_COMPONENTS, len(train) // 2)
        search = GridSearchCV(
            make_pipeline(
                StandardScaler(),
                Nystroem(kernel="rbf", n_components=components, random_state=seed),
                Ridge(),
            ),
            {"nystroem__gamma": gammas, "ridge__alpha": KERNEL_ALPHAS},
            cv=GroupKFold(3),
            scoring="r2",
        ).fit(Z[train], y[train], groups=groups[train])
        out_of_fold[test] = search.predict(Z[test])
        scores.append(r2_against_own_mean(y[test], out_of_fold[test]))
        chosen.append(
            dict(
                gamma=float(search.best_params_["nystroem__gamma"]),
                alpha=float(search.best_params_["ridge__alpha"]),
            )
        )
    return dict(**_summary(scores, out_of_fold, y), chosen=chosen)


def _build_mlp(n_inputs: int, hidden: Sequence[int], dropout: float) -> nn.Sequential:
    """Returns ``Linear -> ReLU -> Dropout`` per hidden width, then a linear output unit."""
    layers: list[nn.Module] = []
    width = n_inputs
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def _fit_mlp(
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_validation: torch.Tensor,
    y_validation: torch.Tensor,
    hidden: Sequence[int],
    weight_decay: float,
    dropout: float,
    seed: int,
) -> tuple[nn.Sequential, float, int]:
    """Trains one MLP with early stopping on the validation subjects.

    Args:
        x_fit: Standardised latent of the fitting subjects.
        y_fit: Standardised label of the fitting subjects.
        x_validation: Standardised latent of the held-out training subjects.
        y_validation: Standardised label of the held-out training subjects.
        hidden: Hidden layer widths.
        weight_decay: AdamW weight decay.
        dropout: Dropout probability after each hidden layer.
        seed: Seed of the initialisation and the batch order.

    Returns:
        The model at its best validation epoch, that epoch's validation MSE and the epoch number.
    """
    torch.manual_seed(seed)
    model = _build_mlp(x_fit.shape[1], hidden, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)
    loss_function = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x_fit), generator=generator)
        for start in range(0, len(order), BATCH_SIZE):
            rows = order[start : start + BATCH_SIZE]
            optimizer.zero_grad()
            loss_function(model(x_fit[rows]).squeeze(1), y_fit[rows]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_function(model(x_validation).squeeze(1), y_validation))
        if validation_loss < best_loss - 1e-5:
            best_loss, best_epoch = validation_loss, epoch
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss, best_epoch


def mlp_probe(
    Z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_folds: int = N_FOLDS,
    seed: int = 0,
    hidden_sizes: Sequence[Sequence[int]] = HIDDEN_SIZES,
    weight_decays: Sequence[float] = WEIGHT_DECAYS,
    dropouts: Sequence[float] = DROPOUTS,
) -> dict[str, Any]:
    """Returns the fold R² of an MLP probe tuned inside each training fold.

    Per outer fold: ``VALIDATION_SHARE`` of the training subjects are set aside; latent and label
    are z-scored with the remaining fitting rows; every setting of the grid is trained with early
    stopping on the set-aside subjects; the setting with the lowest validation MSE predicts the
    test subjects. Nothing of a test subject is used before that prediction.

    Args:
        Z: (N, D) latent.
        y: (N,) finite label.
        groups: (N,) subject key.
        n_folds: Outer ``GroupKFold`` splits.
        seed: Seed of the validation-subject draw, the initialisation and the batch order.
        hidden_sizes: Grid of hidden layer widths.
        weight_decays: Grid of AdamW weight decays.
        dropouts: Grid of dropout probabilities.

    Returns:
        ``r2_fold``, ``r2``, ``sd``, ``corr`` and ``chosen`` (the selected setting, its stopping
        epoch and its validation R² per fold).
    """
    out_of_fold, scores, chosen = np.zeros(len(y)), [], []
    for train, test in GroupKFold(n_folds).split(Z, y, groups):
        splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SHARE, random_state=seed)
        fit_rows, validation_rows = next(splitter.split(Z[train], y[train], groups[train]))
        fit_rows, validation_rows = train[fit_rows], train[validation_rows]
        scaler = StandardScaler().fit(Z[fit_rows])
        label_mean, label_std = float(y[fit_rows].mean()), float(y[fit_rows].std()) or 1.0

        def tensors(rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
            """Returns the standardised latent and label of ``rows`` as float32 tensors."""
            return (
                torch.from_numpy(scaler.transform(Z[rows]).astype(np.float32)),
                torch.from_numpy(((y[rows] - label_mean) / label_std).astype(np.float32)),
            )

        x_fit, y_fit = tensors(fit_rows)
        x_validation, y_validation = tensors(validation_rows)
        x_test, _ = tensors(test)
        best = None
        for hidden, weight_decay, dropout in product(hidden_sizes, weight_decays, dropouts):
            model, loss, epoch = _fit_mlp(
                x_fit, y_fit, x_validation, y_validation, hidden, weight_decay, dropout, seed
            )
            if best is None or loss < best[1]:
                best = (model, loss, epoch, hidden, weight_decay, dropout)
        model, loss, epoch, hidden, weight_decay, dropout = best
        with torch.no_grad():
            out_of_fold[test] = model(x_test).squeeze(1).numpy() * label_std + label_mean
        scores.append(r2_against_own_mean(y[test], out_of_fold[test]))
        chosen.append(
            dict(
                hidden=list(hidden),
                weight_decay=float(weight_decay),
                dropout=float(dropout),
                epoch=int(epoch),
                validation_r2=float(1.0 - loss / float(y_validation.var(unbiased=False))),
            )
        )
    return dict(**_summary(scores, out_of_fold, y), chosen=chosen)
