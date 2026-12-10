"""Permutation MoRF / LeRF / random read-out of a latent's ΔSBP probe (no refit).

Ported from ``latent_morf_lerf.py`` (``morf_lerf_case`` and the row builder of
``morf_lerf_table``; 25 Oct 2026) without the file I/O. Per outer fold (the rows and
GroupKFold(5) folds of the subject sweep, target ΔSBP): the sweep's tuned ridge probe fit once on
the intact training rows; principal components of the training rows (numerical rank: eigenvalue
> 1e-10 x the largest); eta² per component, ranked descending. For k = 0, 5, ..., 100 % of the
rank and repeats b = 1..B, one row permutation of the held-out rows (rng seeded by (fold, b),
shared by the three arms) is applied jointly to the chosen component scores: ``morf`` the
highest-eta² components, ``lerf`` the lowest, ``random`` the first m of a random order (the null
band). Predictions pooled over folds give the macro skill and pooled R².
"""

from __future__ import annotations

import re
import time
from typing import Callable, Optional

import numpy as np

from rce.latent.evaluations.leace.protocol import N_FOLDS, WINDOW_TXT, macro_skill
from rce.latent.evaluations.morf_lerf.identity import identity_scores, tuned_probe

K_PERCENT = list(range(0, 101, 5))
ARMS = ("morf", "lerf", "random")
DEFAULT_SEED = 42  # project default: a run directory without a seed_<s> level is the seed-42 run


def seed_of_checkpoint(checkpoint: str) -> Optional[int]:
    """Returns the training seed in a checkpoint path (``seed_<s>``), 42 without one, None if empty.

    ``latent_morf_lerf._seed_of`` applied the same rule to the ``ckpt`` entry of the latent file
    (None when the file has no such entry).
    """
    if not checkpoint:
        return None
    match = re.search(r"seed_(\d+)", str(checkpoint))
    return int(match.group(1)) if match else DEFAULT_SEED


def morf_lerf_run(
    latent: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    repeats: int = 20,
    n_folds: int = N_FOLDS,
    tag: str = "",
    log: Callable[[str], None] = print,
) -> dict:
    """Runs the permutation MoRF / LeRF / random-order corruption on one latent.

    The latent is centred over all rows first (as the sweep: a shift only), then the rows with a
    finite target are used.

    Args:
        latent: (N, D) float64 latent rows.
        target: (N,) ΔSBP (NaN where missing); also defines the macro-skill strata.
        groups: (N,) subject key of each row.
        repeats: Row permutations (and random component orders) per fold.
        n_folds: Outer GroupKFold folds.
        tag: Case name prefixed to the progress line.
        log: Receives the progress line.

    Returns:
        ``n``, ``d``, ``n_subj``, ``repeats``, ``basis`` ("pca"), ``k_percent``, per fold
        ``rank``, ``n_components``, ``alpha_tuned`` and ``eta2``, and per arm ``macro_skill`` and
        ``r2_pooled`` as [k][repeat] lists plus ``r2_fold`` and ``var_permuted`` (fold means), as
        ``latent_morf_lerf.morf_lerf_case`` stores them.
    """
    from sklearn.model_selection import GroupKFold

    start = time.time()
    latent = latent - latent.mean(
        0
    )  # as the sweep: shift only, every fit is affine-invariant to it
    finite = np.isfinite(target)
    rows, y, row_groups = latent[finite], target[finite], groups[finite]
    dimension = rows.shape[1]
    folds = list(GroupKFold(n_folds).split(rows, y, row_groups))
    prediction = {arm: np.zeros((len(K_PERCENT), repeats, len(y))) for arm in ARMS}
    fold_r2 = {arm: np.zeros((len(folds), len(K_PERCENT), repeats)) for arm in ARMS}
    var_permuted = {arm: np.zeros((len(folds), len(K_PERCENT), repeats)) for arm in ARMS}
    eta2, alphas, ranks, n_components = [], [], [], []
    for i, (train, test) in enumerate(folds):
        assert not np.intersect1d(row_groups[train], row_groups[test]).size
        beta, intercept, alpha = tuned_probe(rows[train], y[train], row_groups[train])
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(rows[train].T))
        eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
        rank = int((eigenvalues > eigenvalues[0] * 1e-10).sum())
        components = eigenvectors[:, :rank]
        var_share = eigenvalues[:rank] / eigenvalues[:rank].sum()
        score = identity_scores(rows[train] @ components, row_groups[train])
        order = np.argsort(-score, kind="stable")
        sizes = [int(round(k * rank / 100)) for k in K_PERCENT]
        eta2.append(score.tolist())
        alphas.append(alpha)
        ranks.append(rank)
        n_components.append(sizes)
        rows_test, y_test = rows[test], y[test]
        intact = intercept + rows_test @ beta
        weight = components.T @ beta  # the probe's weight on each component score
        sst = ((y_test - y_test.mean()) ** 2).sum()
        for b in range(repeats):
            rng = np.random.default_rng([i, b])
            permuted_rows = rng.permutation(len(test))
            random_order = rng.permutation(rank)
            # prediction change once a component is permuted
            shift = ((rows_test[permuted_rows] - rows_test) @ components) * weight
            # each arm permutes the first m components of one fixed order, so its shifts are
            # prefix sums of that order
            arm_orders = {"morf": order, "lerf": order[::-1], "random": random_order}
            prefix = {
                arm: np.hstack([np.zeros((len(test), 1)), np.cumsum(shift[:, arm_order], 1)])
                for arm, arm_order in arm_orders.items()
            }
            var_prefix = {
                arm: np.concatenate([[0.0], np.cumsum(var_share[arm_order])])
                for arm, arm_order in arm_orders.items()
            }
            for j, m in enumerate(sizes):
                for arm in ARMS:
                    corrupted = intact + prefix[arm][:, m]
                    prediction[arm][j, b, test] = corrupted
                    fold_r2[arm][i, j, b] = 1 - ((y_test - corrupted) ** 2).sum() / sst
                    var_permuted[arm][i, j, b] = var_prefix[arm][m]
    # k = 100 %: every arm permutes every component with the same rows (equal up to the order of
    # the sum)
    assert np.allclose(prediction["morf"][-1], prediction["lerf"][-1], rtol=0, atol=1e-9)
    assert np.allclose(prediction["morf"][-1], prediction["random"][-1], rtol=0, atol=1e-9)
    sst_all = ((y - y.mean()) ** 2).sum()
    result = {
        "n": int(len(y)),
        "d": int(dimension),
        "n_subj": int(len(np.unique(row_groups))),
        "repeats": repeats,
        "basis": "pca",
        "k_percent": K_PERCENT,
        "rank": ranks,
        "n_components": n_components,
        "alpha_tuned": alphas,
        "eta2": eta2,
        "macro_skill": {
            arm: [
                [macro_skill(y, prediction[arm][j, b], y) for b in range(repeats)]
                for j in range(len(K_PERCENT))
            ]
            for arm in ARMS
        },
        "r2_pooled": {
            arm: (1 - ((prediction[arm] - y) ** 2).sum(-1) / sst_all).tolist() for arm in ARMS
        },
        "r2_fold": {arm: fold_r2[arm].mean(0).tolist() for arm in ARMS},
        "var_permuted": {arm: var_permuted[arm].mean(0).tolist() for arm in ARMS},
    }
    skill = {arm: np.array(result["macro_skill"][arm]) for arm in ARMS}
    half = K_PERCENT.index(50)
    log(
        f"  {tag}  macro skill intact {skill['morf'][0].mean():+.3f} | 50 %: MoRF "
        f"{skill['morf'][half].mean():+.3f}  LeRF {skill['lerf'][half].mean():+.3f}  random "
        f"{skill['random'][half].mean():+.3f} [{np.percentile(skill['random'][half], 2.5):+.3f}, "
        f"{np.percentile(skill['random'][half], 97.5):+.3f}]  ({round(time.time() - start, 1)} s)"
    )
    return result


def morf_lerf_table_rows(results: list[dict]) -> list[dict]:
    """Returns the per-k summary rows of ``morf_lerf.csv`` (MoRF, LeRF, random band, gap, z).

    Per k: MoRF / LeRF mean ± SD over repeats; random mean, SD and 2.5-97.5 % band; gap = LeRF -
    MoRF (paired per repeat); ``morf_outside_null`` = MoRF mean below the random 2.5 % bound;
    ``z_morf`` = (random mean - MoRF mean) / random SD.

    Args:
        results: Case results, each ``morf_lerf_run``'s dict plus ``cohort``, ``name``,
            ``window`` and ``seed``.
    """
    rows = []
    for result in results:
        for j, k in enumerate(result["k_percent"]):
            skill = {arm: np.array(result["macro_skill"][arm][j]) for arm in ARMS}
            random_skill, morf = skill["random"], skill["morf"]
            gap = skill["lerf"] - morf  # paired per repeat: the arms share each repeat's rows
            random_sd = random_skill.std(ddof=1)
            rows.append(
                dict(
                    cohort=result["cohort"],
                    case=result["name"],
                    window=WINDOW_TXT[result["window"]],
                    seed=result["seed"],
                    d=result["d"],
                    n=result["n"],
                    n_subj=result["n_subj"],
                    rank_mean=float(np.mean(result["rank"])),
                    k_percent=k,
                    n_components_mean=float(np.mean([s[j] for s in result["n_components"]])),
                    **{
                        f"{arm}_var_permuted": float(np.mean(result["var_permuted"][arm][j]))
                        for arm in ARMS
                    },
                    morf_skill=morf.mean(),
                    morf_skill_sd=morf.std(ddof=1),
                    lerf_skill=skill["lerf"].mean(),
                    lerf_skill_sd=skill["lerf"].std(ddof=1),
                    random_skill=random_skill.mean(),
                    random_skill_sd=random_sd,
                    random_lo=np.percentile(random_skill, 2.5),
                    random_hi=np.percentile(random_skill, 97.5),
                    gap_skill=gap.mean(),
                    gap_skill_sd=gap.std(ddof=1),
                    z_morf=(
                        (random_skill.mean() - morf.mean()) / random_sd if random_sd > 0 else np.nan
                    ),
                    morf_outside_null=bool(morf.mean() < np.percentile(random_skill, 2.5)),
                    **{f"{arm}_r2_fold": float(np.mean(result["r2_fold"][arm][j])) for arm in ARMS},
                    **{
                        f"{arm}_r2_pooled": float(np.mean(result["r2_pooled"][arm][j]))
                        for arm in ARMS
                    },
                )
            )
    return rows
