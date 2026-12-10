"""Verbatim copies of the array-level code of latent_morf_lerf.py (30 Oct 2026).

The original module imports paper_common, fig_latent_heatmaps and latent_leace at import (see
reference_leace.py for why the tests avoid that). Everything below the "verbatim" marker is copied
line for line (sed line ranges) from latent_morf_lerf.py: 64 + 68-70 (constants), 81-221
(identity_scores, tuned_probe, _seed_of, morf_lerf_case), 243-271 (morf_lerf_table). The shim
binds ``L`` to tests.reference_leace (the copied latent_leace code) and ``H`` to its constants; the
table writer's default ``out_dir`` is a temporary directory.
"""

# flake8: noqa
# fmt: off
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import reference_leace as L

H = L.H
paper_common = L.paper_common
TABLE_OUT = L._TMP / "tables"

# ---------------------------------------------------------------- verbatim from here
CACHE = paper_common.CACHE_DIR / "latent_morf_lerf"
K_PERCENT = list(range(0, 101, 5))
ARMS = ("morf", "lerf", "random")
DEFAULT_SEED = 42  # project default: a run directory without a seed_<s> level is the seed-42 run


def identity_scores(latent: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Returns eta² per column: between-subject sum of squares over total sum of squares (row-weighted).

    Args:
        latent: (n, d) latent rows.
        groups: (n,) subject of each row.
    """
    centred = latent - latent.mean(0)
    sums, counts = L._subject_sums(centred, groups)
    between = (sums**2 / counts[:, None]).sum(0)
    total = (centred**2).sum(0)
    return np.divide(between, total, out=np.zeros_like(total), where=total > 0)


def tuned_probe(latent: np.ndarray, target: np.ndarray, groups: np.ndarray) -> tuple:
    """Fits the subject sweep's tuned probe (its r = 0 case) on intact rows.

    Same rule as latent_leace.subject_sweep_case: alpha = the first best mean inner-fold R² over
    latent_leace.ALPHAS with GroupKFold(3) over the subjects, then refit on all rows.

    Args:
        latent: (n, d) training rows.
        target: (n,) training targets.
        groups: (n,) subject of each row.

    Returns:
        (beta, intercept, alpha), beta in the raw latent space.
    """
    from sklearn.model_selection import GroupKFold

    no_projection = np.eye(latent.shape[1])
    inner = list(GroupKFold(3).split(latent, target, groups))
    parts = [L._stats(latent[iv], target[iv]) for _, iv in inner]
    inner_r2 = np.zeros(len(L.ALPHAS))
    for k in range(3):
        fits = L._fit(L._add(*[parts[m] for m in range(3) if m != k]), no_projection, L.ALPHAS)
        inner_r2 += np.array([1 - L._sse(parts[k], b, a0) / L._sst(parts[k]) for b, a0 in fits]) / 3
    alpha = float(L.ALPHAS[int(np.argmax(inner_r2))])
    ((beta, intercept),) = L._fit(L._stats(latent, target), no_projection, [alpha])
    return beta, intercept, alpha


def _seed_of(latent_file: Path) -> int | None:
    """Returns the training seed of the run behind a latent file (from its checkpoint path), None if unknown."""
    z = np.load(latent_file, allow_pickle=True)
    if "ckpt" not in z.files:
        return None
    match = re.search(r"seed_(\d+)", str(z["ckpt"]))
    return int(match.group(1)) if match else DEFAULT_SEED


def morf_lerf_case(cohort: str, name: str, f: Path, window: str, repeats: int = 20, recompute: bool = False) -> dict:
    """Permutation MoRF / LeRF / random-order corruption of one case's latent, cached as json.

    Args:
        cohort: Cohort of the latent rows (vitalDB, pulseDB, aurora_amb).
        name: Case display name.
        f: Latent .npz file.
        window: "3peak" or "10s".
        repeats: Row permutations (and random dim orders) per fold.
        recompute: Ignore an existing cache file.

    Returns:
        Per arm, the macro skill, pooled R² and fold-mean R² as [k][repeat] lists, plus the per-fold eta² and alpha.
    """
    from sklearn.model_selection import GroupKFold

    cache = CACHE / f"{cohort}__{H._slug(name)}__{window}.json"
    if cache.exists() and not recompute:
        cached = json.load(open(cache))
        if cached["repeats"] == repeats and cached.get("basis") == "pca":  # raw-dim caches (first 25 Oct run) recompute
            return cached
    t_start = time.time()
    latent, labels, groups = L.load_case(cohort, name, f, window)
    latent = latent - latent.mean(0)  # as the sweep: shift only, every fit is affine-invariant to it
    ok = np.isfinite(labels["delta_sbp"])
    x, y, g = latent[ok], labels["delta_sbp"][ok], groups[ok]
    d = x.shape[1]
    folds = list(GroupKFold(L.N_FOLDS).split(x, y, g))
    pred = {arm: np.zeros((len(K_PERCENT), repeats, len(y))) for arm in ARMS}
    fold_r2 = {arm: np.zeros((len(folds), len(K_PERCENT), repeats)) for arm in ARMS}
    var_permuted = {arm: np.zeros((len(folds), len(K_PERCENT), repeats)) for arm in ARMS}
    eta2, alphas, ranks, n_comp = [], [], [], []
    for i, (tr, te) in enumerate(folds):
        assert not np.intersect1d(g[tr], g[te]).size
        beta, intercept, alpha = tuned_probe(x[tr], y[tr], g[tr])
        eigval, eigvec = np.linalg.eigh(np.cov(x[tr].T))
        eigval, eigvec = eigval[::-1], eigvec[:, ::-1]
        rank = int((eigval > eigval[0] * 1e-10).sum())
        components, var_share = eigvec[:, :rank], eigval[:rank] / eigval[:rank].sum()
        score = identity_scores(x[tr] @ components, g[tr])
        order = np.argsort(-score, kind="stable")
        sizes = [int(round(k * rank / 100)) for k in K_PERCENT]
        eta2.append(score.tolist())
        alphas.append(alpha)
        ranks.append(rank)
        n_comp.append(sizes)
        x_te, y_te = x[te], y[te]
        intact = intercept + x_te @ beta
        weight = components.T @ beta  # the probe's weight on each component score
        sst = ((y_te - y_te.mean()) ** 2).sum()
        for b in range(repeats):
            rng = np.random.default_rng([i, b])
            rows = rng.permutation(len(te))
            random_order = rng.permutation(rank)
            shift = ((x_te[rows] - x_te) @ components) * weight  # prediction change once a component is permuted
            # each arm permutes the first m components of one fixed order, so its shifts are prefix sums of that order
            arm_orders = {"morf": order, "lerf": order[::-1], "random": random_order}
            prefix = {a: np.hstack([np.zeros((len(te), 1)), np.cumsum(shift[:, o], 1)]) for a, o in arm_orders.items()}
            var_prefix = {a: np.concatenate([[0.0], np.cumsum(var_share[o])]) for a, o in arm_orders.items()}
            for j, m in enumerate(sizes):
                for arm in ARMS:
                    p = intact + prefix[arm][:, m]
                    pred[arm][j, b, te] = p
                    fold_r2[arm][i, j, b] = 1 - ((y_te - p) ** 2).sum() / sst
                    var_permuted[arm][i, j, b] = var_prefix[arm][m]
    # k = 100 %: every arm permutes every component with the same rows (equal up to the order of the sum)
    assert np.allclose(pred["morf"][-1], pred["lerf"][-1], rtol=0, atol=1e-9)
    assert np.allclose(pred["morf"][-1], pred["random"][-1], rtol=0, atol=1e-9)
    sst_all = ((y - y.mean()) ** 2).sum()
    res = {
        "cohort": cohort, "name": name, "window": window, "latent": str(f), "seed": _seed_of(f),
        "n": int(len(y)), "d": int(d), "n_subj": int(len(np.unique(g))), "repeats": repeats,
        "basis": "pca", "k_percent": K_PERCENT, "rank": ranks, "n_components": n_comp, "alpha_tuned": alphas,
        "eta2": eta2,
        "macro_skill": {a: [[L.macro_skill(y, pred[a][j, b], y) for b in range(repeats)] for j in range(len(K_PERCENT))]
                        for a in ARMS},
        "r2_pooled": {a: (1 - ((pred[a] - y) ** 2).sum(-1) / sst_all).tolist() for a in ARMS},
        "r2_fold": {a: fold_r2[a].mean(0).tolist() for a in ARMS},
        "var_permuted": {a: var_permuted[a].mean(0).tolist() for a in ARMS},
    }
    res["seconds"] = round(time.time() - t_start, 1)
    ms = {a: np.array(res["macro_skill"][a]) for a in ARMS}
    half = K_PERCENT.index(50)
    print(f"  {cohort}/{name}@{window}  macro skill intact {ms['morf'][0].mean():+.3f} | 50 %: MoRF "
          f"{ms['morf'][half].mean():+.3f}  LeRF {ms['lerf'][half].mean():+.3f}  random "
          f"{ms['random'][half].mean():+.3f} [{np.percentile(ms['random'][half], 2.5):+.3f}, "
          f"{np.percentile(ms['random'][half], 97.5):+.3f}]  ({res['seconds']} s)", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(cache, "w"), indent=1)
    return res


def morf_lerf_table(results: list, out_name: str, out_dir: Path = TABLE_OUT) -> pd.DataFrame:
    """Writes the per-k summary (MoRF, LeRF, random band, gap, z) of every case to out_dir/out_name."""
    rows = []
    for r in results:
        for j, k in enumerate(r["k_percent"]):
            ms = {a: np.array(r["macro_skill"][a][j]) for a in ARMS}
            rnd, morf = ms["random"], ms["morf"]
            gap = ms["lerf"] - morf  # paired per repeat: the arms share each repeat's row permutation
            rnd_sd = rnd.std(ddof=1)
            rows.append(dict(
                cohort=r["cohort"], case=r["name"], window=H.WINDOW_TXT[r["window"]], seed=r["seed"], d=r["d"],
                n=r["n"], n_subj=r["n_subj"], rank_mean=float(np.mean(r["rank"])), k_percent=k,
                n_components_mean=float(np.mean([s[j] for s in r["n_components"]])),
                **{f"{a}_var_permuted": float(np.mean(r["var_permuted"][a][j])) for a in ARMS},
                morf_skill=morf.mean(), morf_skill_sd=morf.std(ddof=1),
                lerf_skill=ms["lerf"].mean(), lerf_skill_sd=ms["lerf"].std(ddof=1),
                random_skill=rnd.mean(), random_skill_sd=rnd_sd,
                random_lo=np.percentile(rnd, 2.5), random_hi=np.percentile(rnd, 97.5),
                gap_skill=gap.mean(), gap_skill_sd=gap.std(ddof=1),
                z_morf=(rnd.mean() - morf.mean()) / rnd_sd if rnd_sd > 0 else np.nan,
                morf_outside_null=bool(morf.mean() < np.percentile(rnd, 2.5)),
                **{f"{a}_r2_fold": float(np.mean(r["r2_fold"][a][j])) for a in ARMS},
                **{f"{a}_r2_pooled": float(np.mean(r["r2_pooled"][a][j])) for a in ARMS},
            ))
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / out_name, index=False)
    print("saved", out_dir / out_name)
    return df
