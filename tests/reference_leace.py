"""Verbatim copies of the array-level code of latent_leace.py (30 Oct 2026).

Importing the original module pulls in paper_common, fig_latent_heatmaps (which imports the theme
module and stats every case's latent file to build its case lists at import) and
fig_latents_paired -> fig_latent_pulse_focus, so the tests use these copies instead. Everything
below the "verbatim" marker is copied line for line (sed line ranges) from latent_leace.py:
85-105 (constants), 194-228 (fit_eraser, apply), 230-328 (leace_case), 361-391 (long_table),
529-692 (subject sweep), 695-716 (sweep_table). Only the shim above the marker is new: ``H`` holds the
fig_latent_heatmaps constants the copied code reads (fig_latent_heatmaps.py lines 301-308, 323,
325, 508-511, verbatim values), ``paper_common`` points the caches at a temporary directory and
``load_case`` returns the arrays a test registered in ``CASE_ARRAYS`` instead of reading a latent
file.
"""

# flake8: noqa
# fmt: off
from __future__ import annotations

import json
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd


def _slug(name):
    import re

    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


H = types.SimpleNamespace(
    N_FOLDS=5,
    ALPHA=10.0,
    SUBJ_LABELS=["age", "baseline_sbp", "baseline_dbp", "bmi", "height", "weight"],
    WINDOW_TXT={"3peak": "3-peak", "10s": "10 s"},
    _slug=_slug,
)
_TMP = Path(tempfile.mkdtemp(prefix="reference_leace_"))
paper_common = types.SimpleNamespace(CACHE_DIR=_TMP, LATEX_DIR=_TMP)
CASE_ARRAYS = {}  # (cohort, name, window) -> (Z, labels, groups)


def load_case(cohort, name, f, window):
    Z, labels, groups = CASE_ARRAYS[(cohort, name, window)]
    return Z.copy(), {k: v.copy() for k, v in labels.items()}, groups.copy()


# ---------------------------------------------------------------- verbatim from here
OUT = paper_common.LATEX_DIR / "final_results" / "latents_leace"
CACHE = paper_common.CACHE_DIR / "latent_leace"
N_FOLDS, ALPHA = H.N_FOLDS, H.ALPHA

CONCEPTS = {
    "none": [],
    "delta_sbp": ["delta_sbp"],
    "sbp": ["sbp"],
    "baseline_bp": ["baseline_sbp", "baseline_dbp"],
    "demographics": ["age", "bmi", "height", "weight"],
    "subject_level": list(H.SUBJ_LABELS),
}
CONCEPT_TXT = {
    "none": "no erasure",
    "delta_sbp": "ΔSBP",
    "sbp": "SBP",
    "baseline_bp": "baseline BP",
    "demographics": "demographics",
    "subject_level": "all subject-level",
}
TARGETS = ["delta_sbp", "delta_dbp", "sbp", "dbp", "baseline_sbp", "age"]


def fit_eraser(Ztr, C):
    """LEACE eraser on training rows; C = (n, k) concept matrix (may hold NaN). Returns (eraser or "
    "None, info)."""
    import torch
    from concept_erasure import LeaceEraser

    # a column missing on most training rows (or constant) is dropped instead of discarding every
    # row
    keep = [
        j
        for j in range(C.shape[1])
        if np.isfinite(C[:, j]).mean() >= 0.5 and np.nanstd(C[:, j]) > 0
    ]
    ok = np.isfinite(C[:, keep]).all(1) if keep else np.zeros(len(C), bool)
    if not keep or ok.sum() < 2:
        return None, {"cols": [], "n_fit": 0, "rank": 0}
    Cf = C[ok][:, keep]
    Cf = (Cf - Cf.mean(0)) / Cf.std(0)
    er = LeaceEraser.fit(torch.from_numpy(Ztr[ok]), torch.from_numpy(Cf))
    return er, {
        "cols": keep,
        "n_fit": int(ok.sum()),
        "rank": int(er.proj_left.shape[1]),
    }


def apply(er, Z: np.ndarray) -> np.ndarray:
    """Applies a fitted LEACE eraser to ``Z`` (identity when ``er`` is None)."""
    import torch

    if er is None:
        return Z
    with torch.no_grad():
        return er(torch.from_numpy(Z)).numpy()



def leace_case(
    cohort: str, name: str, f: Path, window: str, recompute: bool = False
) -> dict:
    """LEACE erasure + subject-disjoint ridge probes of one case, cached as json."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    c = CACHE / f"{cohort}__{H._slug(name)}__{window}.json"
    if c.exists() and not recompute:
        cached = json.load(open(c))
        # caches written before 24 Oct 2026 hold the fixed-alpha probe only -> recompute them with the tuned one
        if all("r2_fold_tuned" in cr for cr in cached["concepts"].values()):
            return cached
        print(f"  {cohort}/{name}@{window}: cache has no tuned probe -> recomputing", flush=True)
    t0 = time.time()
    Z, labels, groups = load_case(cohort, name, f, window)
    res = {
        "cohort": cohort,
        "name": name,
        "window": window,
        "latent": str(f),
        "n": int(len(Z)),
        "d": int(Z.shape[1]),
        "n_subj": int(len(np.unique(groups))),
        "concepts": {},
    }
    erasers = (
        {}
    )  # (concept, train-row hash) -> eraser: targets sharing a mask share folds
    for target in TARGETS:
        y_all = labels[target]
        ok = np.isfinite(y_all)
        Zt, y, g = Z[ok], y_all[ok], groups[ok]
        if len(np.unique(g)) < N_FOLDS or y.std() == 0:
            continue
        folds = list(GroupKFold(N_FOLDS).split(Zt, y, g))
        for concept, cols in CONCEPTS.items():
            Cm = np.stack([labels[k][ok] for k in cols], 1) if cols else None
            scores, pred, info = [], np.zeros(len(y)), []
            scores_t, pred_t, alpha_t = [], np.zeros(len(y)), []
            for tr, te in folds:
                assert not np.intersect1d(g[tr], g[te]).size
                if cols:
                    key = (concept, hash(np.flatnonzero(ok)[tr].tobytes()))
                    if key not in erasers:
                        erasers[key] = fit_eraser(Zt[tr], Cm[tr])
                    er, inf = erasers[key]
                    info.append(dict(inf, cols=[cols[j] for j in inf["cols"]]))
                    Ztr, Zte = apply(er, Zt[tr]), apply(er, Zt[te])
                else:
                    Ztr, Zte = Zt[tr], Zt[te]
                m = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)).fit(Ztr, y[tr])
                pred[te] = m.predict(Zte)
                t = y[te]
                scores.append(
                    1 - ((t - pred[te]) ** 2).sum() / ((t - t.mean()) ** 2).sum()
                )
                # TUNED probe (user, 24 Oct 2026; the one to read): fig_latent_pulse_focus.tuned_ridge = GridSearchCV over
                # ALPHAS, inner GroupKFold(3) over the TRAINING subjects, scoring r2, refit on all training rows -- the
                # same rule as the subject sweep's "tuned" curve.
                mt = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS},
                                  cv=GroupKFold(3), scoring="r2").fit(Ztr, y[tr], groups=g[tr])
                pred_t[te] = mt.predict(Zte)
                alpha_t.append(float(mt.best_params_["ridge__alpha"]))
                scores_t.append(
                    1 - ((t - pred_t[te]) ** 2).sum() / ((t - t.mean()) ** 2).sum()
                )
            r = res["concepts"].setdefault(
                concept,
                {"r2_fold": {}, "sd": {}, "r2_pooled": {}, "n": {}, "erasure": {},
                 "r2_fold_tuned": {}, "sd_tuned": {}, "r2_pooled_tuned": {}, "alpha_tuned": {}},
            )
            r["r2_fold_tuned"][target] = float(np.mean(scores_t))
            r["sd_tuned"][target] = float(np.std(scores_t, ddof=1))
            r["r2_pooled_tuned"][target] = float(
                1 - ((y - pred_t) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            )
            r["alpha_tuned"][target] = alpha_t
            r["r2_fold"][target] = float(np.mean(scores))
            r["sd"][target] = float(np.std(scores, ddof=1))
            r["r2_pooled"][target] = float(
                1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            )
            r["n"][target] = int(len(y))
            if info:
                r["erasure"][target] = info
            print(
                f"  {cohort}/{name}@{window}  {target:13s} erase {concept:14s} R² "
                f"{np.mean(scores):+.3f} "
                f"± {np.std(scores, ddof=1):.3f} | tuned {np.mean(scores_t):+.3f} ± {np.std(scores_t, ddof=1):.3f} "
                f"(alpha {np.median(alpha_t):g})",
                flush=True,
            )
    res["seconds"] = round(time.time() - t0, 1)
    CACHE.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(c, "w"), indent=1)
    return res


def long_table(results: list) -> pd.DataFrame:
    """Long DataFrame (cohort, case, window, target, concept, fold R², …) of the results."""
    rows = []
    for r in results:
        for concept, cr in r["concepts"].items():
            for t in cr["r2_fold"]:
                er = cr["erasure"].get(t, [])
                rows.append(
                    dict(
                        cohort=r["cohort"],
                        case=r["name"],
                        window=H.WINDOW_TXT[r["window"]],
                        d=r["d"],
                        n=cr["n"][t],
                        n_subj=r["n_subj"],
                        erased=concept,
                        target=t,
                        r2_fold=cr["r2_fold"][t],
                        r2_sd=cr["sd"][t],
                        r2_pooled=cr["r2_pooled"][t],
                        r2_fold_tuned=cr.get("r2_fold_tuned", {}).get(t, np.nan),
                        r2_sd_tuned=cr.get("sd_tuned", {}).get(t, np.nan),
                        r2_pooled_tuned=cr.get("r2_pooled_tuned", {}).get(t, np.nan),
                        alpha_tuned_median=float(np.median(cr["alpha_tuned"][t])) if t in cr.get("alpha_tuned", {}) else np.nan,
                        erased_cols=";".join(
                            sorted({c for e in er for c in e["cols"]})
                        ),
                        erasure_rank=max((e["rank"] for e in er), default=0),
                    )
                )
    return pd.DataFrame(rows)


SWEEP_CACHE = paper_common.CACHE_DIR / "latent_subject_sweep"
SWEEP_TARGETS = ["delta_sbp", "delta_dbp", "sbp"]
ALPHAS = np.logspace(-1, 7, 9)                    # fig_latent_pulse_focus.ALPHAS
MAX_R_POINTS = 129                               # every r for d <= 128; an even grid of 129 r values above
STRATA = (0, 20, 40, 60, np.inf)                 # |ΔSBP| strata of the macro skill (mmHg)


def macro_skill(y: np.ndarray, pred: np.ndarray, dsbp: np.ndarray) -> float:
    """Returns the macro skill: mean over non-empty |ΔSBP| strata of 1 - MAE(pred) / MAE(zero predictor).

    Args:
        y: Target values (the zero predictor predicts 0 for every row).
        pred: Predictions for the same rows.
        dsbp: ΔSBP of the rows, which defines the strata.
    """
    skills = []
    for lo, hi in zip(STRATA[:-1], STRATA[1:]):
        m = (np.abs(dsbp) >= lo) & (np.abs(dsbp) < hi)
        mae0 = np.abs(y[m]).mean() if m.any() else 0.0
        if m.any() and mae0 > 0:
            skills.append(1.0 - np.abs(pred[m] - y[m]).mean() / mae0)
    return float(np.mean(skills)) if skills else float("nan")


def _stats(X, y):
    return dict(n=len(y), sx=X.sum(0), sxx=X.T @ X, sy=y.sum(), sxy=X.T @ y, syy=float(y @ y))


def _add(*ss):
    return {k: sum(s[k] for s in ss) for k in ss[0]}


def _fit(st, P, alphas):
    """Scaler + ridge on the projected training rows (sufficient stats st); returns [(beta, a)] per alpha in the RAW space."""
    n = st["n"]
    mu, ym = st["sx"] / n, st["sy"] / n
    C = st["sxx"] / n - np.outer(mu, mu)
    cxy = st["sxy"] / n - mu * ym
    S, s = P @ C @ P, P @ cxy
    sd = np.sqrt(np.clip(np.diag(S), 0, None))
    sd[sd < 10 * np.finfo(float).eps] = 1.0       # sklearn _handle_zeros_in_scale
    A0, b = n * (S / sd[:, None] / sd[None, :]), n * (s / sd)
    out = []
    for al in alphas:
        w = np.linalg.solve(A0 + al * np.eye(len(b)), b)
        beta = P @ (w / sd)
        out.append((beta, ym - mu @ beta))
    return out


def _sse(st, beta, a):
    """Sum of squared errors of y ≈ a + x·beta on the rows of st (exact, from the stats)."""
    return (st["syy"] - 2 * (a * st["sy"] + beta @ st["sxy"]) + st["n"] * a * a
            + 2 * a * (beta @ st["sx"]) + beta @ st["sxx"] @ beta)


def _sst(st):
    return st["syy"] - st["sy"] ** 2 / st["n"]


def _subject_sums(X, g):
    u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    S = np.zeros((len(u), X.shape[1]))
    np.add.at(S, inv, X)
    return S, cnt


def _between_frac(M, V):
    """Fraction of the (unweighted, centred) between-subject variance of subject means M lying in span(V)."""
    Mc = M - M.mean(0)
    tot = (Mc ** 2).sum()
    return float(((Mc @ V) ** 2).sum() / tot) if tot > 0 else float("nan")


def _ss(Xte, g, P):
    """(between-subject SS, total SS) of the projected held-out latent, raw space, row-weighted. Absolute amounts, not the
    'R² subj' ratio: these latents are near low-rank, so the top subject-mean directions also hold most of the within-
    subject variance and the ratio stays ~0.4 after 99.8 % of the between-subject variance is gone (checked 22 Oct 2026)."""
    Xp = Xte @ P
    Xp = Xp - Xp.mean(0)
    S, cnt = _subject_sums(Xp, g)
    return float(((S ** 2) / cnt[:, None]).sum()), float((Xp ** 2).sum())


def subject_sweep_case(cohort, name, f, window, recompute=False):
    from sklearn.model_selection import GroupKFold
    c = SWEEP_CACHE / f"{cohort}__{H._slug(name)}__{window}.json"
    if c.exists() and not recompute:
        cached = json.load(open(c))
        if "macro_skill_tuned" in cached["targets"].get("delta_sbp", {}):   # older caches lack the macro skill
            return cached
    t0 = time.time()
    Z, labels, groups = load_case(cohort, name, f, window)
    Z = Z - Z.mean(0)                             # shift only (every fit is affine-invariant to it); keeps the stats exact
    d = Z.shape[1]
    res = {"cohort": cohort, "name": name, "window": window, "latent": str(f), "n": int(len(Z)), "d": int(d),
           "n_subj": int(len(np.unique(groups))), "targets": {}}
    for target in SWEEP_TARGETS:
        ok = np.isfinite(labels[target])
        X, y, g = Z[ok], labels[target][ok], groups[ok]
        dsbp = labels["delta_sbp"][ok]
        folds = list(GroupKFold(N_FOLDS).split(X, y, g))
        # principal directions of the training subjects' mean latents, per fold
        Vs, ranks = [], []
        for tr, _ in folds:
            S, cnt = _subject_sums(X[tr], g[tr])
            M = S / cnt[:, None]
            _, sv, vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
            rank = int((sv > sv[0] * 1e-10).sum())
            Vs.append((vt[:rank].T, M, sv[:rank] ** 2))
            ranks.append(rank)
        r_max = min(min(ranks), d)
        rs = sorted(set(np.round(np.linspace(0, r_max, min(r_max + 1, MAX_R_POINTS))).astype(int).tolist()))
        sse = {k: np.zeros(len(rs)) for k in ("fixed", "tuned")}
        fold_r2 = {k: np.zeros((len(folds), len(rs))) for k in ("fixed", "tuned")}
        frac_tr, frac_te, b_left, t_left, alpha_sel = (np.zeros((len(folds), len(rs))) for _ in range(5))
        pred = {k: np.zeros((len(rs), len(y))) for k in ("fixed", "tuned")}   # held-out predictions, pooled over folds
        for i, (tr, te) in enumerate(folds):
            V, M_tr, ev = Vs[i]
            st_tr, st_te = _stats(X[tr], y[tr]), _stats(X[te], y[te])
            inner = list(GroupKFold(3).split(X[tr], y[tr], g[tr]))
            parts = [_stats(X[tr][iv], y[tr][iv]) for _, iv in inner]
            S_te, cnt_te = _subject_sums(X[te], g[te])
            M_te = S_te / cnt_te[:, None]
            b0, t0_ = _ss(X[te], g[te], np.eye(d))
            for j, r in enumerate(rs):
                Vr = V[:, :r]
                P = np.eye(d) - Vr @ Vr.T
                frac_tr[i, j] = float(ev[:r].sum() / ev.sum())
                frac_te[i, j] = _between_frac(M_te, Vr) if r else 0.0
                b_r, t_r = _ss(X[te], g[te], P)
                b_left[i, j], t_left[i, j] = b_r / b0, t_r / t0_
                # tuned: GridSearchCV(scoring r2) = mean inner-fold R², first best alpha on ties, refit on all training rows
                inner_r2 = np.zeros(len(ALPHAS))
                for k in range(3):
                    fits = _fit(_add(*[parts[m] for m in range(3) if m != k]), P, ALPHAS)
                    inner_r2 += np.array([1 - _sse(parts[k], b, a0) / _sst(parts[k]) for b, a0 in fits]) / 3
                best = int(np.argmax(inner_r2))
                alpha_sel[i, j] = ALPHAS[best]
                for key, al in (("fixed", ALPHA), ("tuned", ALPHAS[best])):
                    (beta, a0), = _fit(st_tr, P, [al])
                    e = _sse(st_te, beta, a0)
                    pred[key][j, te] = a0 + X[te] @ beta
                    sse[key][j] += e
                    fold_r2[key][i, j] = 1 - e / _sst(st_te)
        sst_all = float(((y - y.mean()) ** 2).sum())
        res["targets"][target] = {
            "r": rs, "rank_per_fold": ranks,
            "frac_removed_train": frac_tr.mean(0).tolist(), "frac_removed_heldout": frac_te.mean(0).tolist(),
            "between_left_heldout": b_left.mean(0).tolist(), "total_left_heldout": t_left.mean(0).tolist(),
            "alpha_tuned_median": np.median(alpha_sel, 0).tolist(),
            **{f"r2_fold_{k}": fold_r2[k].mean(0).tolist() for k in fold_r2},
            **{f"r2_sd_{k}": fold_r2[k].std(0, ddof=1).tolist() for k in fold_r2},
            **{f"r2_pooled_{k}": (1 - sse[k] / sst_all).tolist() for k in sse},
            **{f"macro_skill_{k}": [macro_skill(y, pred[k][j], dsbp) for j in range(len(rs))] for k in pred}}
        t = res["targets"][target]
        print(f"  {cohort}/{name}@{window} {target:10s} r 0..{rs[-1]}  fixed R² {t['r2_fold_fixed'][0]:+.3f} -> "
              f"{t['r2_fold_fixed'][-1]:+.3f} | tuned {t['r2_fold_tuned'][0]:+.3f} -> {t['r2_fold_tuned'][-1]:+.3f} "
              f"| held-out between left {t['between_left_heldout'][-1]:.3f}, total left {t['total_left_heldout'][-1]:.3f}",
              flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    SWEEP_CACHE.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(c, "w"), indent=1)
    return res


def sweep_table(results, out_name="subject_sweep.csv"):
    """ΔSBP R² (fixed / tuned) at r = 0 and at 50 / 90 / 100 % of the training between-subject variance removed."""
    rows = []
    for r in results:
        for tgt, t in r["targets"].items():
            fr = np.array(t["frac_removed_train"])
            for lvl in (0.0, 0.5, 0.9, 1.0):
                hit = fr >= lvl - 1e-9          # fr tops out just below 1.0: argmax of an all-False mask would give r = 0
                j = 0 if lvl == 0 else (int(np.argmax(hit)) if hit.any() else len(fr) - 1)
                rows.append(dict(cohort=r["cohort"], case=r["name"], window=H.WINDOW_TXT[r["window"]], d=r["d"],
                                 target=tgt, level=lvl, r=t["r"][j], frac_train=fr[j],
                                 frac_heldout=t["frac_removed_heldout"][j], between_left_heldout=t["between_left_heldout"][j],
                                 total_left_heldout=t["total_left_heldout"][j],
                                 r2_fixed=t["r2_fold_fixed"][j], r2_fixed_sd=t["r2_sd_fixed"][j],
                                 r2_tuned=t["r2_fold_tuned"][j], r2_tuned_sd=t["r2_sd_tuned"][j],
                                 macro_skill_fixed=t["macro_skill_fixed"][j], macro_skill_tuned=t["macro_skill_tuned"][j],
                                 alpha_tuned=t["alpha_tuned_median"][j]))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / out_name, index=False)
    print("saved", OUT / out_name)
    return df
