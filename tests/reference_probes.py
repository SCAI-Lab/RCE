"""Verbatim copies of the original probe code, the reference side of tests/test_probes.py.

Inlined (not imported) because the originals cannot be imported without side effects:

* ``probe_r2`` - fig_latent_heatmaps.py (module imports paper_common, the
  SCAI theme and matplotlib, and reads PROBE_MODELS paths at import);
* ``tuned_ridge`` + ``ALPHAS`` - fig_latent_pulse_focus.py (imports
  fig_latent_heatmaps and paper_common);
* ``tuned_probe`` - latent_metrics_table.py (imports paper_common);
* the inline probe code of the probe_analysis scripts, which runs at module level
  (loads latents on import); each block is wrapped in a function, body unchanged.

subject_disjoint_table.py has no import side effects and is imported by path in the tests.
Copied 30 Oct 2026; style deliberately left as in the originals (excluded from review, not from
flake8: kept flake8-clean).
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS, ALPHA = 5, 10.0  # fig_latent_heatmaps.py line 325
ALPHAS = np.logspace(-1, 7, 9)  # fig_latent_pulse_focus.py line 214


# --- fig_latent_heatmaps.probe_r2 (lines 407-438), verbatim ---------------------------------
def probe_r2(Z, y, groups, n_folds=N_FOLDS, alpha=ALPHA):
    """Subject-disjoint ridge probe: scaler + ridge fit on the training subjects of each fold "
    "only."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = np.isfinite(y)
    Z, y, g = Z[ok], y[ok], groups[ok]
    nan = dict(fold=float("nan"), sd=float("nan"), pooled=float("nan"), n=int(ok.sum()))
    if len(np.unique(g)) < n_folds or y.std() == 0:
        return nan
    scores, pred = [], np.zeros(len(y))
    for tr, te in GroupKFold(n_folds).split(Z, y, g):
        assert not np.intersect1d(g[tr], g[te]).size
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Z[tr], y[tr])
        pred[te] = m.predict(Z[te])
        t = y[te]
        scores.append(
            1 - ((t - pred[te]) ** 2).sum() / ((t - t.mean()) ** 2).sum()
        )  # vs the fold's own mean
    return dict(
        fold=float(np.mean(scores)),
        sd=float(np.std(scores, ddof=1)),
        pooled=float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        n=int(ok.sum()),
    )


# --- fig_latent_pulse_focus.tuned_ridge (lines 217-233), verbatim ---------------------------
def tuned_ridge(steps=(), groups=True):
    """Pipeline(steps + Ridge) with alpha chosen by an inner 3-fold split of the TRAINING rows."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
    from sklearn.pipeline import make_pipeline

    return GridSearchCV(
        make_pipeline(*steps, Ridge()),
        {"ridge__alpha": ALPHAS},
        cv=GroupKFold(3) if groups else KFold(3, shuffle=True, random_state=0),
        scoring="r2",
    )


# --- latent_metrics_table.tuned_probe (lines 130-150), verbatim -----------------------------
def tuned_probe(Z, y, g):
    """Outer GroupKFold-5 over subjects; α chosen inside each training fold by an inner "
    "GroupKFold-3 (never sees the test subjects)."""
    oof, sc, alphas = np.zeros(len(y)), [], []
    for tr, te in GroupKFold(5).split(Z, y, g):
        gs = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": np.logspace(-1, 5, 7)},
            cv=GroupKFold(3),
            scoring="r2",
        ).fit(Z[tr], y[tr], groups=g[tr])
        oof[te] = gs.predict(Z[te])
        t = y[te]
        alphas.append(float(gs.best_params_["ridge__alpha"]))
        sc.append(1 - ((t - oof[te]) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return dict(
        r2=float(np.mean(sc)),
        sd=float(np.std(sc, ddof=1)),
        corr=float(np.corrcoef(oof, y)[0, 1]),
        alpha=float(np.median(alphas)),
    )


# --- baselines_latent.py / e512_probe.py / r1c10s_probe.py loop body (after subsampling) ----
def baselines_row(Z, S, y, b):  # noqa: N803 - original names
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    _, I = NearestNeighbors(n_neighbors=60).fit(Zs).kneighbors(Zs)  # noqa: E741
    same = S[I] == S[:, None]
    xs = np.array(
        [y[I[i][~same[i]][:10]].mean() if (~same[i]).sum() >= 3 else np.nan for i in range(len(y))]
    )
    ok = ~np.isnan(xs)

    def probe(t):
        good = np.isfinite(t)
        pr = np.zeros(good.sum())
        Zg, Sg, tg = Zs[good], S[good], t[good]
        for tr, te in GroupKFold(5).split(Zg, tg, Sg):
            pr[te] = Ridge(alpha=10).fit(Zg[tr], tg[tr]).predict(Zg[te])
        return float(1 - ((tg - pr) ** 2).sum() / ((tg - tg.mean()) ** 2).sum())

    within = sum(((Zs[S == u] - Zs[S == u].mean(0)) ** 2).sum() for u in np.unique(S))
    return dict(
        D=int(Z.shape[1]),
        n=len(Z),
        subj=int(len(np.unique(S))),
        subject_nn=round(float(same[:, 1:11].mean()), 3),
        var_subject=round(float(1 - within / ((Zs - Zs.mean(0)) ** 2).sum()), 3),
        xsubj_r=round(float(np.corrcoef(y[ok], xs[ok])[0, 1]), 3),
        probe_dsbp=round(probe(y), 3),
        probe_baseline=round(probe(b), 3),
    )


# --- contrastive_probe.py loop body (after subsampling) -------------------------------------
def contrastive_row(Z, sb, ys, yd):  # noqa: N803 - original names
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    Zk = PCA(n_components=min(16, Zs.shape[1]), random_state=0).fit_transform(Zs)
    Zk = (Zk - Zk.mean(0)) / (Zk.std(0) + 1e-8)

    def probe(M_, y):
        pr = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(M_, y, sb):
            pr[te] = Ridge(alpha=10).fit(M_[tr], y[tr]).predict(M_[te])
        return float(1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    _, I = NearestNeighbors(n_neighbors=60).fit(Zs).kneighbors(Zs)  # noqa: E741
    same = sb[I] == sb[:, None]

    def xr(y):
        xs = np.array(
            [
                y[I[i][~same[i]][:10]].mean() if (~same[i]).sum() >= 3 else np.nan
                for i in range(len(y))
            ]
        )
        ok = ~np.isnan(xs)
        return float(np.corrcoef(y[ok], xs[ok])[0, 1])

    return dict(
        D=int(Z.shape[1]),
        n=len(Z),
        sbp16=round(probe(Zk, ys), 3),
        dbp16=round(probe(Zk, yd), 3),
        sbp_raw=round(probe(Zs, ys), 3),
        dbp_raw=round(probe(Zs, yd), 3),
        xsubj_sbp=round(xr(ys), 3),
        xsubj_dbp=round(xr(yd), 3),
        subject_nn=round(float(same[:, 1:11].mean()), 3),
    )


# --- pca_probe.py / pca_probe_10s.py per-latent loop over KS (after subsampling) ------------
def pca_probe_row(Z, sb, y, KS):  # noqa: N803 - original names
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    row = []
    for k in KS:
        Zk = PCA(n_components=min(k, Z.shape[1]), random_state=0).fit_transform(Z)
        Zk = (Zk - Zk.mean(0)) / (Zk.std(0) + 1e-8)
        pr = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(Zk, y, sb):
            pr[te] = Ridge(alpha=10).fit(Zk[tr], y[tr]).predict(Zk[te])
        row.append(float(1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    return row


# --- pca_probe_arch.py per-latent body (no subsampling below 8000 rows) ---------------------
def pca_arch_row(Z, y, sub, K):  # noqa: N803 - original names
    idx = np.arange(len(Z))
    Zk = PCA(n_components=min(K, Z.shape[1]), random_state=0).fit_transform(Z[idx])
    r2 = []
    for tr, te in GroupKFold(5).split(Zk, y[idx], sub[idx]):
        m = Ridge(alpha=10).fit(Zk[tr], y[idx][tr])
        p = m.predict(Zk[te])
        t = y[idx][te]
        r2.append(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return dict(
        k=K, D=int(Z.shape[1]), r2=float(np.mean(r2)), sd=float(np.std(r2, ddof=1)), n=int(len(idx))
    )


# --- order_metrics.py loop body (after row selection) ---------------------------------------
def order_row(Z, S, y):  # noqa: N803 - original names
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    _, I = NearestNeighbors(n_neighbors=60).fit(Z).kneighbors(Z)  # noqa: E741
    same = S[I] == S[:, None]
    xs = np.array(
        [y[I[i][~same[i]][:10]].mean() if (~same[i]).sum() >= 3 else np.nan for i in range(len(y))]
    )
    ok = ~np.isnan(xs)
    pr = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Z, y, S):
        pr[te] = Ridge(alpha=10).fit(Z[tr], y[tr]).predict(Z[te])
    return dict(
        D=int(Z.shape[1]),
        n=len(y),
        subject_nn=round(float(same[:, 1:11].mean()), 3),
        xsubj_r=round(float(np.corrcoef(y[ok], xs[ok])[0, 1]), 3),
        probe_r2=round(float(1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3),
    )
