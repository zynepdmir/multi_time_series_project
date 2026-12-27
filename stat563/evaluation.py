"""Forecast evaluation: common target, accuracy measures and forecast-comparison tests."""
import time

import numpy as np
import pandas as pd
from scipy import stats

from .config import QUANTS, HORIZONS
from . import forecasting as fc


# --- loss differentials and tests ------------------------------------------------
def nw_lrv(x, L):
    """Newey-West (Bartlett) long-run variance with L lags."""
    x = np.asarray(x, float); x = x - x.mean(); n = len(x)
    v = x @ x / n
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (x[l:] @ x[:-l]) / n
    return v


def dm_loss(d, h):
    """Diebold-Mariano test on a loss differential d. h-step errors from consecutive origins
    overlap (MA(h-1) under H0): Newey-West variance with h-1 lags, Harvey-Leybourne-Newbold
    factor, t(n-1). (HLN derived the factor for the rectangular kernel; Bartlett weights
    keep the variance positive and make the test more conservative.)"""
    d = np.asarray(d, float); n = len(d)
    stat = d.mean() / np.sqrt(nw_lrv(d, h - 1) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


def dm_test(e1, e2, h):
    return dm_loss(np.square(e1) - np.square(e2), h)


def clark_west(e_small, e_large, h):
    """Clark-West test for nested models (H1: the larger model forecasts better), HAC h-1."""
    f = e_small ** 2 - (e_large ** 2 - (e_large - e_small) ** 2)
    stat = f.mean() / np.sqrt(nw_lrv(f, h - 1) / len(f))
    return stat, stats.norm.sf(stat)


def pinball(y, q):
    """Pinball loss averaged over the quantile levels: one value per forecast."""
    u = y[:, None] - q
    tau = np.asarray(QUANTS)[None, :]
    return np.mean((tau - (u < 0)) * u, axis=1)


def kupiec(miss, a):
    miss = np.asarray(miss, bool); n = len(miss); x = miss.sum(); ph = x / n
    ll = lambda p: (n - x) * np.log(1 - p) + (x * np.log(p) if x > 0 else 0)
    lr = -2 * (ll(a) - (0 if ph in (0, 1) else ll(ph)))
    return stats.chi2.sf(lr, 1)


def mase_scale(y, h):
    """In-sample MAE of the naive forecast 'next h-month change = last h-month change' (x100)."""
    ch = y[h:] - y[:-h]
    return 100 * np.mean(np.abs(ch[h:] - ch[:-h]))


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (n - i) * p[k])); adj[k] = run
    return adj


# --- rolling-origin loop ----------------------------------------------------------
def run_cv(LV, models, origins, H_max, window="expanding", w_slide=84, verbose=True):
    """Every model re-estimated at every origin on data up to the origin only. Stores the
    common target: 100 * (log KFE at T+h - log KFE at T) for actuals, points and quantiles."""
    fc.reset_rng(); fc.YW_LOG.clear()
    n = len(LV); labels = [str(p) for p in LV.index]
    names = list(models)
    O = len(origins)
    act = np.full((O, H_max), np.nan); scale = np.full((O, H_max), np.nan)
    pts = np.full((O, H_max, len(names)), np.nan)
    qf = np.full((O, H_max, len(QUANTS), len(names)), np.nan)
    secs = dict.fromkeys(names, 0.0); kr = []
    lk = LV["lKFE"].to_numpy()
    for i, T0 in enumerate(origins):
        T1 = 0 if window == "expanding" else T0 - w_slide + 1
        tr = LV.iloc[T1:T0 + 1]
        assert window == "expanding" or len(tr) == w_slide, "sliding window has the wrong length"
        y0 = lk[T0]
        hs = np.arange(1, min(H_max, n - 1 - T0) + 1)
        act[i, hs - 1] = 100 * (lk[T0 + hs] - y0)
        ytr = tr["lKFE"].to_numpy()
        scale[i] = [mase_scale(ytr, h) for h in range(1, H_max + 1)]
        for j, m in enumerate(names):
            t0 = time.perf_counter()
            try:
                out = models[m](tr)
                pts[i, :, j] = 100 * (out["point"] - y0)
                if out.get("q") is not None:
                    qf[i, :, :, j] = 100 * (out["q"] - y0)
                if m == "VECM":
                    kr.append(dict(window_end=labels[T0], K=out["K"], r=out["r"]))
            except Exception as e:                                   # noqa: BLE001
                print(f"  {m} failed at origin {labels[T0]}: {e}")
            secs[m] += time.perf_counter() - t0
        if verbose and (i + 1) % 10 == 0:
            print(f"  {window}: {i + 1}/{O} origins done")
    err = act[:, :, None] - pts
    return dict(act=act, fc=pts, qf=qf, err=err, scale=scale, names=names, secs=secs,
                kr=pd.DataFrame(kr), yw=list(fc.YW_LOG), window=window,
                labels=[labels[o] for o in origins])


def _E(cv, h, mods, keep=None):
    keep = np.ones(len(cv["labels"]), bool) if keep is None else keep
    J = [cv["names"].index(m) for m in mods]
    E = cv["err"][keep, h - 1][:, J]
    ok = ~np.isnan(E).any(1)
    return E[ok], ok, keep


def accuracy_table(cv, mods, keep=None, hs=HORIZONS):
    rows = []
    for h in hs:
        E, ok, keep_ = _E(cv, h, mods, keep)
        S = cv["scale"][keep_, h - 1][ok]
        rmse = np.sqrt((E ** 2).mean(0))
        for j, m in enumerate(mods):
            rows.append(dict(h=h, n_origins=len(E), model=m, RMSE=rmse[j], MAE=np.abs(E[:, j]).mean(),
                             MASE=(np.abs(E[:, j]) / S).mean(),
                             rel_RMSE_vs_VAR_infl=rmse[j] / rmse[mods.index("VAR_infl")] if "VAR_infl" in mods else np.nan,
                             rel_RMSE_vs_RW=rmse[j] / rmse[mods.index("RW")] if "RW" in mods else np.nan))
    return pd.DataFrame(rows)


def cw_table(cv, pairs, mods, keep=None):
    rows = []
    for h in HORIZONS:
        E, _, _ = _E(cv, h, mods, keep)
        block = []
        for big, small in pairs:
            eb, es = E[:, mods.index(big)], E[:, mods.index(small)]
            st, p = (np.nan, np.nan) if np.allclose(eb, es) else clark_west(es, eb, h)
            block.append(dict(h=h, n_origins=len(E), nw_lags=h - 1, model=big, nested_benchmark=small,
                              rel_RMSE=np.sqrt((eb ** 2).mean() / (es ** 2).mean()),
                              CW_stat=st, p_large_better=p))
        ph = holm([b["p_large_better"] for b in block])
        for b, q in zip(block, ph):
            b["p_holm"] = q
        rows += block
    return pd.DataFrame(rows)


def dm_table(cv, pairs, mods, keep=None):
    rows = []
    for h in HORIZONS:
        E, _, _ = _E(cv, h, mods, keep)
        block = []
        for m, b in pairs:
            e1, e2 = E[:, mods.index(m)], E[:, mods.index(b)]
            st, p = dm_test(e1, e2, h)
            block.append(dict(h=h, n_origins=len(E), nw_lags=h - 1, model=m, vs=b,
                              rel_RMSE=np.sqrt((e1 ** 2).mean() / (e2 ** 2).mean()),
                              DM_stat=st, p_two_sided=p))
        ph = holm([x["p_two_sided"] for x in block])
        for x, q in zip(block, ph):
            x["p_holm"] = q
        rows += block
    return pd.DataFrame(rows)


def _Q(cv, h, mods, keep=None):
    keep = np.ones(len(cv["labels"]), bool) if keep is None else keep
    J = [cv["names"].index(m) for m in mods]
    A = cv["act"][keep, h - 1]; Q = cv["qf"][keep, h - 1][:, :, J]
    ok = ~np.isnan(A) & ~np.isnan(Q).any((1, 2))
    return A[ok], Q[ok]


def prob_table(cv, mods, keep=None, hs=HORIZONS):
    rows = []
    for h in hs:
        A, Q = _Q(cv, h, mods, keep)
        for j, m in enumerate(mods):
            q = Q[:, :, j]
            rows.append(dict(h=h, n_origins=len(A), model=m, quantile_loss=pinball(A, q).mean(),
                             coverage_80=np.mean((A >= q[:, 2]) & (A <= q[:, 6])),
                             coverage_95=np.mean((A >= q[:, 0]) & (A <= q[:, 8])),
                             width_95=np.mean(q[:, 8] - q[:, 0])))
    return pd.DataFrame(rows)


def dm_q_table(cv, mods, ref="VECM"):
    rows = []
    for h in HORIZONS:
        A, Q = _Q(cv, h, mods)
        L = np.column_stack([pinball(A, Q[:, :, j]) for j in range(len(mods))])
        block = []
        for b in mods:
            if b == ref:
                continue
            st, p = dm_loss(L[:, mods.index(ref)] - L[:, mods.index(b)], h)
            block.append(dict(h=h, n_origins=len(A), model=ref, vs=b,
                              rel_QL=L[:, mods.index(ref)].mean() / L[:, mods.index(b)].mean(),
                              DM_stat=st, p_two_sided=p))
        ph = holm([x["p_two_sided"] for x in block])
        for x, q in zip(block, ph):
            x["p_holm"] = q
        rows += block
    return pd.DataFrame(rows)


def coverage_test(cv, mods):
    rows = []
    A, Q = _Q(cv, 1, mods)
    for j, m in enumerate(mods):
        q = Q[:, :, j]
        in80 = (A >= q[:, 2]) & (A <= q[:, 6]); in95 = (A >= q[:, 0]) & (A <= q[:, 8])
        rows.append(dict(model=m, n=len(A), coverage_80=in80.mean(), p_kupiec_80=kupiec(~in80, 0.20),
                         coverage_95=in95.mean(), p_kupiec_95=kupiec(~in95, 0.05)))
    return pd.DataFrame(rows)


def main_table(acc, prob, mods):
    """One table: RMSE, MASE and pinball loss for every model and horizon, best marked *."""
    out = pd.DataFrame({"model": mods})
    for name, tab, col in (("RMSE", acc, "RMSE"), ("MASE", acc, "MASE"), ("QL", prob, "quantile_loss")):
        for h in HORIZONS:
            v = tab[tab.h == h].set_index("model").loc[mods, col].to_numpy()
            txt = [f"{x:.2f}" for x in v]
            k = int(np.nanargmin(v)); txt[k] += "*"
            out[f"{name}_h{h}"] = txt
    return out
