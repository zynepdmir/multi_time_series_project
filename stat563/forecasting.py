"""Forecasters for the rolling-origin comparison (Part 9 of the analysis).

Each forecaster takes a training window of LOG LEVELS (DataFrame with columns lKFE,
RATE, lSALES, lCOST) and returns a dict with
  point: forecast of log KFE for h = 1..H
  q:     H x 9 quantile forecasts of log KFE (levels QUANTS)
The evaluation turns both into the common target, the h-month log change
100 * (forecast - lKFE_T). Nothing after the end of the window is used."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter

from .config import (QUANTS, N_BOOT_FC, P_MAX_FC, FC_IC, KMAX_FC, SEED, CHRONOS_MODEL,
                     CHRONOS_REVISION)
from .data import make_i1_block, make_var_infl, make_dZ, Z2X
from .var import VAR, var_select, serial_lm, season_dummies
from .johansen import Johansen

QZ = stats.norm.ppf(QUANTS)
RNG = np.random.default_rng(SEED)        # one stream for all bootstrap draws (reset per run)
YW_LOG = []                              # windows where the Yule-Walker fallback was used


def reset_rng(seed=SEED):
    global RNG
    RNG = np.random.default_rng(seed)


def q_gauss(point, sd):
    return point[:, None] + np.outer(sd, QZ)


def level_weights(psi, H, cum):
    """Weights of the future shocks u_1..u_H in the forecast error of the log level, for a
    series whose error is sum_j psi_{h-j} u_j: cum = 1 for monthly inflation, cum = 2 for
    the change in inflation."""
    E = np.zeros((H, H))
    for j in range(H):
        E[j:, j] = psi[:H - j]
    for _ in range(cum):
        E = np.cumsum(E, axis=0)
    return E


def boot_q(point, Ph, U, target, cum, k=0, nsim=N_BOOT_FC):
    """Quantiles from a residual bootstrap of the MA representation. Ph: (H+1, K, K).
    Residuals rescaled by sqrt(n / (n - k)), k = parameters per equation."""
    H = len(point); U = np.asarray(U, float)
    U = (U - U.mean(0)) * np.sqrt(len(U) / max(len(U) - k, 1))
    idx = RNG.integers(0, len(U), size=(nsim, H))
    err = np.zeros((nsim, H))
    for kk in range(U.shape[1]):
        W = level_weights(Ph[:H, target, kk], H, cum)
        err += U[idx, kk] @ W.T
    return point[:, None] + np.quantile(err, QUANTS, axis=0).T


def _last(LV_tr):
    return float(LV_tr["lKFE"].iloc[-1])


# --- simple benchmarks ------------------------------------------------------
def fc_rw(LV_tr, H):
    """Random walk with drift in log KFE."""
    d = np.diff(LV_tr["lKFE"].to_numpy())
    pt = _last(LV_tr) + d.mean() * np.arange(1, H + 1)
    return dict(point=pt, q=q_gauss(pt, d.std(ddof=1) * np.sqrt(np.arange(1, H + 1))))


def fc_direct(LV_tr, H, kind="naive"):
    """Naive: next h-month change = last h-month change. MA3: inflation stays at its last
    3-month average. Quantiles from their own in-sample errors at horizon h."""
    y = LV_tr["lKFE"].to_numpy(); n = len(y)

    def f_at(t, h):          # t is a 0-based index
        return y[t] + (y[t] - y[t - h]) if kind == "naive" else y[t] + h * (y[t] - y[t - 3]) / 3

    pt = np.array([f_at(n - 1, h) for h in range(1, H + 1)])
    q = np.zeros((H, len(QUANTS)))
    for h in range(1, H + 1):
        tt = np.arange(max(h, 3), n - h)
        e = y[tt + h] - np.array([f_at(t, h) for t in tt])
        q[h - 1] = pt[h - 1] + np.quantile(e, QUANTS)
    return dict(point=pt, q=q)


def fc_arima(LV_tr, H):
    """auto-ARIMA (Hyndman-Khandakar, seasonal, exact likelihood) on log KFE."""
    from statsforecast.models import AutoARIMA
    m = AutoARIMA(season_length=12, approximation=False)
    m.fit(LV_tr["lKFE"].to_numpy())
    f = m.predict(h=H, level=[95])
    pt = np.asarray(f["mean"])
    return dict(point=pt, q=q_gauss(pt, (np.asarray(f["hi-95"]) - pt) / stats.norm.ppf(0.975)))


# --- AR on house-price inflation ---------------------------------------------
def _mdum(m):
    z = np.zeros(11)
    if m > 1:
        z[m - 2] = 1
    return z


def fc_ar(LV_tr, H, p=None, force_yw=False, pmax=P_MAX_FC):
    """AR(p) on monthly house-price inflation with a constant and seasonal dummies (OLS),
    p by AIC and reduced until stable. Explosive fit (or force_yw): Yule-Walker on the
    seasonally demeaned series, which is stable."""
    x = np.diff(LV_tr["lKFE"].to_numpy()); n = len(x)
    mon = np.asarray(LV_tr.index.month)[1:]
    Md = np.array([_mdum(m) for m in mon])

    def fit(p, first):
        idx = np.arange(first, n)
        Xm = np.column_stack([np.ones(len(idx))] + [x[idx - j] for j in range(1, p + 1)] + [Md[idx]])
        cf = np.linalg.lstsq(Xm, x[idx], rcond=None)[0]
        res = x[idx] - Xm @ cf; nn, k = len(idx), Xm.shape[1]
        return cf, nn * np.log(res @ res / nn) + 2 * k, np.sqrt(res @ res / (nn - k))

    stable = lambda phi: np.all(np.abs(np.roots(np.r_[1, -phi][::-1])) > 1) if len(phi) else True
    if p is None:
        p = 1 + int(np.argmin([fit(pp, pmax)[1] for pp in range(1, pmax + 1)]))
        while p > 1 and not stable(fit(p, p)[0][1:p + 1]):
            p -= 1
    cf, _, sig = fit(p, p)
    phi = cf[1:p + 1]
    out = np.zeros(H)
    if not force_yw and stable(phi):
        hist = list(x)
        for h in range(H):
            m = (mon[-1] + h) % 12 + 1
            out[h] = cf[0] + phi @ np.array(hist[::-1][:p]) + cf[p + 1:] @ _mdum(m)
            hist.append(out[h])
    else:
        YW_LOG.append(("AR_nest" if force_yw else "AR", str(LV_tr.index[-1])))
        mm = pd.Series(x).groupby(mon).mean()
        z = x - mm.loc[mon].to_numpy()
        from statsmodels.regression.linear_model import yule_walker
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            phi, sig = yule_walker(z, order=p, method="mle", demean=False)
        hist = list(z)
        for h in range(H):
            v = phi @ np.array(hist[::-1][:p]); hist.append(v)
            out[h] = v + mm.loc[(mon[-1] + h) % 12 + 1]
    pt = _last(LV_tr) + np.cumsum(out)
    psi = lfilter([1.0], np.r_[1.0, -np.asarray(phi)], np.r_[1.0, np.zeros(H - 1)])
    W = level_weights(psi, H, 1)
    return dict(point=pt, q=q_gauss(pt, sig * np.sqrt((W ** 2).sum(1))))


# --- VAR_infl (Plan B) and VAR_dinfl ------------------------------------------------
def var_order(LV_tr, pmax=P_MAX_FC, sales_levels=False):
    Xtr = make_var_infl(LV_tr, sales_levels)
    det = "both" if sales_levels else "const"
    _, ch = var_select(Xtr, pmax, det)
    p = ch[FC_IC.upper()]
    while p > 1 and VAR(Xtr, p, det).max_root() >= 1:
        p -= 1
    return p


def var1_yw(Xtr, H):
    """Yule-Walker VAR(1) with seasonal means (stable by construction)."""
    Xm = np.asarray(Xtr, float); mon = np.asarray(Xtr.index.month); Tn, k = Xm.shape
    mm = pd.DataFrame(Xm).groupby(mon).mean().reindex(range(1, 13)).to_numpy()
    Zc = Xm - mm[mon - 1]
    G0 = Zc.T @ Zc / Tn; G1 = Zc[1:].T @ Zc[:-1] / Tn
    A = G1 @ np.linalg.inv(G0)
    U = Zc[1:] - Zc[:-1] @ A.T
    z = Zc[-1]; fc = np.zeros((H, k)); Ph = np.zeros((H + 1, k, k)); Ph[0] = np.eye(k)
    for h in range(H):
        z = A @ z; fc[h] = z + mm[(mon[-1] + h) % 12]
        Ph[h + 1] = A @ Ph[h]
    return fc, Ph, U


def fc_var_infl(LV_tr, H, sales_levels=False):
    """VAR_infl: VAR in (d_lCOST, d_RATE, d_lSALES, d_lKFE), constant + seasonal dummies,
    p by AIC reduced until stable; if even p = 1 is explosive, Yule-Walker VAR(1)."""
    Xtr = make_var_infl(LV_tr, sales_levels)
    j = list(Xtr.columns).index("d_lKFE"); det = "both" if sales_levels else "const"
    f = VAR(Xtr, var_order(LV_tr, sales_levels=sales_levels), det)
    if f.max_root() < 1:
        d = f.predict(H)["d_lKFE"].to_numpy(); Ph = f.phi(H); U = f.U; k = f.m
    else:
        YW_LOG.append(("VAR_infl_S" if sales_levels else "VAR_infl", str(LV_tr.index[-1])))
        fc, Ph, U = var1_yw(Xtr, H); d = fc[:, j]; k = Xtr.shape[1] + 12
    pt = _last(LV_tr) + np.cumsum(d)
    return dict(point=pt, q=boot_q(pt, Ph, U, j, 1, k))


def fc_ar_nested(LV_tr, H):
    """AR with VAR_infl's lag order (nested in it); same estimator as VAR_infl."""
    p = var_order(LV_tr)
    explosive = VAR(make_var_infl(LV_tr), p).max_root() >= 1
    return fc_ar(LV_tr, H, p=p, force_yw=explosive)


def choose_K(Zm, Kmax, Kmin=2):
    """Smallest levels-VAR lag order K >= 2 whose residuals pass the Edgerton-Shukur test."""
    for K in range(Kmin, Kmax + 1):
        if serial_lm(VAR(Zm, K), 5)["ES_p"] > 0.05:
            return K
    return Kmax


def fc_var_dinfl(LV_tr, H, K=None, Kmax=KMAX_FC):
    """VAR_dinfl: the VECM with alpha = 0, a VAR(K-1) in the first differences of Z with
    seasonal dummies and no constant (case 2 has no drift)."""
    if K is None:
        K = choose_K(make_i1_block(LV_tr), Kmax)
    Xtr = make_dZ(LV_tr)
    f = VAR(Xtr, K - 1, det="none")
    dd = f.predict(H)["dd_lKFE"].to_numpy()
    y = LV_tr["lKFE"].to_numpy()
    g = (y[-1] - y[-2]) + np.cumsum(dd)                          # forecast monthly inflation
    pt = y[-1] + np.cumsum(g)
    return dict(point=pt, q=boot_q(pt, f.phi(H), f.U, 0, 2, f.m))


def fc_vecm(LV_tr, H, Kmax=KMAX_FC, r_fix=None, K_fix=None):
    """VECM (case 2, seasonal dummies): K by the residual check, r by the Reinsel-Ahn
    corrected trace test, both inside the window; r = 0 -> VAR_dinfl."""
    Ztr = make_i1_block(LV_tr)
    K = choose_K(Ztr, Kmax) if K_fix is None else K_fix
    jo = Johansen(Ztr, K)
    r = jo.rank() if r_fix is None else r_fix
    if r == 0:
        out = fc_var_dinfl(LV_tr, H, K); out.update(K=K, r=0); return out
    v = jo.vecm(r)
    d = v.predict(H)["d_lKFE"].to_numpy()
    pt = _last(LV_tr) + np.cumsum(d)
    q = boot_q(pt, v.phi(H), v.U, 0, 1, Ztr.shape[1] * (K - 1) + r + 11)
    return dict(point=pt, q=q, K=K, r=r)


# --- LightGBM (trained by us) ---------------------------------------------------------
def ml_features(LV):
    """Features at origin t: current and recent inflation, rate, sales and their changes,
    3-month averages, calendar month. Only data up to t."""
    Zf = make_i1_block(LV)
    k = 100 * Zf["d_lKFE"]; c = 100 * Zf["d_lCOST"]
    F = pd.DataFrame({"infl_kfe": k, "infl_cost": c, "rate": Zf["RATE"], "lsales": Zf["lSALES"],
                      "d_infl_kfe": k.diff(), "d_infl_kfe_l1": k.diff().shift(1),
                      "d_infl_kfe_l2": k.diff().shift(2),
                      "d_infl_cost": c.diff(), "d_infl_cost_l1": c.diff().shift(1),
                      "d_rate": Zf["RATE"].diff(), "d_lsales": 100 * Zf["lSALES"].diff(),
                      "infl_kfe_ma3": k.rolling(3).mean(), "infl_cost_ma3": c.rolling(3).mean()})
    F = F.iloc[3:]
    F["month"] = F.index.month
    return F


def ml_target(LV, h):
    """Common target: cumulative h-month log change x100 (uses lKFE_{t+h}: target only)."""
    l = LV["lKFE"]
    return 100 * (l.shift(-h) - l)


def lgb_fit_predict(Ftr, ytr, Fnew, cfg, h, alpha=None):
    """Boosting starts from the baseline h x (3-month average inflation) (init_score);
    a quantile model starts from the baseline + the empirical alpha-quantile of (y - base)."""
    import lightgbm as lgb
    base_tr = h * Ftr["infl_kfe_ma3"].to_numpy(); base_new = h * Fnew["infl_kfe_ma3"].to_numpy()
    off = 0.0 if alpha is None else float(np.quantile(ytr - base_tr, alpha))
    ds = lgb.Dataset(Ftr, label=ytr, init_score=base_tr + off, categorical_feature=["month"],
                     params=dict(min_data_in_bin=2, verbose=-1), free_raw_data=False)
    par = dict(objective="regression" if alpha is None else "quantile",
               alpha=0.9 if alpha is None else alpha, learning_rate=0.03,
               num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data_in_leaf"],
               feature_fraction=0.8, lambda_l2=1.0, num_threads=1, deterministic=True,
               seed=SEED, verbose=-1)
    b = lgb.train(par, ds, num_boost_round=cfg["nrounds"])
    return base_new + off + b.predict(Fnew)                      # predict() leaves out init_score


def _train_rows(LV_tr, h):
    F = ml_features(LV_tr)
    y = ml_target(LV_tr, h).reindex(F.index)
    ok = y.notna() & F.notna().all(1)
    return F[ok], y[ok].to_numpy(), F.iloc[[-1]]


def fc_lgb(LV_tr, H, cfg, q_horizons=(1, 3, 6, 12)):
    last = _last(LV_tr)
    pt = np.zeros(H); q = np.full((H, len(QUANTS)), np.nan)
    for h in range(1, H + 1):
        Ftr, ytr, Fnow = _train_rows(LV_tr, h)
        if h in q_horizons:
            qy = np.sort([lgb_fit_predict(Ftr, ytr, Fnow, cfg, h, a)[0] for a in QUANTS])
            q[h - 1] = last + qy / 100
        pt[h - 1] = last + lgb_fit_predict(Ftr, ytr, Fnow, cfg, h)[0] / 100
    return dict(point=pt, q=q)


def fc_lgb_h(LV_tr, h, cfg):
    Ftr, ytr, Fnow = _train_rows(LV_tr, h)
    return _last(LV_tr) + lgb_fit_predict(Ftr, ytr, Fnow, cfg, h)[0] / 100


def tune_lgb(LV_init, grid, horizons=(1, 3, 6, 12), n_inner=24):
    """Inner rolling validation on the pre-evaluation data only: mean over horizons of
    RMSE(LightGBM) / RMSE(3-month-average baseline)."""
    n0 = len(LV_init); inner = range(n0 - n_inner - 1, n0 - 1)
    lk = LV_init["lKFE"].to_numpy()
    rows = []
    for cfg in grid:
        rel = []
        for h in horizons:
            e, e0 = [], []
            for o in inner:
                if o + h > n0 - 1:
                    continue
                tr = LV_init.iloc[:o + 1]
                a = lk[o + h]
                e.append(a - fc_lgb_h(tr, h, cfg))
                e0.append(a - (lk[o] + h * (lk[o] - lk[o - 3]) / 3))
            rel.append(np.sqrt(np.mean(np.square(e))) / np.sqrt(np.mean(np.square(e0))))
        rows.append({**cfg, "rel_RMSE": float(np.mean(rel))})
    return pd.DataFrame(rows)


# --- Chronos-2 (pretrained, zero-shot) ------------------------------------------------
CHRONOS = None


def chronos_setup(model=CHRONOS_MODEL, revision=CHRONOS_REVISION):
    global CHRONOS
    from chronos import Chronos2Pipeline
    CHRONOS = Chronos2Pipeline.from_pretrained(model, device_map="cpu", revision=revision)
    return CHRONOS


def fc_chronos(LV_tr, H, covariates=False):
    """Chronos-2 forecasts monthly house-price inflation (%); with covariates it also sees
    the loan rate, log sales and cost inflation (past values only). The h-month quantiles
    are sums of the monthly quantiles (errors assumed to move together); the point
    forecast is the sum of the medians."""
    Ztr = make_i1_block(LV_tr)
    df = pd.DataFrame({"id": "kfe", "timestamp": Ztr.index.to_timestamp(),
                       "target": 100 * Ztr["d_lKFE"].to_numpy()})
    if covariates:
        df["rate"] = Ztr["RATE"].to_numpy(); df["lsales"] = Ztr["lSALES"].to_numpy()
        df["cost_infl"] = 100 * Ztr["d_lCOST"].to_numpy()
    out = CHRONOS.predict_df(df, prediction_length=H, quantile_levels=list(QUANTS),
                             id_column="id", timestamp_column="timestamp", target="target")
    qi = np.column_stack([out[str(qq)].to_numpy() for qq in QUANTS])     # H x 9, % per month
    last = _last(LV_tr)
    return dict(point=last + np.cumsum(qi[:, QUANTS.index(0.5)]) / 100,
                q=last + np.cumsum(qi, axis=0) / 100)
