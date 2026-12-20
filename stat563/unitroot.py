"""Unit-root tests (Lecture 1): ADF / Phillips-Perron / KPSS with a joint decision rule,
seasonal unit-root tests, and break-robust unit-root tests."""
import warnings

import numpy as np
import pandas as pd
from arch.unitroot import PhillipsPerron
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews

from .config import BREAK_TRIM, N_SIM_BREAK, SEED

warnings.filterwarnings("ignore", category=FutureWarning)


def schwert_pmax(n):
    return int(np.floor(12 * (n / 100) ** 0.25))


def ur_row(x, name, det="trend"):
    """ADF (lags by AIC up to Schwert's maximum), PP and KPSS (short bandwidth).
    'stationary' if KPSS does not reject and ADF or PP rejects; 'unit root' if KPSS
    rejects and neither ADF nor PP does; otherwise 'mixed'."""
    x = np.asarray(x, float); n = len(x)
    reg = "ct" if det == "trend" else "c"
    adf = adfuller(x, maxlag=schwert_pmax(n), regression=reg, autolag="AIC")
    short = int(np.floor(4 * (n / 100) ** 0.25))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp = kpss(x, regression=reg, nlags=short)
    pp = PhillipsPerron(x, lags=short, trend=reg, test_type="tau")
    adf_rej = adf[0] < adf[4]["5%"]; pp_rej = pp.stat < pp.critical_values["5%"]
    kpss_rej = kp[0] > kp[3]["5%"]
    dec = ("stationary" if (not kpss_rej and (adf_rej or pp_rej))
           else "unit root" if (kpss_rej and not adf_rej and not pp_rej) else "mixed")
    return dict(series=name, deterministic=det, ADF=adf[0], ADF_cv5=adf[4]["5%"], ADF_lags=adf[2],
                PP=pp.stat, PP_cv5=pp.critical_values["5%"], KPSS=kp[0], KPSS_cv5=kp[3]["5%"],
                decision=dec)


def seasonal_tests(x, name):
    """Number of seasonal differences suggested by the OCSB and Canova-Hansen tests."""
    from pmdarima.arima import nsdiffs
    out = dict(series=name)
    for t in ("ocsb", "ch"):
        try:
            out[f"D_{t}"] = nsdiffs(np.asarray(x, float), m=12, test=t)
        except Exception:                                    # noqa: BLE001
            out[f"D_{t}"] = np.nan
    return out


# ---------------------------------------------------------------------------
# Break-robust unit-root tests
# For an inflation rate the relevant alternative is "I(0) around a mean that shifts".
# Mean-break tests (one or two breaks): break dates minimise the SSR of a regime-mean
# model (as in Bai & Perron 2003); then an ADF regression on the deviations from the
# regime means (seasonal dummies in the first step, impulse dummies at the breaks,
# lags by AIC on a common sample). The 5% critical value is simulated by repeating the
# WHOLE procedure, break search included, on Gaussian random walks (H0: unit root).
def _ssr_matrix(x):
    n = len(x)
    cs = np.concatenate([[0], np.cumsum(x)]); cs2 = np.concatenate([[0], np.cumsum(x ** 2)])
    i = np.arange(n)[:, None]; j = np.arange(n)[None, :]              # segment x[i..j]
    with np.errstate(invalid="ignore", divide="ignore"):
        s1 = cs[j + 1] - cs[i]
        S = (cs2[j + 1] - cs2[i]) - s1 ** 2 / (j - i + 1)
    S[j < i] = np.inf
    return S


def mean_breaks(x, m=2, trim=BREAK_TRIM):
    """Break dates (number of observations in the first regime(s))."""
    x = np.asarray(x, float); n = len(x); h = max(3, int(np.floor(trim * n)))
    S = _ssr_matrix(x)
    if m == 1:
        b = np.arange(h, n - h + 1)
        v = S[0, b - 1] + S[b, n - 1]
        return [int(b[np.argmin(v)])]
    best, bb = np.inf, None
    for b1 in range(h, n - 2 * h + 1):
        b2 = np.arange(b1 + h, n - h + 1)
        v = S[0, b1 - 1] + S[b1, b2 - 1] + S[b2, n - 1]
        k = int(np.argmin(v))
        if v[k] < best:
            best, bb = v[k], [b1, int(b2[k])]
    return bb


def _month_dummies(mon):
    mon = np.asarray(mon)
    return np.column_stack([(mon == j).astype(float) for j in range(2, 13)])


def adf_break_stat(x, b, mon, pmax=8):
    x = np.asarray(x, float); n = len(x)
    DU = np.column_stack([(np.arange(1, n + 1) > bi).astype(float) for bi in b])
    W = np.column_stack([np.ones(n), DU, _month_dummies(mon)])
    e = x - W @ np.linalg.lstsq(W, x, rcond=None)[0]
    de = np.diff(e); n1 = len(de)
    D = np.column_stack([(np.arange(2, n + 1) == bi + 1).astype(float) for bi in b])
    idx = np.arange(pmax, n1)
    best = None
    for p in range(pmax + 1):
        cols = [e[idx], D[idx]]
        if p > 0:
            cols.append(np.column_stack([de[idx - i] for i in range(1, p + 1)]))
        Xm = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(Xm, de[idx], rcond=None)
        res = de[idx] - Xm @ coef
        aic = len(idx) * np.log(np.mean(res ** 2)) + 2 * Xm.shape[1]
        if best is None or aic < best[0]:
            best = (aic, Xm, coef, res, p)
    _, Xm, coef, res, p = best
    s2 = res @ res / (len(idx) - Xm.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(Xm.T @ Xm)[0, 0])
    return coef[0] / se, p


def break_stat(x, mon, m):
    b = mean_breaks(x, m)
    st, p = adf_break_stat(x, b, mon)
    return st, p, b


def break_null(n, mon, m, nsim=N_SIM_BREAK, seed=SEED):
    """Null distribution (Gaussian random walks, same length and calendar)."""
    rng = np.random.default_rng(seed + m)
    return np.array([break_stat(np.cumsum(rng.standard_normal(n)), mon, m)[0] for _ in range(nsim)])


def break_power(x, mon, m, b, cv, nsim=N_SIM_BREAK, seed=SEED):
    """Power against the fitted alternative: regime means + seasonal means + a stationary
    AR error (Yule-Walker, AIC) estimated on this series."""
    from statsmodels.regression.linear_model import yule_walker
    x = np.asarray(x, float); n = len(x)
    DU = np.column_stack([(np.arange(1, n + 1) > bi).astype(float) for bi in b])
    W = np.column_stack([np.ones(n), DU, _month_dummies(mon)])
    fitted = W @ np.linalg.lstsq(W, x, rcond=None)[0]
    e = x - fitted
    best = None
    for p in range(0, 9):                                     # AR order by AIC (Yule-Walker)
        if p == 0:
            rho, sig = np.array([]), np.std(e)
        else:
            rho, sig = yule_walker(e, order=p, method="mle")
        aic = n * np.log(sig ** 2) + 2 * p
        if best is None or aic < best[0]:
            best = (aic, rho, sig)
    _, rho, sig = best
    rng = np.random.default_rng(seed + 10 * m)
    from scipy.signal import lfilter
    rej = 0
    for _ in range(nsim):
        u = lfilter([1.0], np.r_[1.0, -np.asarray(rho)], rng.standard_normal(n + 100) * sig)
        rej += break_stat(fitted + u[100:], mon, m)[0] < cv
    return rej / nsim


def mean_break_row(x, name, m, null_sim, labels, power=False):
    mon = np.asarray(x.index.month); xx = np.asarray(x, float)
    st, p, b = break_stat(xx, mon, m)
    cv = float(np.quantile(null_sim, 0.05))
    return dict(series=name,
                test="one mean break (simulated c.v.)" if m == 1 else "two mean breaks (simulated c.v.)",
                statistic=st, cv5=cv, lag=p, breaks=", ".join(labels[bi - 1] for bi in b),
                reject_unit_root_5pct=bool(st < cv),
                power_vs_fitted_breaks=break_power(xx, mon, m, b, cv) if power else np.nan)


def za_rows(x, name, labels, pmax=8):
    """Zivot-Andrews (1992), sensitivity check only: both models contain a linear trend
    ('c' = break in the intercept, 'ct' = break in intercept and trend), not a plausible
    long-run model for an inflation rate. Seasonal means removed first."""
    xx = np.asarray(x, float); mon = np.asarray(x.index.month)
    sm = pd.Series(xx).groupby(mon).transform("mean").to_numpy()
    xs = xx - sm + xx.mean()
    out = []
    for reg, lab in (("c", "Zivot-Andrews: intercept break (with trend)"),
                     ("ct", "Zivot-Andrews: intercept and trend break")):
        z = zivot_andrews(xs, trim=BREAK_TRIM, maxlag=pmax, regression=reg, autolag="AIC")
        stat, pval, cvs, lag, bp = z
        out.append(dict(series=name, test=lab, statistic=stat, cv5=cvs["5%"], lag=lag,
                        breaks=labels[int(bp)], reject_unit_root_5pct=bool(stat < cvs["5%"]),
                        power_vs_fitted_breaks=np.nan))
    return out
