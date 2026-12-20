"""Step 2 - Unit-root tests, seasonal unit roots and break-robust unit-root tests
(report Section III). Decides whether the inflation rates are treated as I(1).

Outputs
  tables: t02_unit_roots, t02_kpss_levels, t02_integration_orders, t02_seasonal,
          t02_unit_roots_var_infl, t02_break_tests
  figures: fig08_inflation_regimes
  state:  INFL_I1, INFL_BREAKS
Runtime: a few seconds (Monte Carlo critical values and power, 500 draws each).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stat563.data import load_all, ym
from stat563.unitroot import ur_row, seasonal_tests, break_null, mean_break_row, za_rows
from stat563.output import show_table, save_fig, save_state

Y, LV, Z, X = load_all()

# --- ADF / PP / KPSS ---------------------------------------------------------------
rows = []
for v in LV.columns:
    rows.append(ur_row(LV[v], f"{v} (level)", "trend"))
    rows.append(ur_row(LV[v].diff().dropna(), f"{v} (1st diff)", "drift"))
for v in ["lKFE", "lCOST"]:
    rows.append(ur_row(LV[v].diff().diff().dropna(), f"{v} (2nd diff)", "drift"))
show_table(pd.DataFrame(rows), "t02_unit_roots", "ADF / PP / KPSS unit-root tests (5% critical values)", 3)

from statsmodels.tsa.stattools import kpss
import warnings
warnings.simplefilter("ignore")
kl = []
for v in LV.columns:
    n = len(LV); s = int(np.floor(4 * (n / 100) ** 0.25))
    a = kpss(LV[v], "c", nlags=s); b = kpss(LV[v], "ct", nlags=s)
    kl.append(dict(series=v, KPSS_level=a[0], cv5_level=a[3]["5%"], KPSS_trend=b[0], cv5_trend=b[3]["5%"]))
show_table(pd.DataFrame(kl), "t02_kpss_levels", "KPSS on levels: level- and trend-stationarity", 3)

orders = pd.DataFrame({
    "series": ["log KFE", "RATE", "log SALES", "log COST"],
    "in_VECM": ["d_lKFE (inflation)", "RATE (level)", "lSALES (log level)", "d_lCOST (inflation)"],
    "in_VAR_infl": ["d_lKFE (inflation)", "d_RATE", "d_lSALES", "d_lCOST (inflation)"],
    "reason": ["unit root in levels; inflation mixed (ADF does not reject, KPSS rejects stationarity, "
               "PP rejects a unit root) -> provisionally I(2)",
               "unit root in levels; 1st difference stationary -> I(1)",
               "borderline: ADF does not reject; PP and KPSS point to trend-stationarity",
               "as log KFE -> provisionally I(2)"]})
show_table(orders, "t02_integration_orders", "Integration orders and the series used")

# --- Seasonal unit roots ---------------------------------------------------------------
seas = [seasonal_tests(LV[v], v) for v in LV.columns] + [seasonal_tests(X[v], v) for v in X.columns]
show_table(pd.DataFrame(seas), "t02_seasonal",
           "Seasonal unit-root tests: number of seasonal differences suggested (0 = deterministic seasonality)")

show_table(pd.DataFrame([ur_row(X[v], v, "drift") for v in X.columns]), "t02_unit_roots_var_infl",
           "Unit-root tests on the VAR_infl series", 3)

# --- Break-robust unit-root tests ------------------------------------------------------------
print("\nBreak-robust unit-root tests: simulating critical values and power ...")
labels = ym(Z); mon = np.asarray(Z.index.month)
NULL1, NULL2 = break_null(len(Z), mon, 1), break_null(len(Z), mon, 2)
brk = []
for v in Z.columns:
    infl = v in ("d_lKFE", "d_lCOST")
    x = 100 * Z[v] if infl else Z[v]
    brk += [mean_break_row(x, v, 1, NULL1, labels, power=infl),
            mean_break_row(x, v, 2, NULL2, labels, power=infl)] + za_rows(x, v, labels)
brk = show_table(pd.DataFrame(brk), "t02_break_tests",
                 "Break-robust unit-root tests (H0: unit root; reject if statistic < cv5)", 3)

# Decision rule: inflation treated as I(0) around shifting means (-> Plan B, nothing to
# cointegrate) if a MEAN-break test rejects the unit root for either inflation rate.
ms = brk.test.str.contains("mean break")
infl_rej = brk[ms & brk.series.isin(["d_lKFE", "d_lCOST"])].groupby("series").reject_unit_root_5pct.any()
INFL_I1 = not bool(infl_rej.any())
trend_rej = brk[~ms & brk.series.isin(["d_lKFE", "d_lCOST"])].groupby("series").reject_unit_root_5pct.any()
pw = brk.loc[ms & brk.series.isin(["d_lKFE", "d_lCOST"]), "power_vs_fitted_breaks"]
print("\nUnit root rejected by a mean-break test:", dict(infl_rej))
print("=> inflation rates treated as", "I(1): cointegration analysis (Plan A) can proceed."
      if INFL_I1 else "I(0) around shifting means: nothing to cointegrate -> Plan B.")
print(f"Power of the mean-break tests against the fitted break model: {pw.min():.2f} to {pw.max():.2f}")
print("Zivot-Andrews (trend models) rejects for:", list(trend_rej[trend_rej].index))

breaks_kfe = brk.loc[(brk.series == "d_lKFE") & (brk.test.str.startswith("two")), "breaks"].iloc[0].split(", ")
save_state(INFL_I1=INFL_I1, INFL_BREAKS=breaks_kfe)

fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
for a, v, lab in zip(ax, ["d_lKFE", "d_lCOST"], ["House-price", "Construction-cost"]):
    x = 100 * Z[v]
    b = brk.loc[(brk.series == v) & (brk.test.str.startswith("two")), "breaks"].iloc[0].split(", ")
    k = [labels.index(bi) + 1 for bi in b]
    reg = np.searchsorted(k, np.arange(1, len(x) + 1), side="left")
    means = pd.Series(x.to_numpy()).groupby(reg).transform("mean")
    a.plot(x.index.to_timestamp(), x, color="grey", lw=.9)
    a.plot(x.index.to_timestamp(), means, color="red", lw=1.8)
    a.set_ylabel("% per month"); a.grid(alpha=.3)
    a.set_title(f"{lab} inflation and its two-break regime means (breaks after {b[0]} and {b[1]})")
fig.tight_layout(); save_fig(fig, "fig08_inflation_regimes")
