"""Step 1 - Data description and exploratory plots (report Sections II-III).

Outputs
  tables: t01_variables, t01_descriptive, t01_yearly, t01_tiao_box
  figures: fig01_levels, fig02_inflation, fig03_sales_seasonality, fig04_acf_levels,
           fig05_acf_transformed, fig06_var_infl_series, fig07_cross_correlations
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf

from stat563.data import load_all, VAR_INFO, LABELS, ym
from stat563.var import tiao_box
from stat563.output import show_table, save_fig

Y, LV, Z, X = load_all()
print(f"Data: {len(Y)} monthly observations, {Y.index[0]} to {Y.index[-1]}; no missing values.")
t = lambda idx: idx.to_timestamp()

# --- 1.1 Variables and descriptive statistics --------------------------------
show_table(VAR_INFO, "t01_variables", "Variable definitions")
desc = pd.DataFrame({"variable": Y.columns, "first": Y.iloc[0].values, "last": Y.iloc[-1].values,
                     "mean": Y.mean().values, "sd": Y.std().values, "min": Y.min().values,
                     "max": Y.max().values,
                     "growth_first_to_last": (Y.iloc[-1] / Y.iloc[0]).values})
show_table(desc, "t01_descriptive", "Descriptive statistics (levels)", 3)
infl = 100 * LV[["lKFE", "lCOST"]].diff()
by_year = pd.DataFrame({
    "house_price_inflation_pct_month": infl["lKFE"].groupby(LV.index.year).mean(),
    "cost_inflation_pct_month": infl["lCOST"].groupby(LV.index.year).mean(),
    "loan_rate_pct": Y["RATE"].groupby(Y.index.year).mean(),
    "mortgaged_sales_per_month": Y["SALES"].groupby(Y.index.year).mean()}).reset_index(names="year")
show_table(by_year, "t01_yearly", "Yearly summary (averages)", 2)

# --- 1.2 Time plots --------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6))
for a, v in zip(ax.ravel(), ["KFE", "RATE", "SALES", "COST"]):
    a.plot(t(Y.index), Y[v], color="navy", lw=1); a.set_title(LABELS[v]); a.grid(alpha=.3)
fig.tight_layout(); save_fig(fig, "fig01_levels")

fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6))
series = [(100 * LV["lKFE"].diff(), "House-price inflation (% per month)"),
          (100 * LV["lCOST"].diff(), "Construction-cost inflation (% per month)"),
          (LV["RATE"].diff(), "Change in the loan rate (pp)"),
          (100 * LV["lSALES"].diff(), "Monthly change in log sales (x100)")]
for a, (s, lab) in zip(ax.ravel(), series):
    a.plot(t(s.index), s, color="darkred", lw=.9); a.axhline(0, color="grey", lw=.6)
    a.set_title(lab); a.grid(alpha=.3)
fig.tight_layout(); save_fig(fig, "fig02_inflation")

fig, a = plt.subplots(figsize=(5.5, 3.2))
ls = LV["lSALES"]
for m in range(1, 13):
    v = ls[ls.index.month == m]
    a.scatter(np.full(len(v), m), v, s=6, color="grey")
    a.plot([m - .3, m + .3], [v.mean()] * 2, color="red", lw=2)
a.set_xticks(range(1, 13)); a.set_xticklabels(list("JFMAMJJASOND"))
a.set_ylabel("log sales"); a.set_title("Seasonal pattern of log mortgaged sales (red: monthly mean)")
save_fig(fig, "fig03_sales_seasonality")

# --- 1.3 Correlograms --------------------------------------------------------------
def acf_grid(df, name, title):
    k = df.shape[1]
    fig, ax = plt.subplots(k, 2, figsize=(7.2, 1.5 * k), sharex=True)
    n = len(df); b = 1.96 / np.sqrt(n)
    for i, c in enumerate(df.columns):
        x = df[c].to_numpy()
        for j, (f, lab) in enumerate(((acf, "ACF"), (pacf, "PACF"))):
            v = f(x, nlags=36)[1:]
            ax[i, j].bar(range(1, 37), v, width=.5, color="navy")
            ax[i, j].axhline(b, ls="--", color="grey", lw=.7); ax[i, j].axhline(-b, ls="--", color="grey", lw=.7)
            ax[i, j].set_title(f"{lab} - {c}", fontsize=7)
    ax[-1, 0].set_xlabel("lag (months)"); ax[-1, 1].set_xlabel("lag (months)")
    fig.suptitle(title, fontsize=9); fig.tight_layout(); save_fig(fig, name)


acf_grid(LV, "fig04_acf_levels", "Correlograms of the log levels")
acf_grid(pd.concat([Z[["d_lKFE", "d_lCOST"]], X[["d_RATE", "d_lSALES"]]], axis=1).dropna(),
         "fig05_acf_transformed", "Correlograms of the transformed series")

fig, ax = plt.subplots(4, 1, figsize=(7.2, 5.5), sharex=True)
for a, c in zip(ax, X.columns):
    a.plot(t(X.index), X[c], lw=.9, color="navy"); a.set_ylabel(c, fontsize=7); a.grid(alpha=.3)
fig.suptitle("Series entering VAR_infl (Plan B)", fontsize=9); fig.tight_layout()
save_fig(fig, "fig06_var_infl_series")

# --- Cross-correlations (Lecture 2: sample cross-correlation matrices) ------------------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
b = 2 / np.sqrt(len(X))
for a, c in zip(ax, ["d_lCOST", "d_RATE", "d_lSALES"]):
    lags = np.arange(-12, 13)
    # corr(house-price inflation_t, c_{t-k}) for k = lags
    v = [np.corrcoef(X["d_lKFE"].to_numpy()[max(k, 0):len(X) + min(k, 0)],
                     X[c].to_numpy()[max(-k, 0):len(X) - max(k, 0)])[0, 1] for k in lags]
    a.bar(lags, v, width=.5, color="navy"); a.axhline(b, ls="--", color="grey"); a.axhline(-b, ls="--", color="grey")
    a.set_title(f"corr(d_lKFE_t, {c}_t-k)", fontsize=7); a.set_xlabel("k (months)")
fig.tight_layout(); save_fig(fig, "fig07_cross_correlations")

tb = tiao_box(X, 12)
rows = []
for l, M in tb.items():
    for i, ri in enumerate(X.columns):
        rows.append(dict(lag=l, variable=ri, **{c: M[i, j] for j, c in enumerate(X.columns)}))
show_table(pd.DataFrame(rows), "t01_tiao_box",
           "Tiao-Box symbols of the VAR_infl series: row x_t vs column x_t-lag (+/-: |corr| > 2/sqrt(T))")
