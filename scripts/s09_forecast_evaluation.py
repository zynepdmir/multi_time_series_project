"""Step 9 - Rolling-origin forecast comparison (report Sections V-VI).

Design (set in the proposal; revised after the instructor's feedback):
  - origins 2021-12 .. 2026-08, step one month; EXPANDING window (main) and SLIDING
    window of 84 months (check); every model re-estimated at every origin, with lag
    orders, the VECM's K and rank chosen inside each window;
  - ONE COMMON TARGET and IDENTICAL ORIGINS: every model is scored on the cumulative
    h-month log change of the KFE, 100 * (lKFE_{T+h} - lKFE_T), never on the index;
    origins per horizon: h = 1: 57, h = 3: 55, h = 6: 52, h = 12: 46;
  - point forecasts: RMSE, MAE, MASE; Clark-West (nested pairs) and Diebold-Mariano
    (HLN) tests with a Newey-West variance with h - 1 lags (h-step errors overlap);
    Holm adjustment within each horizon;
  - probabilistic forecasts: 9 quantiles; pinball loss, 80% / 95% coverage (Kupiec at
    h = 1), width, Diebold-Mariano on the pinball loss;
  - errors by sub-period of the forecast origin; computing time per model;
  - pseudo-out-of-sample: one data download (10 November 2026), so every origin uses
    the final revised data.
No leakage: every model, its lag order / rank / tuning and its intervals use only data
up to the origin. Exception we cannot control: Chronos-2's pretraining data may contain
our series before its release (October 2025); see t09_post_chronos.

Outputs: tables t09_*, figures fig18-fig24. Runtime: about 1-3 minutes on a 2-core CPU.
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stat563.config import (EVAL_START, HORIZONS, SUBPERIODS, USE_CHRONOS, QUANTS, TABLE_DIR)
from stat563.data import load_all
from stat563.unitroot import ur_row
from stat563 import forecasting as fc
from stat563 import evaluation as ev
from stat563.output import show_table, save_fig, load_state

Y, LV, Z, X = load_all()
state = load_state()
cfg = state.get("LGB_CFG", dict(num_leaves=3, min_data_in_leaf=5, nrounds=25))
H = max(HORIZONS)

models = {
    "RW": lambda tr: fc.fc_rw(tr, H),
    "Naive": lambda tr: fc.fc_direct(tr, H, "naive"),
    "MA3": lambda tr: fc.fc_direct(tr, H, "ma3"),
    "ARIMA": lambda tr: fc.fc_arima(tr, H),
    "AR": lambda tr: fc.fc_ar(tr, H),
    "AR_nest": lambda tr: fc.fc_ar_nested(tr, H),
    "VAR_infl": lambda tr: fc.fc_var_infl(tr, H),
    "VAR_dinfl": lambda tr: fc.fc_var_dinfl(tr, H),
    "VECM": lambda tr: fc.fc_vecm(tr, H),
    "VECM_r1K3": lambda tr: fc.fc_vecm(tr, H, r_fix=1, K_fix=3),
    "VAR_infl_S": lambda tr: fc.fc_var_infl(tr, H, sales_levels=True),
    "LightGBM": lambda tr: fc.fc_lgb(tr, H, cfg),
    "Chronos2": lambda tr: fc.fc_chronos(tr, H),
    "Chronos2_X": lambda tr: fc.fc_chronos(tr, H, covariates=True)}
if USE_CHRONOS:
    try:
        fc.chronos_setup()
    except Exception as e:                                         # noqa: BLE001
        print("Chronos-2 not available:", e); USE_CHRONOS = False
if not USE_CHRONOS:
    models.pop("Chronos2"); models.pop("Chronos2_X")
MAIN = [m for m in ["RW", "Naive", "MA3", "ARIMA", "AR", "AR_nest", "VAR_infl", "VAR_dinfl", "VECM",
                    "LightGBM", "Chronos2", "Chronos2_X"] if m in models]
SENS = ["RW", "VAR_infl", "VAR_infl_S", "VECM", "VECM_r1K3"]

labels = [str(p) for p in LV.index]; n = len(LV)
first = labels.index(EVAL_START) - 1
origins = list(range(first, n - 1))
show_table(pd.DataFrame([dict(h=h, origins=sum(o + h <= n - 1 for o in origins), first_origin=labels[first],
                              last_origin=labels[n - 1 - h], last_target=labels[-1]) for h in HORIZONS]),
           "t09_origins", "Number of forecast origins per horizon (identical for every model)")

# --- Integration orders inside the windows ------------------------------------------------------
def order_of(x):
    d0 = ur_row(x, "x", "trend")["decision"]; d1 = ur_row(x.diff().dropna(), "x", "drift")["decision"]
    return 0 if d0 == "stationary" else 1 if d1 == "stationary" else 2


# every expanding training window (one per origin, 57 windows; about 1 second)
iw = pd.DataFrame([dict(window_end=labels[o], **{v: order_of(LV.iloc[:o + 1][v]) for v in ["lKFE", "lCOST", "RATE"]})
                   for o in origins])
iw.to_csv(TABLE_DIR / "t09_integration_windows.csv", index=False)
show_table(pd.DataFrame([dict(series=v, windows=len(iw), **{f"order_{k}": int((iw[v] == k).sum()) for k in (0, 1, 2)})
                         for v in ["lKFE", "lCOST", "RATE"]]), "t09_integration_summary",
           "Integration order of the LEVELS in every expanding training window (2 = inflation I(1)); "
           "one row per window in tables/t09_integration_windows.csv")

# --- Rolling-origin loop -------------------------------------------------------------------------------
cvs = {}
for w in ("expanding", "sliding"):
    print(f"\n{w} window: {len(origins)} origins ({labels[first]} .. {labels[n - 2]}) ...")
    t0 = time.perf_counter()
    # sliding width = size of the first expanding window (2015-01 .. 2021-12 = 84 months);
    # `first` is the 0-based index of the first origin, so the window holds first + 1 months
    cvs[w] = ev.run_cv(LV, models, origins, H, w, w_slide=first + 1)
    print(f"  done in {time.perf_counter() - t0:.0f} s")
cv, cs = cvs["expanding"], cvs["sliding"]

kr = pd.concat([cvs[w]["kr"].assign(window=w) for w in cvs])
show_table(pd.DataFrame([dict(window=w, windows=len(d), share_r0=(d.r == 0).mean(),
                              share_r1=(d.r == 1).mean(), share_r2plus=(d.r >= 2).mean(),
                              K_values="/".join(map(str, sorted(d.K.unique()))))
                         for w, d in kr.groupby("window")]),
           "t09_rank_windows", "Cointegration rank chosen inside the training windows (VECM)", 2)
yw = pd.DataFrame([dict(window=w, model=m, window_end=e) for w in cvs for m, e in sorted(set(cvs[w]["yw"]))])
show_table(yw if len(yw) else pd.DataFrame([dict(note="none")]), "t09_yule_walker",
           "Windows where the OLS AR / VAR_infl was explosive (Yule-Walker used)")

fig, ax = plt.subplots(figsize=(7.2, 2.6))
for w, st in (("expanding", "-"), ("sliding", "--")):
    k = cvs[w]["kr"]; ax.step(range(len(k)), k.r + (0.05 if w == "sliding" else 0), st, where="post", label=w)
ax.set_xticks(range(0, len(origins), 6)); ax.set_xticklabels([labels[o] for o in origins][::6], fontsize=6)
ax.set_ylabel("rank r"); ax.legend(); ax.set_title("Johansen rank chosen inside each training window")
save_fig(fig, "fig18_rank_in_windows")

# --- Accuracy (common target) ------------------------------------------------------------------------
acc = show_table(ev.accuracy_table(cv, MAIN), "t09_accuracy",
                 "Forecast accuracy, expanding window (target: h-month log change x100; MASE: compare across rows)", 3)
wide = lambda t, c: t.pivot(index="model", columns="h", values=c).loc[t.model.unique()].add_prefix(f"{c}_h").reset_index()
show_table(wide(acc, "RMSE"), "t09_rmse_wide", "RMSE by horizon, expanding window", 3)
show_table(wide(acc, "MASE"), "t09_mase_wide", "MASE by horizon, expanding window", 3)

NESTED = [("VECM", "VAR_dinfl"), ("VAR_infl", "AR_nest")]
cw = show_table(ev.cw_table(cv, NESTED, MAIN), "t09_clark_west",
                "Clark-West tests, nested pairs (HAC h-1 lags; p_holm within horizon)", 3)
print("Clark-West tests whether the larger model's extra predictors carry information; it can\n"
      "reject even when the larger model has the higher RMSE in this sample.")
keep = np.array(cv["labels"]) != labels[first]
show_table(ev.cw_table(cv, NESTED, MAIN, keep), "t09_clark_west_no_first",
           "Clark-West tests without the first origin (2021-12)", 3)
PAIRS = [("VECM", b) for b in ["VAR_infl", "RW", "Naive", "ARIMA", "AR_nest", "LightGBM", "Chronos2", "Chronos2_X"]] + \
        [("VAR_infl", "ARIMA"), ("VAR_infl", "AR"), ("LightGBM", "MA3"), ("LightGBM", "AR"), ("Chronos2_X", "Chronos2")]
PAIRS = [p for p in PAIRS if p[0] in MAIN and p[1] in MAIN]
dm = show_table(ev.dm_table(cv, PAIRS, MAIN), "t09_diebold_mariano",
                "Diebold-Mariano tests on squared errors (HAC h-1 lags + HLN; expanding window)", 3)

prob = show_table(ev.prob_table(cv, MAIN), "t09_probabilistic",
                  "Probabilistic forecasts, expanding window (pinball loss and width in pp)", 3)
show_table(ev.main_table(acc, prob, MAIN), "t09_main_table",
           "MAIN TABLE: RMSE, MASE and pinball loss (QL) by model and horizon (* = best in column)")
show_table(ev.dm_q_table(cv, MAIN), "t09_dm_quantile",
           "Diebold-Mariano tests on the pinball loss, VECM vs others (rel_QL < 1: VECM better)", 3)
show_table(ev.coverage_test(cv, MAIN), "t09_coverage_h1",
           "Coverage of the 1-month prediction intervals (Kupiec test; p < 0.05 = wrong coverage)", 3)

# --- Sub-periods -------------------------------------------------------------------------------------------
ol = np.array(cv["labels"]); sub = []
for nm, (a, b) in SUBPERIODS.items():
    k = (ol >= a) & (ol <= b)
    A = ev.accuracy_table(cv, MAIN, k); Pp = ev.prob_table(cv, MAIN, k)
    sub.append(A[["h", "model", "n_origins", "RMSE", "MASE", "rel_RMSE_vs_VAR_infl"]]
               .merge(Pp[["h", "model", "quantile_loss", "coverage_80"]], on=["h", "model"]).assign(period=nm))
sub = pd.concat(sub)[["period", "h", "model", "n_origins", "RMSE", "MASE", "rel_RMSE_vs_VAR_infl",
                      "quantile_loss", "coverage_80"]]
show_table(sub.sort_values(["h", "period", "RMSE"]), "t09_subperiods",
           "Accuracy by sub-period of forecast origin (expanding window)", 3)
sub_r = sub.reset_index(drop=True)
best_sub = sub_r.loc[sub_r.groupby(["period", "h"]).RMSE.idxmin()]
show_table(best_sub.sort_values(["h", "period"])[["period", "h", "n_origins", "model", "RMSE", "MASE"]],
           "t09_best_subperiod", "Best model by RMSE in each sub-period", 3)

# --- Computing cost ----------------------------------------------------------------------------------------
cost = pd.DataFrame([dict(model=m, seconds_expanding=cv["secs"][m], seconds_sliding=cs["secs"][m],
                          seconds_per_origin=(cv["secs"][m] + cs["secs"][m]) / (2 * len(origins))) for m in models])
show_table(cost.sort_values("seconds_per_origin", ascending=False), "t09_cost",
           "Computing time per model (CPU)", 3)
print("LightGBM tuning took", round(state.get("LGB_TUNE_SECS", np.nan), 1), "s; loading Chronos-2 took",
      state.get("CHRONOS_LOAD_SECS"), "s.")

# --- Robustness: sliding window, sensitivity models, Chronos-2 release ------------------------------------------
show_table(ev.accuracy_table(cs, MAIN)[["h", "n_origins", "model", "RMSE", "MAE", "MASE", "rel_RMSE_vs_VAR_infl"]],
           "t09_accuracy_sliding", "Forecast accuracy, sliding window (84 months)", 3)
show_table(ev.cw_table(cs, NESTED, MAIN), "t09_clark_west_sliding", "Clark-West tests (sliding window)", 3)
show_table(ev.dm_table(cs, PAIRS, MAIN), "t09_diebold_mariano_sliding", "Diebold-Mariano tests (sliding window)", 3)
show_table(ev.prob_table(cs, MAIN), "t09_probabilistic_sliding", "Probabilistic forecasts, sliding window", 3)
show_table(ev.accuracy_table(cv, SENS)[["h", "n_origins", "model", "RMSE", "MASE", "rel_RMSE_vs_VAR_infl"]],
           "t09_sensitivity", "Sensitivity: VECM with r = 1, K = 3 fixed; VAR_infl with log sales in levels", 3)
show_table(ev.prob_table(cv, SENS[1:])[["h", "model", "quantile_loss", "coverage_80", "coverage_95"]],
           "t09_sensitivity_prob", "Sensitivity models: probabilistic forecasts", 3)
post = ol >= "2025-10"
show_table(ev.accuracy_table(cv, MAIN, post, hs=[1, 3])[["h", "n_origins", "model", "RMSE", "MASE"]],
           "t09_post_chronos", "Accuracy for origins from 2025-10 (after the Chronos-2 release)", 3)

# --- Plots ----------------------------------------------------------------------------------------------------
cmap = plt.get_cmap("tab20")
cols = {m: cmap(i) for i, m in enumerate(MAIN)}; cols["VECM"] = "red"; cols["VAR_infl"] = "steelblue"


def rmse_by_h(c):
    out = {}
    for m in MAIN:
        out[m] = [np.sqrt(np.mean(ev._E(c, h, MAIN)[0][:, MAIN.index(m)] ** 2)) for h in range(1, H + 1)]
    return pd.DataFrame(out, index=range(1, H + 1))


fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for a, (w, c) in zip(ax, cvs.items()):
    R = rmse_by_h(c)
    for m in MAIN:
        a.plot(R.index, R[m], "o-", ms=2, lw=1, color=cols[m], label=m)
    a.set_yscale("log"); a.set_xlabel("horizon h (months)"); a.set_title(f"RMSE, {w} window"); a.grid(alpha=.3)
ax[0].set_ylabel("RMSE of the h-month change (pp, log scale)"); ax[1].legend(fontsize=5, ncol=2)
fig.tight_layout(); save_fig(fig, "fig19_rmse_by_horizon")

idx = [i for i, o in enumerate(origins) if o + 12 <= n - 1]
tgt = [LV.index[origins[i] + 12].to_timestamp() for i in idx]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.plot(tgt, cv["act"][idx, 11], color="black", lw=2.2, label="actual")
for m in [x for x in ["RW", "VAR_infl", "VECM", "AR_nest", "LightGBM", "Chronos2_X"] if x in MAIN]:
    ax.plot(tgt, cv["fc"][idx, 11, cv["names"].index(m)], "--", lw=1.1, color=cols[m], label=m)
ax.set_ylabel("12-month log change of the KFE (x100)"); ax.set_xlabel("target month"); ax.legend(fontsize=6)
ax.set_title("12-month-ahead forecasts (expanding window)"); save_fig(fig, "fig20_forecasts_h12")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3))
for a, h in zip(ax, (1, 12)):
    E, ok, _ = ev._E(cv, h, MAIN)
    tt = [LV.index[origins[i] + h].to_timestamp() for i in np.where(ok)[0]]
    for nm, b, c in (("VECM vs VAR_infl", "VAR_infl", "steelblue"), ("VECM vs VAR_dinfl", "VAR_dinfl", "red")):
        a.plot(tt, np.cumsum(E[:, MAIN.index(b)] ** 2 - E[:, MAIN.index("VECM")] ** 2), color=c, label=nm)
    a.axhline(0, ls="--", color="grey"); a.set_title(f"h = {h}: rising = VECM gains"); a.legend(fontsize=6)
fig.tight_layout(); save_fig(fig, "fig21_cumulative_loss")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
for a, h in zip(ax, (1, 12)):
    M = sub[sub.h == h].pivot(index="model", columns="period", values="RMSE").loc[MAIN]
    M.plot.bar(ax=a, color=["#cccccc", "#888888", "#444444"], legend=(h == 1), width=.8)
    a.set_title(f"RMSE by sub-period of origin, h = {h}"); a.set_xlabel(""); a.tick_params(axis="x", labelsize=6)
ax[0].legend(fontsize=6); fig.tight_layout(); save_fig(fig, "fig22_rmse_subperiods")

pm = [m for m in ["VECM", "Chronos2"] if m in MAIN] or ["VECM", "VAR_infl"]
fig, ax = plt.subplots(1, len(pm), figsize=(7.2, 3), sharey=True)
ax = np.atleast_1d(ax)
for a, m in zip(ax, pm):
    Q = cv["qf"][idx, 11, :, cv["names"].index(m)]
    a.fill_between(tgt, Q[:, 0], Q[:, 8], color="#e5e5e5", label="95%")
    a.fill_between(tgt, Q[:, 2], Q[:, 6], color="#b0b0b0", label="80%")
    a.plot(tgt, Q[:, 4], "--", color=cols[m], label="median"); a.plot(tgt, cv["act"][idx, 11], color="black", label="actual")
    a.set_title(f"{m}: 80% and 95% intervals, h = 12"); a.legend(fontsize=6)
fig.tight_layout(); save_fig(fig, "fig23_intervals_h12")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
for a, lev in zip(ax, ("coverage_80", "coverage_95")):
    for m in MAIN:
        a.plot(HORIZONS, prob[prob.model == m][lev], "o-", ms=2, color=cols[m], label=m)
    a.axhline(int(lev[-2:]) / 100, ls="--", color="black"); a.set_ylim(0, 1.02)
    a.set_title(f"{lev[-2:]}% intervals: coverage (dashed = nominal)"); a.set_xlabel("horizon (months)")
ax[1].legend(fontsize=5, ncol=2); fig.tight_layout(); save_fig(fig, "fig24_coverage")

# --- Answer -------------------------------------------------------------------------------------------------------
best = pd.DataFrame([dict(h=h, n_origins=int(acc[acc.h == h].n_origins.iloc[0]),
                          best_RMSE=acc[acc.h == h].sort_values("RMSE").model.iloc[0],
                          best_MASE=acc[acc.h == h].sort_values("MASE").model.iloc[0],
                          best_pinball=prob[prob.h == h].sort_values("quantile_loss").model.iloc[0]) for h in HORIZONS])
show_table(best, "t09_best", "Best model at each horizon (expanding window)")
sig_cw = cw[cw.p_holm < .05]; sig_dm = dm[dm.p_holm < .05]
print("Significant at 5% after the Holm adjustment:\n  Clark-West:",
      "none" if sig_cw.empty else "; ".join(f"{r.model} h={r.h}" for r in sig_cw.itertuples()),
      "\n  Diebold-Mariano:",
      "none" if sig_dm.empty else "; ".join(f"{r.model} vs {r.vs} h={r.h}" for r in sig_dm.itertuples()))

# --- Forecast for the next 12 months (all data) -------------------------------------------------------------
fut = pd.period_range(LV.index[-1] + 1, periods=12, freq="M").astype(str)
nx = {"month": fut}
for m in [x for x in ["VAR_infl", "VECM", "AR_nest", "Chronos2", "Chronos2_X"] if x in models]:
    nx[f"{m}_KFE"] = np.exp(np.asarray(models[m](LV)["point"], dtype=float))
show_table(pd.DataFrame(nx), "t09_next12", "Forecast of the KFE index for the next 12 months (point forecasts)", 1)
