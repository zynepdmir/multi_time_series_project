"""Step 3 - Cointegration tests and the Plan A / Plan B decision (report Section III).

Z = (d_lKFE, RATE, lSALES, d_lCOST): house-price inflation, loan rate, log sales,
cost inflation. Johansen case 2 (constant restricted to the cointegrating space),
centred seasonal dummies, Reinsel-Ahn small-sample correction (statistics x (T-mK)/T).

Outputs
  tables: t03_pretests, t03_engle_granger, t03_eg_ecm, t03_lag_order, t03_johansen,
          t03_rank_robustness, t03_lttest
  state:  K_VECM, R_VECM_EST, R_VECM, PLAN
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm

from stat563.config import K_MAX, OUTLIER_MONTHS
from stat563.data import load_all, impulse_dummies
from stat563.unitroot import ur_row, schwert_pmax
from stat563.var import VAR, serial_lm, portmanteau_adj
from stat563.johansen import Johansen, lttest
from stat563.forecasting import choose_K
from stat563.output import show_table, save_state, load_state

Y, LV, Z, X = load_all()
state = load_state()
INFL_I1 = state.get("INFL_I1", True)

# --- Pretests on the I(1) system ------------------------------------------------------
pre = []
for v, det in [("d_lKFE", "drift"), ("RATE", "drift"), ("lSALES", "trend"), ("d_lCOST", "drift")]:
    pre.append(ur_row(Z[v], f"{v} (level)", det))
    pre.append(ur_row(Z[v].diff().dropna(), f"{v} (diff)", "drift"))
show_table(pd.DataFrame(pre), "t03_pretests", "Unit-root pretests on the I(1) system Z", 3)

# --- Engle-Granger -------------------------------------------------------------------------
def eg(y, Xr, label, cv5):
    res = sm.OLS(y, sm.add_constant(Xr)).fit().resid
    a = adfuller(res, maxlag=schwert_pmax(len(y)), regression="n", autolag="AIC")
    return dict(regression=label, EG_ADF=a[0], cv5=cv5, cointegrated_5pct=a[0] < cv5)


eg_tab = show_table(pd.DataFrame([
    eg(Z["d_lKFE"], Z[["d_lCOST"]], "d_lKFE on d_lCOST", -3.34),
    eg(Z["d_lCOST"], Z[["d_lKFE"]], "d_lCOST on d_lKFE", -3.34),
    eg(Z["d_lKFE"], Z[["RATE", "lSALES", "d_lCOST"]], "d_lKFE on RATE, lSALES, d_lCOST", -4.10)]),
    "t03_engle_granger", "Engle-Granger cointegration tests (5% critical values of Phillips-Ouliaris)", 3)

u = sm.OLS(Z["d_lKFE"], sm.add_constant(Z[["d_lCOST"]])).fit().resid
ecm = []
for dep in ["d_lKFE", "d_lCOST"]:
    d = pd.DataFrame({"dy": Z[dep].diff(), "u_l1": u.shift(1), "dk_l1": Z["d_lKFE"].diff().shift(1),
                      "dc_l1": Z["d_lCOST"].diff().shift(1)}).dropna()
    M = pd.get_dummies(d.index.month, prefix="m", drop_first=True, dtype=float).set_index(d.index)
    f = sm.OLS(d["dy"], sm.add_constant(pd.concat([d[["u_l1", "dk_l1", "dc_l1"]], M], axis=1))).fit()
    ecm.append(dict(equation=f"D({dep})", alpha=f.params["u_l1"], t_value=f.tvalues["u_l1"],
                    p_value=f.pvalues["u_l1"]))
show_table(pd.DataFrame(ecm), "t03_eg_ecm", "Engle-Granger error-correction equations", 3)
if not eg_tab.cointegrated_5pct.iloc[0]:
    print("Caution: these ECMs use the residual of a regression that FAILS the Engle-Granger test,\n"
          "so they are not evidence of error correction; the system (Johansen) results are used.")

# --- Lag order of the levels VAR ------------------------------------------------------------
kd = []
for K in range(1, K_MAX + 1):
    f = VAR(Z, K); s = serial_lm(f, 5)
    kd.append(dict(K=K, ES5_p=s["ES_p"], BG5_p=s["BG_p"], PT12_p=portmanteau_adj(f, 12)[1]))
show_table(pd.DataFrame(kd), "t03_lag_order", "Levels VAR of Z: residual checks by lag order K", 3)
K_VECM = choose_K(Z, K_MAX)
print(f"Chosen K = {K_VECM}: the smallest K >= 2 whose residuals pass the Edgerton-Shukur test "
      f"(VECM with {K_VECM - 1} lagged differences).")

# --- Johansen -------------------------------------------------------------------------------
jo = Johansen(Z, K_VECM)
jt = show_table(jo.table(), "t03_johansen",
                "Johansen trace and max-eigenvalue tests, case 2 (RA = Reinsel-Ahn corrected)", 3)
R_VECM = jo.rank()
print(f"Rank chosen by the sequential RA-corrected trace test: r = {R_VECM}")

D = impulse_dummies(Z, OUTLIER_MONTHS)
specs = [("baseline: case 2, K chosen", Z, K_VECM, "const", None),
         ("K = 2", Z, 2, "const", None), ("K = 4", Z, 4, "const", None), ("K = 5", Z, 5, "const", None),
         ("case 3 (unrestricted constant)", Z, K_VECM, "none", None),
         ("with crisis-month dummies", Z, K_VECM, "const", D.to_numpy()),
         ("bivariate: d_lKFE, d_lCOST", Z[["d_lKFE", "d_lCOST"]], K_VECM, "const", None),
         ("without sales: d_lKFE, RATE, d_lCOST", Z[["d_lKFE", "RATE", "d_lCOST"]], K_VECM, "const", None)]
rob = []
for name, Zm, K, ec, dv in specs:
    j = Johansen(Zm, K, ec, dumvar=dv); t = j.table()
    rob.append(dict(specification=name, K=K, m=Zm.shape[1], trace_r0_RA=t.trace_RA.iloc[0],
                    cv5=t.trace_cv5.iloc[0], rank_trace=j.rank("trace"), rank_maxeig=j.rank("maxeig")))
rob = show_table(pd.DataFrame(rob), "t03_rank_robustness", "Robustness of the cointegration rank", 2)
share = float((rob.rank_trace >= 1).mean())
print(f"Cointegration (r >= 1) found in {int((rob.rank_trace >= 1).sum())} of {len(rob)} specifications.")

if R_VECM >= 1:
    LR, df, p = lttest(Z, K_VECM, R_VECM)
    show_table(pd.DataFrame([dict(H0="case 2: no linear trend, constant restricted to beta",
                                  LR=LR, df=df, p_value=p)]), "t03_lttest", "Deterministic case (lttest)", 3)

# --- Plan decision ------------------------------------------------------------------------------
R_VECM_EST = R_VECM
PLAN = "A" if (INFL_I1 and R_VECM_EST >= 1 and share >= 0.5) else "B"
if PLAN == "B":
    R_VECM = max(R_VECM_EST, 1)          # Parts on the VECM still run, for comparison only
print("\n" + "=" * 70)
if PLAN == "A":
    print(f"PLAN A: cointegration rank r = {R_VECM} -> VECM (step 4).\n"
          "Plan B (VAR_infl, steps 5-7) is also estimated in full: the I(1) evidence is split.")
else:
    print("PLAN B: conclusions rest on VAR_infl (steps 5-7); the VECM (step 4) runs with r = 1 "
          "for comparison only.")
print("=" * 70)
save_state(K_VECM=K_VECM, R_VECM_EST=R_VECM_EST, R_VECM=R_VECM, PLAN=PLAN, SHARE_COINT=share)
