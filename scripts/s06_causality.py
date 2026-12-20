"""Step 6 - PLAN B: Granger and Toda-Yamamoto causality in VAR_infl (report Section VI).

Toda & Yamamoto (1995): VAR(p + d_max) with d_max = 1, Wald test on the first p lags
only, chi2(p): valid whether the inflation rates are I(0) or I(1).

Outputs
  tables: t06_granger_pairs, t06_granger_wild, t06_granger_by_lag, t06_granger_joint,
          t06_system_causality, t06_toda_yamamoto, t06_robustness, t06_summary_into_kfe,
          t06_summary_from_kfe
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from stat563.config import DMAX, N_WILD, P_MAX
from stat563.data import load_all, make_var_infl, make_dZ
from stat563.var import VAR, var_select, wald_lags, wild_granger, block_granger, instantaneous_causality
from stat563.output import show_table, need_state

Y, LV, Z, X = load_all()
P = need_state("P_VAR", "s05_var_infl.py")
fit = VAR(X, P); vx = list(X.columns)

gc = [dict(cause=c, effect=e, F=w["F"], df1=P, df2=fit.df, p_value=w["p_F"])
      for c in vx for e in vx if c != e for w in [wald_lags(fit, c, e, P)]]
show_table(pd.DataFrame(gc), "t06_granger_pairs", f"Pairwise Granger F tests in VAR_infl({P})", 3)

wg = [dict(cause=c, effect="d_lKFE", **wild_granger(fit, c, "d_lKFE", N_WILD))
      for c in ["d_lCOST", "d_RATE", "d_lSALES"]]
show_table(pd.DataFrame(wg), "t06_granger_wild",
           f"Granger tests into house-price inflation with wild-bootstrap p-values ({N_WILD} draws)", 3)

ls = []
for p in range(1, P_MAX + 1):
    f = VAR(X, p)
    ls.append(dict(p=p, **{f"{c}_to_KFE_p": wald_lags(f, c, "d_lKFE", p)["p_F"]
                           for c in ["d_lCOST", "d_RATE", "d_lSALES"]}))
show_table(pd.DataFrame(ls), "t06_granger_by_lag", "Granger tests into house-price inflation by lag length", 3)

jt = block_granger(fit, ["d_lCOST", "d_RATE", "d_lSALES"], ["d_lKFE"])
show_table(pd.DataFrame([dict(H0="cost, rate and sales jointly do not Granger-cause house-price inflation",
                              **jt)]), "t06_granger_joint", "Joint Granger test into house-price inflation", 4)

blk = []
for c in vx:
    g = block_granger(fit, [c], [e for e in vx if e != c]); ic = instantaneous_causality(fit, c)
    blk.append(dict(cause=c, granger_F=g["F"], granger_p=g["p"], instantaneous_chisq=ic["chisq"],
                    instantaneous_p=ic["p"]))
show_table(pd.DataFrame(blk), "t06_system_causality",
           "System Granger causality (cause -> all others) and instantaneous causality", 3)

tyf = VAR(X, P + DMAX)
ty = [dict(cause=c, effect=e, chisq=w["chisq"], df=P, p_value=w["p_chisq"])
      for c in vx for e in vx if c != e for w in [wald_lags(tyf, c, e, P)]]
ty = show_table(pd.DataFrame(ty), "t06_toda_yamamoto",
                f"Toda-Yamamoto tests (VAR_infl({P}+{DMAX}), first {P} lags tested)", 3)

alt = {"baseline VAR_infl": (X, "const"),
       "changes in inflation (VAR_dinfl system)": (make_dZ(LV)[["dd_lCOST", "d_RATE", "d_lSALES", "dd_lKFE"]], "const"),
       "sales in log levels (+ trend)": (make_var_infl(LV, sales_levels=True), "both")}
rob = []
for nm, (Xa, det) in alt.items():
    pa = var_select(Xa, P_MAX, det)[1]["AIC"]; fa = VAR(Xa, pa, det); kfe = Xa.columns[3]
    rob.append(dict(system=nm, p_AIC=pa, **{f"{lab}_to_KFE_p": wald_lags(fa, Xa.columns[j], kfe, pa)["p_F"]
                                            for j, lab in enumerate(["COST", "RATE", "SALES"])}))
show_table(pd.DataFrame(rob), "t06_robustness", "Granger tests into house-price inflation: other systems", 3)

pick = lambda tab, col, c, e: float(tab[(tab.cause == c) & (tab.effect == e)][col].iloc[0])
gcd = pd.DataFrame(gc); wgd = pd.DataFrame(wg)
summ = pd.DataFrame([dict(cause=c, Granger_F_p=pick(gcd, "p_value", c, "d_lKFE"),
                          wild_bootstrap_p=float(wgd[wgd.cause == c].p_wild.iloc[0]),
                          TodaYamamoto_p=pick(ty, "p_value", c, "d_lKFE"))
                     for c in ["d_lCOST", "d_RATE", "d_lSALES"]])
show_table(summ, "t06_summary_into_kfe", "Summary: causality into house-price inflation (p-values)", 3)
rev = pd.DataFrame([dict(effect=e, Granger_F_p=pick(gcd, "p_value", "d_lKFE", e),
                         TodaYamamoto_p=pick(ty, "p_value", "d_lKFE", e)) for e in ["d_lCOST", "d_RATE", "d_lSALES"]])
show_table(rev, "t06_summary_from_kfe", "Summary: does house-price inflation cause the others? (p-values)", 3)
