"""Step 5 - PLAN B: VAR_infl, the VAR in the inflation rates themselves (report Sections
IV and VI). Variables: cost inflation d_lCOST, change in the loan rate d_RATE, change
in log sales d_lSALES, house-price inflation d_lKFE; constant + 11 seasonal dummies.

Lag order rule: the smallest p that is stable and whose residuals pass both the
Breusch-Godfrey and the Edgerton-Shukur LM tests at 5% (criteria AND residual checks,
as in the lecture's Philadelphia Fed example); if none up to 8 passes, the AIC order.

Outputs
  tables: t05_lag_criteria, t05_diag_by_lag, t05_chosen_tests, t05_cusum, t05_large_residuals,
          t05_zero_restrictions, t05_dummies
  figures: fig12_roots, fig13_cusum, fig14_residuals_kfe
  state:  P_VAR
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.diagnostic import breaks_cusumolsresid

from stat563.config import P_MAX, OUTLIER_MONTHS
from stat563.data import load_all, impulse_dummies, ym
from stat563.var import VAR, var_select, var_diag
from stat563.output import show_table, save_fig, save_state, load_state

Y, LV, Z, X = load_all()
crit, choice = var_select(X, P_MAX)
show_table(crit, "t05_lag_criteria", "Lag selection criteria of VAR_infl (common sample)", 4)
print("Chosen by the criteria:", choice)

diag = pd.DataFrame([var_diag(VAR(X, p)) for p in range(1, P_MAX + 1)])
show_table(diag, "t05_diag_by_lag", "VAR_infl residual checks by lag order (p-values)", 3)
ok = diag[(diag.max_root < 1) & (diag.BG5_p > .05) & (diag.ES5_p > .05)]
P_VAR = int(ok.p.min()) if len(ok) else choice["AIC"]
print(f"Chosen lag order P_VAR = {P_VAR}",
      "(smallest stable p with clean LM tests)" if len(ok) else "(AIC; no p passes both LM tests)")
save_state(P_VAR=P_VAR)

fit = VAR(X, P_VAR)
d = var_diag(fit)
show_table(pd.DataFrame([dict(test=k, value=v) for k, v in d.items()]), "t05_chosen_tests",
           f"Tests of the chosen VAR_infl({P_VAR}) (p-values; portmanteau sensitive to crisis outliers)", 3)

rt = fit.roots()
fig, ax = plt.subplots(figsize=(3.4, 3.4))
th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), color="grey", lw=.8)
ax.scatter(rt.real, rt.imag, s=10, color="navy"); ax.set_aspect("equal")
ax.set_xlabel("real"); ax.set_ylabel("imaginary"); ax.set_title("Eigenvalues of the companion matrix")
save_fig(fig, "fig12_roots")

cus, fig_rows = [], []
fig, ax = plt.subplots(4, 1, figsize=(6, 6), sharex=True)
for i, v in enumerate(X.columns):
    stat, pval, _ = breaks_cusumolsresid(fit.U[:, i], ddof=fit.m)
    cus.append(dict(equation=v, OLS_CUSUM=stat, p_value=pval))
    e = fit.U[:, i]; c = np.cumsum(e - e.mean()) / (e.std(ddof=fit.m) * np.sqrt(len(e)))
    ax[i].plot(np.linspace(0, 1, len(c)), c, color="navy", lw=.9)
    for s in (1.36, -1.36):
        ax[i].axhline(s, color="red", lw=.8)
    ax[i].set_title(f"OLS-CUSUM, equation {v}", fontsize=7)
fig.tight_layout(); save_fig(fig, "fig13_cusum")
show_table(pd.DataFrame(cus), "t05_cusum", "OLS-CUSUM stability tests (H0: stable coefficients)", 3)

lab = ym(X)[P_VAR:]
fig, ax = plt.subplots(figsize=(7.2, 2.6))
k = list(X.columns).index("d_lKFE")
ax.plot(X.index[P_VAR:].to_timestamp(), 100 * fit.U[:, k], color="navy", lw=.8)
ax.axhline(0, color="grey", lw=.6); ax.set_ylabel("x100"); ax.grid(alpha=.3)
ax.set_title("Residuals of the house-price inflation equation"); save_fig(fig, "fig14_residuals_kfe")
S = fit.U / fit.U.std(0)
big = [dict(month=lab[t], variable=X.columns[j], std_residual=S[t, j])
       for t, j in zip(*np.where(np.abs(S) > 3))]
show_table(pd.DataFrame(big).sort_values("month") if big else pd.DataFrame(columns=["month"]),
           "t05_large_residuals", "Residuals larger than 3 standard deviations")

# --- LR test of zero restrictions (sequential elimination, |t| < 2) -------------------------
Xr, Yd, n, K = fit.X, fit.y, fit.n, fit.K
R = np.ones((K, Xr.shape[1]), bool)
for i in range(K):
    while True:
        cols = np.where(R[i])[0]
        Xi = Xr[:, cols]; b = np.linalg.lstsq(Xi, Yd[:, i], rcond=None)[0]
        e = Yd[:, i] - Xi @ b; s2 = e @ e / (n - len(cols))
        tv = np.abs(b / np.sqrt(s2 * np.diag(np.linalg.pinv(Xi.T @ Xi))))
        if tv.min() >= 2 or len(cols) == 1:
            break
        R[i, cols[np.argmin(tv)]] = False
q = int((~R).sum())
Ur = np.column_stack([Yd[:, i] - Xr[:, R[i]] @ np.linalg.lstsq(Xr[:, R[i]], Yd[:, i], rcond=None)[0]
                      for i in range(K)])
S_u = fit.U.T @ fit.U / n; S_ols = Ur.T @ Ur / n
Xb = np.zeros((n * K, int(R.sum()))); off = 0
for i in range(K):
    c = Xr[:, R[i]]; Xb[i * n:(i + 1) * n, off:off + c.shape[1]] = c; off += c.shape[1]
yv = Yd.T.ravel(); S_ml = S_ols.copy()
for _ in range(500):                                         # iterated EGLS
    Wi = np.kron(np.linalg.inv(S_ml), np.eye(n))
    g = np.linalg.solve(Xb.T @ Wi @ Xb, Xb.T @ Wi @ yv)
    Sn = (yv - Xb @ g).reshape(K, n) @ (yv - Xb @ g).reshape(K, n).T / n
    if np.max(np.abs(Sn - S_ml)) < 1e-14:
        S_ml = Sn; break
    S_ml = Sn
c = Xr.shape[1]
lr = [dict(estimator=lab_, coefficients_left=int(R.sum()), restrictions=q,
           LR=(n - c) * (np.linalg.slogdet(Sr)[1] - np.linalg.slogdet(S_u)[1]),
           p_value=stats.chi2.sf((n - c) * (np.linalg.slogdet(Sr)[1] - np.linalg.slogdet(S_u)[1]), q))
      for lab_, Sr in (("OLS equation by equation", S_ols), ("iterated EGLS (ML)", S_ml))]
show_table(pd.DataFrame(lr), "t05_zero_restrictions",
           "LR test of the zero restrictions from sequential elimination (|t| < 2)", 3)

# --- Robustness: crisis impulse dummies and regime step dummies --------------------------------------
D = impulse_dummies(X, OUTLIER_MONTHS).to_numpy()
brk = load_state().get("INFL_BREAKS", ["2021-10", "2023-09"])
Sdum = np.column_stack([(np.array(ym(X)) > b).astype(float) for b in brk])
rows = []
for name, ex in (("seasonal dummies", None), ("seasonal + crisis dummies", D),
                 ("seasonal + regime step dummies", Sdum)):
    f = VAR(X, P_VAR, exog=ex)
    rows.append(dict(model=name, **var_diag(f)))
show_table(pd.DataFrame(rows), "t05_dummies",
           "VAR_infl diagnostics with crisis-month and regime (mean-shift) dummies", 3)
