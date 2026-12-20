"""Step 7 - PLAN B: structural VAR on VAR_infl (report Section VI).

Recursive identification (Cholesky) in the order cost inflation -> change in the loan
rate -> sales growth -> house-price inflation: house prices react to all shocks within
the month; costs react to none of them within the month. Bootstrap bands: residual
bootstrap with rescaled residuals (1000 replications).

Outputs
  tables: t07_diagonal_test, t07_impact, t07_overidentification, t07_irf, t07_shock_sizes,
          t07_fevd, t07_fevd_orderings, t07_rate_shock
  figures: fig15_svar_irf_kfe, fig16_svar_irf_all, fig17_fevd_kfe
"""
import sys
from itertools import permutations
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize, stats

from stat563.config import IRF_H, N_BOOT
from stat563.data import load_all
from stat563.var import VAR, lr_diagonal, boot_irf, chol_order
from stat563.output import show_table, save_fig, need_state

Y, LV, Z, X = load_all()
P = need_state("P_VAR", "s05_var_infl.py")
fit = VAR(X, P); vx = list(X.columns); K = len(vx); kfe = vx.index("d_lKFE")

show_table(pd.DataFrame([dict(H0="residual covariance matrix is diagonal", **lr_diagonal(fit))]),
           "t07_diagonal_test", "Is there an identification problem? (LR test, H0: Omega diagonal)", 4)

Su = fit.U.T @ fit.U / fit.n                 # ML covariance (likelihood-ratio tests)
Pc = np.linalg.cholesky(fit.sigma)           # impact matrix, as used by the impulse responses
show_table(pd.DataFrame(Pc, index=vx, columns=[f"shock_{v}" for v in vx]).reset_index(names="variable"),
           "t07_impact", "Impact matrix of the recursive SVAR (Cholesky factor; log points)", 5)


# --- Over-identifying restrictions (A-model, A u = B e, B diagonal), ML -------------------------
def fit_A(zeros):
    """ML estimate of a lower-triangular A (unit diagonal) with extra zeros; B diagonal."""
    free = [(i, j) for i in range(K) for j in range(i) if (vx[i], vx[j]) not in zeros]
    Ainit = np.linalg.inv(Pc / np.diag(Pc))

    def build(th):
        A = np.eye(K)
        for (i, j), t in zip(free, th[:len(free)]):
            A[i, j] = t
        return A, np.exp(th[len(free):])

    def nll(th):
        A, b = build(th)
        return -(np.log(abs(np.linalg.det(A))) - np.sum(np.log(b))
                 - 0.5 * np.trace(A.T @ np.diag(b ** -2) @ A @ Su))
    th0 = np.r_[[Ainit[i, j] for i, j in free], np.log(np.diag(Pc))]
    res = optimize.minimize(nll, th0, method="BFGS", options=dict(gtol=1e-10, maxiter=10000))
    A, b = build(res.x)
    S_r = np.linalg.inv(A) @ np.diag(b ** 2) @ np.linalg.inv(A).T
    LR = fit.n * (np.linalg.slogdet(S_r)[1] - np.linalg.slogdet(Su)[1])
    return A, b, LR


R1 = ("d_lKFE", "d_RATE"); R2 = ("d_lSALES", "d_lCOST")
ov = []
for lab, zs in (("R1: house prices do not react to the rate within the month", [R1]),
                ("R2: sales do not react to costs within the month", [R2]), ("R1 and R2 jointly", [R1, R2])):
    A, b, LR = fit_A(zs)
    ov.append(dict(restriction=lab, LR=LR, df=len(zs), p_value=stats.chi2.sf(LR, len(zs))))
ov = show_table(pd.DataFrame(ov), "t07_overidentification", "LR tests of over-identifying restrictions", 3)
print("At least one restriction rejected at 5%: the recursive model stays the baseline."
      if (ov.p_value < .05).any() else "No restriction rejected at 5%.")
A_ov, b_ov, _ = fit_A([R1, R2]); B_ov = np.linalg.inv(A_ov) @ np.diag(b_ov)

# --- Impulse responses of house-price inflation, bootstrap bands -----------------------------
print(f"\nBootstrapping the SVAR impulse responses ({N_BOOT} replications) ...")
bt = boot_irf(fit, "d_lKFE", IRF_H, N_BOOT)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
for a, j in zip(ax.ravel(), range(K)):
    a.fill_between(range(IRF_H + 1), 100 * bt["lo"][j], 100 * bt["hi"][j], color="lightgrey")
    a.plot(range(IRF_H + 1), 100 * bt["est"][j], color="navy"); a.axhline(0, color="red", lw=.6)
    a.set_title(f"House-price inflation: response to a {vx[j]} shock", fontsize=7); a.set_ylabel("pp")
for a in ax[1]:
    a.set_xlabel("months after the shock")
fig.tight_layout(); save_fig(fig, "fig15_svar_irf_kfe")
hh = [0, 1, 3, 6, 12, 24]
irf = [dict(shock=vx[j], horizon=h, irf_pp=100 * bt["est"][j, h], lo95=100 * bt["lo"][j, h],
            hi95=100 * bt["hi"][j, h], log_level_response_pct=100 * np.cumsum(bt["est"][j])[h])
       for j in range(K) for h in hh]
show_table(pd.DataFrame(irf), "t07_irf",
           "Responses of house-price inflation to one-s.d. structural shocks (pp; 95% bootstrap band)", 3)
units = ["monthly cost inflation (log pts)", "pp change in the mortgage rate", "change in log sales",
         "monthly house-price inflation (log pts)"]
show_table(pd.DataFrame([dict(shock=vx[j], size_on_impact=Pc[j, j], units=units[j]) for j in range(K)]),
           "t07_shock_sizes", "Size of a one-standard-deviation structural shock", 5)

psi = fit.psi(IRF_H)
fig, ax = plt.subplots(K, K, figsize=(7.2, 6.2), sharex=True)
for i in range(K):
    for j in range(K):
        ax[i, j].plot(range(IRF_H + 1), psi[:, i, j], color="navy", lw=1); ax[i, j].axhline(0, color="red", lw=.5)
        ax[i, j].set_title(f"{vx[j]} -> {vx[i]}", fontsize=6); ax[i, j].tick_params(labelsize=5)
fig.suptitle("Recursive SVAR: responses (rows) to one-s.d. shocks (columns)", fontsize=8)
fig.tight_layout(); save_fig(fig, "fig16_svar_irf_all")


def fevd(ps, i, h):
    num = (ps[:h, i, :] ** 2).sum(0); return 100 * num / num.sum()


fe = pd.DataFrame([dict(horizon=h, **{f"share_{vx[j]}": fevd(psi, kfe, h)[j] for j in range(K)})
                   for h in (1, 3, 6, 12, 24)])
show_table(fe, "t07_fevd", "FEVD of house-price inflation (%)", 1)
fig, ax = plt.subplots(figsize=(6, 3))
hs = np.arange(1, IRF_H + 1); bottom = np.zeros(len(hs))
for j, col in zip(range(K), ["orange", "steelblue", "darkgreen", "grey"]):
    v = np.array([fevd(psi, kfe, h)[j] for h in hs])
    ax.bar(hs, v, bottom=bottom, color=col, label=vx[j]); bottom += v
ax.set_xlabel("horizon (months)"); ax.set_ylabel("%"); ax.legend(fontsize=6, ncol=4)
ax.set_title("Variance decomposition of house-price inflation (recursive SVAR)")
save_fig(fig, "fig17_fevd_kfe")

rows = []
for o in permutations(vx):
    ps = fit.psi(12, list(o)); f12 = fevd(ps, kfe, 12)
    rows.append({vx[j]: f12[j] for j in range(K)})
R = pd.DataFrame(rows)
show_table(pd.DataFrame({"shock": vx, "chosen_ordering": fevd(fit.psi(12), kfe, 12),
                         "min_24_orderings": R.min().values, "max_24_orderings": R.max().values}),
           "t07_fevd_orderings", "FEVD of house-price inflation at h = 12 (%): all 24 orderings", 1)

Ph = fit.phi(12); jr = vx.index("d_RATE")
alt = ["d_lCOST", "d_lSALES", "d_lKFE", "d_RATE"]
cmp = pd.DataFrame({"horizon": [0, 1, 3, 6, 12],
                    "recursive": [100 * (Ph[h] @ Pc)[kfe, jr] for h in (0, 1, 3, 6, 12)],
                    "rate_ordered_last": [100 * fit.psi(12, alt)[h, kfe, jr] for h in (0, 1, 3, 6, 12)],
                    "over_identified_R1_R2": [100 * (Ph[h] @ B_ov)[kfe, jr] for h in (0, 1, 3, 6, 12)]})
show_table(cmp, "t07_rate_shock",
           "Response of house-price inflation to a rate shock (pp) under three identifications", 3)
