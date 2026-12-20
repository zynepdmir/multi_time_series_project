"""Step 4 - PLAN A: the VECM. Who follows whom, speed of adjustment, diagnostics,
causality, impulse responses, long-run impact, variance decomposition
(report Sections IV and VI).

Outputs
  tables: t04_beta, t04_alpha, t04_restrictions, t04_speed, t04_persistence, t04_diagnostics,
          t04_causality, t04_weak_exogeneity, t04_toda_yamamoto_Z, t04_resid_corr,
          t04_irf, t04_long_run_impact, t04_fevd, t04_orderings, t04_girf
  figures: fig09_persistence_profile, fig10_equilibrium_error, fig11_vecm_irf
Runtime: a few seconds (bootstrap bands, 1000 replications).
"""
import sys
from itertools import permutations
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from stat563.config import Z_IRF_ORDER, IRF_H_VECM, N_BOOT, SEED, SEASON
from stat563.data import load_all
from stat563.var import VAR, season_dummies, serial_lm, portmanteau_adj, jb_multi, arch_multi, wald_lags, chol_order
from stat563.johansen import Johansen
from stat563.output import show_table, save_fig, need_state, load_state

Y, LV, Z, X = load_all()
K = need_state("K_VECM", "s03_cointegration.py"); r = need_state("R_VECM", "s03_cointegration.py")
if load_state().get("PLAN") != "A":
    print("PLAN B was chosen: the VECM runs with r = 1 for comparison only.")
m = Z.shape[1]; vn = list(Z.columns)
jo = Johansen(Z, K)
v = jo.vecm(r)

# --- beta and alpha -------------------------------------------------------------------
show_table(pd.DataFrame({"term": jo.z1names, **{f"beta{j + 1}": v.beta[:, j] for j in range(r)}}),
           "t04_beta", "Cointegrating vector beta (normalised on house-price inflation)")
tv = v.tvalues()
al = [dict(equation=e, term=f"ect{j + 1}", alpha=v.coef.loc[f"ect{j + 1}", e], t_value=tv.loc[f"ect{j + 1}", e],
           p_value=2 * stats.t.sf(abs(tv.loc[f"ect{j + 1}", e]), v.df)) for e in vn for j in range(r)]
show_table(pd.DataFrame(al), "t04_alpha", "Adjustment coefficients alpha (OLS t-tests)", 3)

# --- LR tests of restrictions on beta and alpha (r = 1) --------------------------------------
E5 = np.eye(5); E4 = np.eye(4)
triv = lambda i: np.column_stack([E5[:, i], E5[:, 4]])
H_unit = np.column_stack([[1, 0, 0, -1, 0], E5[:, 1], E5[:, 2], E5[:, 4]])
H_only2 = np.column_stack([E5[:, 0], E5[:, 3], E5[:, 4]])
A_not = lambda i: np.delete(E4, i, axis=1)
tests = [("beta: house-price inflation alone is stationary (trivial vector)", jo.blrtest(triv(0), 1)),
         ("beta: loan rate alone is stationary (trivial vector)", jo.blrtest(triv(1), 1)),
         ("beta: log sales alone is stationary (trivial vector)", jo.blrtest(triv(2), 1)),
         ("beta: cost inflation alone is stationary (trivial vector)", jo.blrtest(triv(3), 1)),
         ("beta: one-for-one pass-through (d_lKFE - d_lCOST)", jo.blrtest(H_unit, 1)),
         ("beta: only the two inflation rates (no RATE, lSALES)", jo.blrtest(H_only2, 1)),
         ("alpha: house-price inflation weakly exogenous", jo.alrtest(A_not(0), 1)),
         ("alpha: mortgage rate weakly exogenous", jo.alrtest(A_not(1), 1)),
         ("alpha: sales weakly exogenous", jo.alrtest(A_not(2), 1)),
         ("alpha: cost inflation weakly exogenous", jo.alrtest(A_not(3), 1)),
         ("alpha: only cost inflation adjusts", jo.alrtest(E4[:, [3]], 1))]
restr = show_table(pd.DataFrame([dict(hypothesis=h, LR=t[0], df=t[1], p_value=t[2]) for h, t in tests]),
                   "t04_restrictions", "LR tests of restrictions on beta and alpha", 4)
print("\nWHO FOLLOWS WHOM? (p < 0.05: the variable adjusts to the long-run relation between the\n"
      "inflation rates, i.e. it follows)")
for _, row in restr[restr.hypothesis.str.contains("weakly exogenous")].iterrows():
    nm = row.hypothesis.replace("alpha: ", "").replace(" weakly exogenous", "")
    print(f"  {nm:28s} p = {row.p_value:.3f} -> {'adjusts (follows)' if row.p_value < 0.05 else 'does not adjust'}")

# --- Speed of adjustment and persistence profile ---------------------------------------------
a = v.alpha[:, 0]; bb = v.beta[:m, 0]
rho_sys = 1 + bb @ a
rho_cost = 1 + a[3] * bb[3]
y = np.array([1.0, 0, 0, 0]); dys = [np.zeros(m) for _ in range(K - 1)]
z = []
for h in range(61):
    z.append(bb @ y)
    dy = a * (bb @ y) + sum(G @ d for G, d in zip(v.Gamma, dys))
    dys = ([dy] + dys)[:K - 1]; y = y + dy
zz = np.abs(np.array(z) / z[0])
hl = lambda rho: np.log(0.5) / np.log(abs(rho)); h95 = lambda rho: np.log(0.05) / np.log(abs(rho))
speed = pd.DataFrame({"measure": ["only cost inflation adjusts (1 + alpha_COST beta_COST)",
                                  "whole system, no short-run dynamics (1 + beta'alpha)",
                                  "full VECM (simulated equilibrium error)"],
                      "factor": [rho_cost, rho_sys, np.nan],
                      "half_life_months": [hl(rho_cost), hl(rho_sys), int(np.argmax(zz <= .5))],
                      "months_to_95pct": [h95(rho_cost), h95(rho_sys), int(np.argmax(zz <= .05))]})
show_table(speed, "t04_speed", "Speed of adjustment", 2)
Ph = v.phi(36); Sg = v.sigma
pp = np.array([bb @ Ph[h] @ Sg @ Ph[h].T @ bb for h in range(37)]) / (bb @ Sg @ bb)
show_table(pd.DataFrame({"horizon": range(13), "persistence_profile": pp[:13]}), "t04_persistence",
           "Persistence profile of the equilibrium error (Pesaran-Shin)", 3)
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(range(37), pp, "o-", ms=3, color="navy"); ax.axhline(.5, ls="--", color="grey", lw=.7)
ax.set_xlabel("months after the shock"); ax.set_ylabel("profile"); ax.grid(alpha=.3)
ax.set_title("Persistence profile of the equilibrium error"); save_fig(fig, "fig09_persistence_profile")

# --- Diagnostics (VECM in levels form) -------------------------------------------------------
rows = np.arange(K, len(Z))
Xlev = np.column_stack([jo.Y[rows - l] for l in range(1, K + 1)] +
                       [np.ones(len(rows)), season_dummies(np.asarray(Z.index.month)[rows])])
sl = serial_lm(v, 5, v.U, Xlev)


class _P:                       # minimal object for the portmanteau degrees of freedom
    p = K


vdiag = dict(ES5_p=sl["ES_p"], BG5_p=sl["BG_p"], PT12_p=portmanteau_adj(_P, 12, v.U)[1],
             JB_p=jb_multi(v.U)[1], ARCH5_p=arch_multi(v.U, 5)[1], max_root=v.max_root()[0],
             roots_equal_to_1=int(np.sum(np.abs(v.max_root() - 1) < 1e-6)), m_minus_r=m - r)
show_table(pd.DataFrame([vdiag]), "t04_diagnostics", "VECM residual diagnostics (p-values) and roots", 3)

ect = np.column_stack([Z.to_numpy(), np.ones(len(Z))]) @ v.beta[:, 0]
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
tt = Z.index.to_timestamp()
ax[0].plot(tt, 100 * Z["d_lKFE"], color="red", lw=.9, label="house prices")
ax[0].plot(tt, 100 * Z["d_lCOST"], color="steelblue", lw=.9, label="construction costs")
ax[0].set_ylabel("% per month"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("Monthly inflation: house prices and construction costs")
ax[1].plot(tt, ect, color="navy", lw=.9); ax[1].axhline(0, color="grey", lw=.6); ax[1].grid(alpha=.3)
ax[1].set_title("Deviation from the long-run relation (error-correction term)")
fig.tight_layout(); save_fig(fig, "fig10_equilibrium_error")

# --- Causality in the VECM ---------------------------------------------------------------------
Xr = v.Xr; xn = v.xn; XtX_inv = np.linalg.pinv(Xr.T @ Xr)
caus = []
for i, e in enumerate(vn):
    b = v.coef[e].to_numpy(); s2 = v.U[:, i] @ v.U[:, i] / v.df
    def wald(names):
        idx = [xn.index(nm) for nm in names]
        W = b[idx] @ np.linalg.solve(s2 * XtX_inv[np.ix_(idx, idx)], b[idx]); q = len(idx)
        return W / q, stats.f.sf(W / q, q, v.df)
    for c in vn:
        if c == e:
            continue
        sr = wald([f"{c}.dl{j}" for j in range(1, K)])
        st = wald([f"{c}.dl{j}" for j in range(1, K)] + [f"ect{j + 1}" for j in range(r)])
        caus.append(dict(cause=c, effect=e, short_run_F=sr[0], short_run_p=sr[1],
                         strong_F=st[0], strong_p=st[1]))
show_table(pd.DataFrame(caus), "t04_causality", "Short-run and strong-form causality in the VECM", 3)
wx = [dict(equation=e, H0="alpha = 0 (weakly exogenous, no long-run feedback)",
           **dict(zip(["LR", "df", "p_value"], jo.alrtest(np.delete(E4, i, axis=1), r))))
      for i, e in enumerate(vn)]
show_table(pd.DataFrame(wx), "t04_weak_exogeneity", "Long-run causality (weak exogeneity tests)", 3)
tyf = VAR(Z, K + 1)
ty = [dict(cause=c, effect=e, **{k: w[k] for k in ("chisq", "df", "p_chisq")})
      for e in vn for c in vn if c != e for w in [wald_lags(tyf, c, e, K)]]
show_table(pd.DataFrame(ty), "t04_toda_yamamoto_Z",
           f"Toda-Yamamoto tests on the I(1) system Z (VAR({K}+1), first {K} lags tested)", 3)
U = v.U; C = np.corrcoef(U.T)
show_table(pd.DataFrame(C, index=vn, columns=vn).reset_index(names="residual"), "t04_resid_corr",
           "Correlations of the VECM residuals", 3)

# --- Orthogonalised impulse responses with bootstrap bands ---------------------------------------
H = IRF_H_VECM
psi = v.psi(H, Z_IRF_ORDER)                                  # (H+1, resp, shock), original order
rng = np.random.default_rng(SEED)
e0 = (U - U.mean(0)) * np.sqrt(len(U) / (len(U) - Xr.shape[1]))
c0 = v.const_det(); Sc = v.season_coef(); Sd = season_dummies(np.asarray(Z.index.month))
draws = np.empty((N_BOOT, H + 1, m, m))
print(f"\nBootstrapping the VECM impulse responses ({N_BOOT} replications) ...")
for bdraw in range(N_BOOT):
    Ys = jo.Y.copy(); es = e0[rng.integers(0, len(e0), len(e0))]
    for t in range(K, len(Ys)):
        val = c0 + Sc @ Sd[t] + es[t - K]
        for l in range(1, K + 1):
            val = val + v.A[l - 1] @ Ys[t - l]
        Ys[t] = val
    vb = Johansen(pd.DataFrame(Ys, index=Z.index, columns=vn), K).vecm(r)
    draws[bdraw] = vb.psi(H, Z_IRF_ORDER)
lo, hi = np.quantile(draws, .025, axis=0), np.quantile(draws, .975, axis=0)
hh = [0, 1, 3, 6, 12, 24, 36]
irf_rows = []
for resp in ["d_lKFE", "d_lCOST"]:
    i = vn.index(resp)
    for sh in Z_IRF_ORDER:
        j = vn.index(sh)
        for h in hh:
            irf_rows.append(dict(response=resp, shock=sh, horizon=h, irf_x100=100 * psi[h, i, j],
                                 lo95=100 * lo[h, i, j], hi95=100 * hi[h, i, j]))
show_table(pd.DataFrame(irf_rows), "t04_irf",
           "VECM orthogonalised impulse responses of the two inflation rates (x100, 95% bootstrap band)", 3)
fig, ax = plt.subplots(m, m, figsize=(7.2, 6.2), sharex=True)
for a_i, resp in enumerate(Z_IRF_ORDER):
    for a_j, sh in enumerate(Z_IRF_ORDER):
        i, j = vn.index(resp), vn.index(sh); sc = 1 if resp == "RATE" else 100
        A_ = ax[a_i, a_j]
        A_.fill_between(range(H + 1), sc * lo[:, i, j], sc * hi[:, i, j], color="lightgrey")
        A_.plot(range(H + 1), sc * psi[:, i, j], color="navy", lw=1); A_.axhline(0, color="red", lw=.5)
        A_.set_title(f"{sh} -> {resp}", fontsize=6); A_.tick_params(labelsize=5)
fig.suptitle("Orthogonalised impulse responses of the VECM (x100; rate in pp), 95% bootstrap bands",
             fontsize=8)
fig.tight_layout(); save_fig(fig, "fig11_vecm_irf")

# --- Long-run impact and FEVD -------------------------------------------------------------------------
Xi = v.long_run_impact(); P = chol_order(v.sigma, vn, Z_IRF_ORDER)
CP = Xi @ P
sc = np.array([1 if x == "RATE" else 100 for x in vn])[:, None]
lr_tab = pd.DataFrame(sc * CP, index=vn, columns=[f"shock_{x}" for x in vn]).loc[Z_IRF_ORDER]
show_table(lr_tab.reset_index(names="response"), "t04_long_run_impact",
           "Long-run impact of the orthogonalised shocks (x100; RATE row in percentage points)", 4)


def fevd(psi_, i, h):
    num = (psi_[:h, i, :] ** 2).sum(0)
    return 100 * num / num.sum()


fe = []
for resp in ["d_lKFE", "d_lCOST"]:
    for h in [1, 3, 6, 12, 24, 36]:
        f = fevd(psi, vn.index(resp), h)
        fe.append(dict(variable=resp, horizon=h, **{f"share_{s}": f[vn.index(s)] for s in Z_IRF_ORDER}))
show_table(pd.DataFrame(fe), "t04_fevd", "VECM forecast-error variance decomposition (%)", 1)

# --- Sensitivity to the ordering (all 24) and generalised IRFs -----------------------------------------
ik, ic = vn.index("d_lKFE"), vn.index("d_lCOST")


def ord_stats(o):
    ps = v.psi(12, list(o)); Bm = chol_order(v.sigma, vn, list(o))
    return dict(impact=100 * ps[0, ik, ic], h12=100 * ps[12, ik, ic], long_run=100 * (Xi @ Bm)[ik, ic],
                fevd12_cost=fevd(ps, ik, 12)[ic], fevd12_own=fevd(ps, ik, 12)[ik])


S = pd.DataFrame([ord_stats(o) for o in permutations(vn)])
base = ord_stats(Z_IRF_ORDER)
labels_ = {"impact": "impact of cost shock on house inflation (x100)",
           "h12": "response after 12 months (x100)", "long_run": "long-run response (x100)",
           "fevd12_cost": "FEVD of house inflation at h = 12: cost shock (%)",
           "fevd12_own": "FEVD of house inflation at h = 12: own shock (%)"}
show_table(pd.DataFrame({"statistic": [labels_[k] for k in S.columns],
                         "chosen_ordering": [base[k] for k in S.columns],
                         "min_24_orderings": S.min().values, "max_24_orderings": S.max().values}),
           "t04_orderings", "Sensitivity to the ordering (all 24 orderings)", 3)
Ph = v.phi(H)
girf = lambda src, resp: np.array([(Ph[h] @ v.sigma[:, vn.index(src)])[vn.index(resp)]
                                   for h in range(H + 1)]) / np.sqrt(v.sigma[vn.index(src), vn.index(src)])
g = [dict(shock=s, response=rp, horizon=h, GIRF_x100=100 * girf(s, rp)[h])
     for s, rp in [("d_lCOST", "d_lKFE"), ("d_lKFE", "d_lCOST"), ("RATE", "d_lKFE"), ("RATE", "d_lCOST")]
     for h in hh]
show_table(pd.DataFrame(g), "t04_girf", "Generalised impulse responses (x100; no ordering needed)", 3)
