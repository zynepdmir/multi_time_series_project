"""Johansen cointegration analysis and the VECM (Lecture 5), as urca::ca.jo,
cajorls, blrtest, alrtest, lttest and vars::vec2var.

Case 2 ('const'): constant restricted to the cointegrating space (no linear trend in
the data). Case 3 ('none'): unrestricted constant. Transitory specification:
  dY_t = Pi Y_{t-1} + Gamma_1 dY_{t-1} + ... + Gamma_{K-1} dY_{t-K+1} + seasonal + e_t
Centred seasonal dummies enter unrestricted."""
import numpy as np
import pandas as pd
from scipy import linalg, stats

from .var import season_dummies, ma_from_A, chol_order

# Critical values (Osterwald-Lenum 1992), as in urca, by p - r = 1..4: (10%, 5%, 1%)
CV = {("const", "trace"): [(7.52, 9.24, 12.97), (17.85, 19.96, 24.60), (32.00, 34.91, 41.07),
                           (49.65, 53.12, 60.16)],
      ("const", "eigen"): [(7.52, 9.24, 12.97), (13.75, 15.67, 20.20), (19.77, 22.00, 26.81),
                           (25.56, 28.14, 33.24)],
      ("none", "trace"): [(6.50, 8.18, 11.65), (15.66, 17.95, 23.52), (28.71, 31.52, 37.22),
                          (45.23, 48.28, 55.43)],
      ("none", "eigen"): [(6.50, 8.18, 11.65), (12.91, 14.90, 19.19), (18.90, 21.07, 25.75),
                          (24.78, 27.14, 32.14)]}


class Johansen:
    def __init__(self, Zdf, K, ecdet="const", season=True, dumvar=None):
        self.names = list(Zdf.columns)
        self.index = Zdf.index
        Y = np.asarray(Zdf, float); T, m = Y.shape
        self.Y, self.m, self.K, self.ecdet, self.season = Y, m, K, ecdet, season
        dY = np.diff(Y, axis=0)                                   # dY[t-1] = Y[t] - Y[t-1]
        rows = np.arange(K, T)                                    # t = K..T-1 (0-based)
        self.T = len(rows)
        Z0 = dY[rows - 1]
        Z1 = Y[rows - 1]
        if ecdet == "const":
            Z1 = np.column_stack([Z1, np.ones(self.T)])
        Z2 = [dY[rows - 1 - j] for j in range(1, K)]
        z2names = [f"{v}.dl{j}" for j in range(1, K) for v in self.names]
        if ecdet == "none":
            Z2.append(np.ones((self.T, 1))); z2names.append("constant")
        mon = np.asarray(Zdf.index.month)[rows]
        if season:
            Z2.append(season_dummies(mon)); z2names += [f"sd{j}" for j in range(1, 12)]
        if dumvar is not None:
            D = np.asarray(dumvar, float).reshape(T, -1)[rows]
            Z2.append(D); z2names += [f"dum{j + 1}" for j in range(D.shape[1])]
        Z2 = np.column_stack(Z2) if Z2 else np.zeros((self.T, 0))
        self.Z0, self.Z1, self.Z2, self.z2names, self.mon = Z0, Z1, Z2, z2names, mon
        if Z2.shape[1]:
            P = Z2 @ np.linalg.pinv(Z2)
            R0, R1 = Z0 - P @ Z0, Z1 - P @ Z1
        else:
            R0, R1 = Z0, Z1
        self.R0, self.R1 = R0, R1
        T_ = self.T
        self.S00, self.S11, self.S01 = R0.T @ R0 / T_, R1.T @ R1 / T_, R0.T @ R1 / T_
        self.lam, self.V = _eig(self.S00, self.S01, self.S11)
        self.z1names = [f"{v}.l1" for v in self.names] + (["constant"] if ecdet == "const" else [])

    # --- rank tests -----------------------------------------------------------
    def table(self):
        m, T = self.m, self.T
        ra = (T - m * self.K) / T                               # Reinsel-Ahn factor
        lam = self.lam[:m]
        tr = [-T * np.sum(np.log(1 - lam[r:])) for r in range(m)]
        me = [-T * np.log(1 - lam[r]) for r in range(m)]
        cvt = CV[(self.ecdet, "trace")]; cve = CV[(self.ecdet, "eigen")]
        return pd.DataFrame({"H0": [f"r <= {r}" for r in range(m)],
                             "eigenvalue": lam, "trace": tr, "trace_RA": np.array(tr) * ra,
                             "trace_cv5": [cvt[m - r - 1][1] for r in range(m)],
                             "maxeig": me, "maxeig_RA": np.array(me) * ra,
                             "maxeig_cv5": [cve[m - r - 1][1] for r in range(m)]})

    def rank(self, use="trace"):
        t = self.table()
        stat, cv = (t.trace_RA, t.trace_cv5) if use == "trace" else (t.maxeig_RA, t.maxeig_cv5)
        return seq_rank(stat.to_numpy(), cv.to_numpy())

    # --- VECM estimates (as cajorls) ------------------------------------------
    def vecm(self, r):
        beta = self.V[:, :r] @ np.linalg.inv(self.V[:r, :r])    # normalised: identity block
        ect = self.Z1 @ beta
        Xr = np.column_stack([ect, self.Z2])
        xn = [f"ect{j + 1}" for j in range(r)] + self.z2names
        XtX_inv = np.linalg.pinv(Xr.T @ Xr)
        Bc = XtX_inv @ Xr.T @ self.Z0                            # (r + z2) x m
        U = self.Z0 - Xr @ Bc
        df = self.T - Xr.shape[1]
        s2 = (U ** 2).sum(0) / df
        se = np.sqrt(np.outer(np.diag(XtX_inv), s2))
        return VECMFit(self, r, beta, Bc, se, U, Xr, xn, df)

    # --- LR tests of restrictions -----------------------------------------------
    def blrtest(self, H, r):
        """H0: beta = H phi (H: rows = levels terms incl. constant)."""
        H = np.asarray(H, float)
        lam_r, _ = _eig(self.S00, self.S01 @ H, H.T @ self.S11 @ H)
        LR = self.T * np.sum(np.log((1 - lam_r[:r]) / (1 - self.lam[:r])))
        df = r * (H.shape[0] - H.shape[1])
        return LR, df, stats.chi2.sf(LR, df)

    def alrtest(self, A, r):
        """H0: alpha = A psi (A: m x s)."""
        A = np.asarray(A, float); m = self.m
        Bp = linalg.null_space(A.T)                               # orthogonal complement
        S00, S01, S11 = self.S00, self.S01, self.S11
        if Bp.shape[1]:
            Sbb_inv = np.linalg.inv(Bp.T @ S00 @ Bp)
            Saa = A.T @ S00 @ A - A.T @ S00 @ Bp @ Sbb_inv @ Bp.T @ S00 @ A
            Sa1 = A.T @ S01 - A.T @ S00 @ Bp @ Sbb_inv @ Bp.T @ S01
            S11b = S11 - S01.T @ Bp @ Sbb_inv @ Bp.T @ S01
        else:
            Saa, Sa1, S11b = A.T @ S00 @ A, A.T @ S01, S11
        lam_r, _ = _eig(Saa, Sa1, S11b)
        LR = self.T * np.sum(np.log((1 - lam_r[:r]) / (1 - self.lam[:r])))
        df = r * (m - A.shape[1])
        return LR, df, stats.chi2.sf(LR, df)


def lttest(Zdf, K, r, season=True):
    """LR test of case 2 (no linear trend) against case 3 (as urca::lttest)."""
    j2 = Johansen(Zdf, K, "const", season); j3 = Johansen(Zdf, K, "none", season)
    m = j2.m
    LR = -j2.T * np.sum(np.log((1 - j2.lam[r:m]) / (1 - j3.lam[r:m])))
    df = m - r
    return LR, df, stats.chi2.sf(LR, df)


def _eig(S00, S01, S11):
    """Solve |lambda S11 - S10 S00^-1 S01| = 0; eigenvalues descending, vectors V'S11V = I."""
    M = S01.T @ np.linalg.solve(S00, S01)
    M = (M + M.T) / 2
    lam, V = linalg.eigh(M, (S11 + S11.T) / 2)
    o = np.argsort(lam)[::-1]
    return np.clip(lam[o], 0, 1 - 1e-12), V[:, o]


def seq_rank(stat, cv):
    rej = np.asarray(stat) > np.asarray(cv)
    if not rej[0]:
        return 0
    r = int(np.argmin(np.append(rej, False)))                # first non-rejection
    return min(r, len(stat) - 1)                                # r = m: stationary system


class VECMFit:
    def __init__(self, jo, r, beta, Bc, se, U, Xr, xn, df):
        self.jo, self.r, self.beta, self.U, self.Xr, self.xn, self.df = jo, r, beta, U, Xr, xn, df
        self.coef = pd.DataFrame(Bc, index=xn, columns=jo.names)
        self.se = pd.DataFrame(se, index=xn, columns=jo.names)
        self.alpha = Bc[:r].T                                     # m x r
        m, K = jo.m, jo.K
        self.Gamma = [Bc[r + (j - 1) * m: r + j * m].T for j in range(1, K)]
        self.Pi = self.alpha @ beta[:m].T
        # levels VAR (vec2var)
        A = []
        G = self.Gamma
        if K == 1:
            A = [np.eye(m) + self.Pi]
        else:
            A.append(np.eye(m) + self.Pi + G[0])
            for j in range(2, K):
                A.append(G[j - 1] - G[j - 2])
            A.append(-G[K - 2])
        self.A = A
        self.n = jo.T
        self.sigma = U.T @ U / jo.T                               # as vec2var
        self.names = jo.names

    def tvalues(self):
        return self.coef / self.se

    def const_det(self):
        """Constant term of the levels representation (restricted constant)."""
        if self.jo.ecdet == "const":
            return self.alpha @ self.beta[self.jo.m:].ravel()
        return self.coef.loc["constant"].to_numpy()

    def season_coef(self):
        rows = [f"sd{j}" for j in range(1, 12)]
        return self.coef.loc[rows].to_numpy().T if self.jo.season else None

    def phi(self, H):
        return ma_from_A(self.A, H)

    def psi(self, H, order=None):
        P = chol_order(self.sigma, self.names, order)
        return np.einsum("hij,jk->hik", self.phi(H), P)

    def max_root(self):
        K, m = len(self.A), self.jo.m
        top = np.column_stack(self.A)
        C = top if K == 1 else np.vstack([top, np.column_stack([np.eye(m * (K - 1)),
                                                                np.zeros((m * (K - 1), m))])])
        return np.sort(np.abs(np.linalg.eigvals(C)))[::-1]

    def predict(self, H):
        """Forecast the levels of the system for h = 1..H."""
        jo = self.jo
        c0 = self.const_det(); Sc = self.season_coef()
        fut = pd.period_range(jo.index[-1] + 1, periods=H, freq="M")
        Sd = season_dummies(np.asarray(fut.month)) if jo.season else None
        hist = list(jo.Y[-len(self.A):])
        out = np.zeros((H, jo.m))
        for h in range(H):
            v = c0.copy()
            if Sd is not None:
                v = v + Sc @ Sd[h]
            for l in range(1, len(self.A) + 1):
                v = v + self.A[l - 1] @ hist[-l]
            out[h] = v; hist.append(v)
        return pd.DataFrame(out, columns=jo.names)

    def long_run_impact(self):
        """Xi = beta_perp (alpha_perp' Gamma beta_perp)^-1 alpha_perp' (Granger representation)."""
        m = self.jo.m
        b = self.beta[:m]; a = self.alpha
        bp = linalg.null_space(b.T); ap = linalg.null_space(a.T)
        Gam = np.eye(m) - sum(self.Gamma) if self.Gamma else np.eye(m)
        return bp @ np.linalg.inv(ap.T @ Gam @ bp) @ ap.T
