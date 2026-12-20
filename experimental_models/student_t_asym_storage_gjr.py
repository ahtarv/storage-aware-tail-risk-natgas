"""Student-t Asymmetric Storage GJR-GARCH(1,1) model."""

The strongest possible combination:
  - Student-t innovations  (captures fat tails in the innovation distribution)
  - Asymmetric storage     (theta_n for deficits, theta_p for surpluses)
  - GJR leverage effect    (gamma * I_{eps<0})
  - Seasonal Fourier mean  (a1,b1,a2,b2 harmonics in d_t)
  + EVT-GPD tail           (POT-GPD on standardised residuals)

Mean equation (same as StorageGJRGARCH):
    r_t = mu_0 + a1*cos(2pi*d/252) + b1*sin(2pi*d/252)
                + a2*cos(4pi*d/252) + b2*sin(4pi*d/252)
                + phi*r_{t-1} + delta*S_{t-1} + eps_t

Variance equation:
    h_t = omega
          + (alpha + gamma * I_{eps_{t-1}<0}) * eps_{t-1}^2
          + beta * h_{t-1}
          + theta_p * max(0,  S_{t-1})
          + theta_n * max(0, -S_{t-1})

Innovation distribution:
    z_t = eps_t / sqrt(h_t)  ~  t_nu  (standardised Student-t, nu > 2)

Estimation: Student-t QML (exact MLE under t-distributed errors).
Standard errors: Bollerslev-Wooldridge sandwich (robust to non-t true distribution).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, t as t_dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gjr_garch_storage import build_mean_design_matrix

PARAM_NAMES: List[str] = [
    "mu_0", "a_1", "b_1", "a_2", "b_2", "phi", "delta",
    "omega", "alpha", "gamma", "beta", "theta_p", "theta_n", "nu",
]


# ---------------------------------------------------------------------------
# Student-t log-likelihood helpers
# ---------------------------------------------------------------------------

def _log_t_density(z: np.ndarray, nu: float) -> np.ndarray:
    """Log-density of standardised Student-t (mean 0, variance 1) for nu > 2."""
    nu = max(float(nu), 2.01)
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return c - 0.5 * (nu + 1) * np.log(1.0 + z ** 2 / (nu - 2))


def _filter_variance_asym(
    eps: np.ndarray,
    surplus_lag: np.ndarray,
    deficit_lag: np.ndarray,
    omega: float, alpha: float, gamma_: float,
    beta: float, theta_p: float, theta_n: float,
    init_var: float,
) -> np.ndarray:
    n = len(eps)
    eps_l = eps.tolist()
    sur_l = surplus_lag.tolist()
    def_l = deficit_lag.tolist()
    h_l = [0.0] * n
    prev = max(float(init_var), 1e-8)
    h_l[0] = prev
    for t in range(1, n):
        e = eps_l[t - 1]
        ind = 1.0 if e < 0.0 else 0.0
        val = (
            omega
            + (alpha + gamma_ * ind) * e * e
            + beta * prev
            + theta_p * sur_l[t]
            + theta_n * def_l[t]
        )
        if val < 1e-10:
            val = 1e-10
        h_l[t] = val
        prev = val
    h = np.empty(n, dtype=float)
    h[:] = h_l
    return h


def _nll_vec(
    params: np.ndarray,
    r: np.ndarray,
    x_mean: np.ndarray,
    surplus_lag: np.ndarray,
    deficit_lag: np.ndarray,
    init_var: float,
) -> np.ndarray:
    """Per-observation negative log-likelihood under Student-t."""
    psi = params[:7]
    omega, alpha, gamma_, beta, theta_p, theta_n, nu = params[7:]
    mu  = x_mean @ psi
    eps = r - mu
    h   = _filter_variance_asym(eps, surplus_lag, deficit_lag,
                                 omega, alpha, gamma_, beta, theta_p, theta_n, init_var)
    z   = eps / np.sqrt(h)
    # NLL = -log p(z_t) + 0.5*log(h_t)
    return -_log_t_density(z, nu) + 0.5 * np.log(h)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class StudentTAsymResult:
    params: np.ndarray
    param_names: List[str]
    se_robust: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    sigma_hat: np.ndarray
    z: np.ndarray
    ell: np.ndarray          # -z  (standardised loss residuals for GPD)
    loglik: float
    aic: float
    bic: float
    converged: bool
    nu: float
    last_eps: float
    last_sigma2: float


# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------

class StudentTAsymStorageGJR:

    def __init__(self) -> None:
        self.result_: Optional[StudentTAsymResult] = None

    # ------------------------------------------------------------------
    def fit(
        self,
        r: np.ndarray,
        d_t: np.ndarray,
        r_lag: np.ndarray,
        s_lag: np.ndarray,
    ) -> StudentTAsymResult:

        r_arr     = np.asarray(r, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean    = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
        surplus_lag = np.maximum(0.0,  s_lag_arr)
        deficit_lag = np.maximum(0.0, -s_lag_arr)

        psi_ols, _, _, _ = np.linalg.lstsq(x_mean, r_arr, rcond=None)
        eps_ols = r_arr - x_mean @ psi_ols
        var_ols = max(float(np.var(eps_ols, ddof=7)), 1e-6)

        def _unpack(u: np.ndarray) -> np.ndarray:
            p = u.copy()
            p[7] *= var_ols    # omega
            p[11] *= var_ols   # theta_p
            p[12] *= var_ols   # theta_n
            p[13] *= 10.0      # nu
            return p

        def objective(u: np.ndarray) -> float:
            p = _unpack(u)
            omega, alpha, gamma_, beta, theta_p, theta_n, nu = p[7:]
            if omega <= 1e-10 or alpha < 0 or beta < 0 or theta_p < 0 or theta_n < 0:
                return 1e12
            if alpha + gamma_ < 0:
                return 1e12
            if alpha + beta + 0.5 * gamma_ >= 0.999:
                return 1e12
            if nu <= 2.01 or nu > 50:
                return 1e12
            nll = _nll_vec(p, r_arr, x_mean, surplus_lag, deficit_lag, var_ols)
            val = float(np.sum(nll))
            return val if np.isfinite(val) else 1e12

        bounds = [(-1.0, 1.0)] * 7 + [
            (1e-6, 5.0),           # omega / var_ols
            (0.0, 0.50),           # alpha
            (-0.40, 0.50),         # gamma
            (0.0, 0.995),          # beta
            (0.0, 5.0),            # theta_p / var_ols
            (0.0, 5.0),            # theta_n / var_ols
            (0.21, 5.0),           # nu / 10.0
        ]
        constraints = [
            {"type": "ineq", "fun": lambda u: u[8] + u[9]},
            {"type": "ineq", "fun": lambda u: 0.998 - (u[8] + u[10] + 0.5 * u[9])},
        ]

        starts = [
            np.concatenate([psi_ols, [0.05, 0.08,  0.02, 0.85, 0.01, 0.03, 0.60]]),
            np.concatenate([psi_ols, [0.03, 0.10, -0.04, 0.86, 0.02, 0.04, 0.80]]),
            np.concatenate([psi_ols, [0.08, 0.12,  0.05, 0.78, 0.005, 0.05, 0.50]]),
            np.concatenate([psi_ols, [0.04, 0.09,  0.00, 0.87, 0.01, 0.02, 1.00]]),
        ]

        best_res = None
        for u0 in starts:
            res = minimize(
                objective, x0=u0, method="SLSQP",
                bounds=bounds, constraints=constraints,
                options={"maxiter": 400, "ftol": 1e-8},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        p_hat = _unpack(best_res.x)
        psi_hat = p_hat[:7]
        omega, alpha, gamma_, beta, theta_p, theta_n, nu = p_hat[7:]

        mu_hat    = x_mean @ psi_hat
        eps       = r_arr - mu_hat
        h         = _filter_variance_asym(eps, surplus_lag, deficit_lag,
                                          omega, alpha, gamma_, beta, theta_p, theta_n, var_ols)
        sigma_hat = np.sqrt(h)
        z         = eps / sigma_hat
        ell       = -z

        n_obs  = len(r_arr)
        k      = len(p_hat)
        loglik = -float(best_res.fun)
        aic    = 2.0 * k - 2.0 * loglik
        bic    = k * np.log(n_obs) - 2.0 * loglik

        se, t_stats, p_vals = self._robust_se(p_hat, r_arr, x_mean, surplus_lag, deficit_lag, var_ols, n_obs)

        self.result_ = StudentTAsymResult(
            params=p_hat, param_names=list(PARAM_NAMES),
            se_robust=se, t_stats=t_stats, p_values=p_vals,
            sigma_hat=sigma_hat, z=z, ell=ell,
            loglik=loglik, aic=float(aic), bic=float(bic),
            converged=bool(best_res.success),
            nu=float(nu),
            last_eps=float(eps[-1]), last_sigma2=float(h[-1]),
        )
        return self.result_

    # ------------------------------------------------------------------
    def _robust_se(self, p_hat, r_arr, x_mean, surplus_lag, deficit_lag, var_ols, n_obs):
        k = len(p_hat)
        scales = np.ones(k, dtype=float)
        scales[7] = var_ols
        scales[11] = var_ols
        scales[12] = var_ols
        scales[13] = 10.0
        u_hat = p_hat / scales

        eps_step = np.full(k, 1e-4, dtype=float)
        nonneg_idx = {7, 8, 10, 11, 12}

        def _nll_u(u_vec):
            return _nll_vec(u_vec * scales, r_arr, x_mean, surplus_lag, deficit_lag, var_ols)

        f0_vec = _nll_u(u_hat)
        scores = np.zeros((n_obs, k), dtype=float)
        for j in range(k):
            step = np.zeros(k); step[j] = eps_step[j]
            if j in nonneg_idx and (u_hat[j] - eps_step[j]) < 1e-9:
                fp = _nll_u(u_hat + step)
                scores[:, j] = (fp - f0_vec) / eps_step[j]
            else:
                fp = _nll_u(u_hat + step)
                fm = _nll_u(u_hat - step)
                scores[:, j] = (fp - fm) / (2.0 * eps_step[j])

        b_mat = (scores.T @ scores) / n_obs

        def gnll_u(u_vec):
            g = np.zeros(k)
            f_base = float(np.mean(_nll_u(u_vec)))
            for j in range(k):
                st = np.zeros(k); st[j] = eps_step[j]
                if j in nonneg_idx and (u_vec[j] - eps_step[j]) < 1e-9:
                    fp = float(np.mean(_nll_u(u_vec + st)))
                    g[j] = (fp - f_base) / eps_step[j]
                else:
                    fp = float(np.mean(_nll_u(u_vec + st)))
                    fm = float(np.mean(_nll_u(u_vec - st)))
                    g[j] = (fp - fm) / (2.0 * eps_step[j])
            return g

        a_mat = np.zeros((k, k))
        h_step = eps_step * 2.0
        g0_u = gnll_u(u_hat)
        for j in range(k):
            st = np.zeros(k); st[j] = h_step[j]
            if j in nonneg_idx and (u_hat[j] - h_step[j]) < 1e-9:
                gp = gnll_u(u_hat + st)
                a_mat[:, j] = (gp - g0_u) / h_step[j]
            else:
                gp = gnll_u(u_hat + st)
                gm = gnll_u(u_hat - st)
                a_mat[:, j] = (gp - gm) / (2.0 * h_step[j])
        a_mat = 0.5 * (a_mat + a_mat.T)
        try:
            a_inv = np.linalg.pinv(a_mat, rcond=1e-8)
            cov_u = (a_inv @ b_mat @ a_inv) / n_obs
            se = scales * np.sqrt(np.maximum(np.diag(cov_u), 0.0))
        except Exception:
            se = np.full(k, np.nan)

        with np.errstate(divide="ignore", invalid="ignore"):
            t_stats = np.where(se > 0, p_hat / se, np.nan)
            p_vals  = 2.0 * (1.0 - norm.cdf(np.abs(t_stats)))
        return se, t_stats, p_vals

    # ------------------------------------------------------------------
    def filter_series(
        self,
        r: np.ndarray,
        d_t: np.ndarray,
        r_lag: np.ndarray,
        s_lag: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.result_ is None:
            raise RuntimeError("Must call fit() first.")
        p = self.result_.params
        psi = p[:7]
        omega, alpha, gamma_, beta, theta_p, theta_n, nu = p[7:]

        r_arr     = np.asarray(r, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean    = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
        surplus_lag = np.maximum(0.0,  s_lag_arr)
        deficit_lag = np.maximum(0.0, -s_lag_arr)

        mu_hat = x_mean @ psi
        eps    = r_arr - mu_hat

        n = len(r_arr)
        h = np.empty(n, dtype=float)
        e_prev  = self.result_.last_eps
        s2_prev = self.result_.last_sigma2

        for t in range(n):
            ind = 1.0 if e_prev < 0.0 else 0.0
            val = (
                omega + (alpha + gamma_ * ind) * e_prev ** 2
                + beta * s2_prev
                + theta_p * float(surplus_lag[t])
                + theta_n * float(deficit_lag[t])
            )
            val = max(val, 1e-10)
            h[t] = val
            e_prev  = float(eps[t])
            s2_prev = val

        sigma_hat = np.sqrt(h)
        z = eps / sigma_hat
        return mu_hat, sigma_hat, eps, z

    # ------------------------------------------------------------------
    def var_es_student_t(self, mu_arr: np.ndarray, sigma_arr: np.ndarray, q: float):
        """Closed-form conditional VaR and ES under unit-variance Student-t with fitted nu."""
        nu = self.result_.nu
        alpha = 1.0 - q
        scale = np.sqrt((nu - 2.0) / nu)
        t_q = float(t_dist.ppf(q, df=nu))
        var_z = float(scale * t_q)
        f_var = float(t_dist.pdf(t_q, df=nu))
        es_z = float(scale * (f_var / alpha) * (nu + t_q ** 2) / (nu - 1.0))

        mu  = np.asarray(mu_arr,  dtype=float)
        sig = np.asarray(sigma_arr, dtype=float)
        var_t = -mu + sig * var_z
        es_t  = -mu + sig * es_z
        return var_t, es_t
