"""Student-t Asymmetric Storage GJR-GARCH(1,1) — DumbShit experiment.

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
    h = np.empty(n, dtype=float)
    prev = max(float(init_var), 1e-8)
    h[0] = prev
    for t in range(1, n):
        e = float(eps[t - 1])
        ind = 1.0 if e < 0.0 else 0.0
        val = (
            omega
            + (alpha + gamma_ * ind) * e * e
            + beta * prev
            + theta_p * float(surplus_lag[t])
            + theta_n * float(deficit_lag[t])
        )
        val = max(val, 1e-10)
        h[t] = val
        prev = val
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

        def objective(p: np.ndarray) -> float:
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
            (1e-9, var_ols * 5),   # omega
            (0.0, 0.50),           # alpha
            (-0.40, 0.50),         # gamma
            (0.0, 0.995),          # beta
            (0.0, var_ols * 5),    # theta_p
            (0.0, var_ols * 5),    # theta_n
            (2.1, 50.0),           # nu
        ]
        constraints = [
            {"type": "ineq", "fun": lambda p: p[8] + p[9]},
            {"type": "ineq", "fun": lambda p: 0.998 - (p[8] + p[10] + 0.5 * p[9])},
        ]

        starts = [
            np.concatenate([psi_ols, [0.05*var_ols, 0.08,  0.02, 0.85, 0.01*var_ols, 0.03*var_ols, 6.0]]),
            np.concatenate([psi_ols, [0.03*var_ols, 0.10, -0.04, 0.86, 0.02*var_ols, 0.04*var_ols, 8.0]]),
            np.concatenate([psi_ols, [0.08*var_ols, 0.12,  0.05, 0.78, 0.005*var_ols,0.05*var_ols, 5.0]]),
            np.concatenate([psi_ols, [0.04*var_ols, 0.09,  0.00, 0.87, 0.01*var_ols, 0.02*var_ols, 10.0]]),
        ]

        best_res = None
        for x0 in starts:
            res = minimize(
                objective, x0=x0, method="SLSQP",
                bounds=bounds, constraints=constraints,
                options={"maxiter": 600, "ftol": 1e-9},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        p_hat = best_res.x.copy()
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
        k        = len(p_hat)
        eps_step = np.maximum(1e-5, 1e-4 * np.abs(p_hat))
        scores   = np.zeros((n_obs, k), dtype=float)
        for j in range(k):
            step = np.zeros(k); step[j] = eps_step[j]
            fp = _nll_vec(p_hat + step, r_arr, x_mean, surplus_lag, deficit_lag, var_ols)
            fm = _nll_vec(p_hat - step, r_arr, x_mean, surplus_lag, deficit_lag, var_ols)
            scores[:, j] = (fp - fm) / (2 * eps_step[j])

        b_mat = (scores.T @ scores) / n_obs

        def gnll(theta):
            g = np.zeros(k)
            for j in range(k):
                st = np.zeros(k); st[j] = eps_step[j]
                fp = np.mean(_nll_vec(theta + st, r_arr, x_mean, surplus_lag, deficit_lag, var_ols))
                fm = np.mean(_nll_vec(theta - st, r_arr, x_mean, surplus_lag, deficit_lag, var_ols))
                g[j] = (fp - fm) / (2 * eps_step[j])
            return g

        a_mat = np.zeros((k, k))
        h_step = eps_step * 2
        for j in range(k):
            st = np.zeros(k); st[j] = h_step[j]
            a_mat[:, j] = (gnll(p_hat + st) - gnll(p_hat - st)) / (2 * h_step[j])
        a_mat = 0.5 * (a_mat + a_mat.T)
        try:
            cov = np.linalg.pinv(a_mat, rcond=1e-8) @ b_mat @ np.linalg.pinv(a_mat, rcond=1e-8) / n_obs
            se  = np.sqrt(np.maximum(np.diag(cov), 0.0))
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
        """Closed-form conditional VaR and ES under Student-t with fitted nu."""
        nu = self.result_.nu
        alpha = 1.0 - q
        # VaR of standardised t at level q
        var_z = float(t_dist.ppf(q, df=nu))
        # ES of standardised t: E[Z | Z > var_z]
        # = (f_t(var_z) / alpha) * (nu + var_z^2) / (nu - 1)
        f_var = float(t_dist.pdf(var_z, df=nu))
        es_z  = (f_var / alpha) * (nu + var_z ** 2) / (nu - 1)

        mu  = np.asarray(mu_arr,  dtype=float)
        sig = np.asarray(sigma_arr, dtype=float)
        var_t = -mu + sig * var_z
        es_t  = -mu + sig * es_z
        return var_t, es_t
