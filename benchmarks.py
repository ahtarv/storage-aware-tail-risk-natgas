"""Benchmark risk models for natural gas tail risk comparison.

Implements:
1. Historical Simulation (HS-250): rolling 250-day empirical VaR & ES
2. Normal-GARCH(1,1): AR(1)-GARCH(1,1) with Gaussian innovations
3. Student-t GJR-GARCH(1,1): AR(1)-GJR-GARCH(1,1) with standardized Student-t_nu innovations
4. Plain GARCH-EVT: Standard AR(1)-GARCH(1,1) filtered residuals + POT-GPD (no seasonal/storage terms)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, t as student_t

from src.evt_gpd_es import GPDFitResult, conditional_var_es_and_leverage, fit_pot_gpd


@dataclass
class PlainGARCHResult:
    """Fitted standard GARCH(1,1) or GJR-GARCH(1,1) (Gaussian or Student-t)."""

    params: np.ndarray
    mu_hat: np.ndarray
    sigma_hat: np.ndarray
    eps: np.ndarray
    z: np.ndarray
    ell: np.ndarray
    nu: Optional[float]
    loglik: float
    converged: bool
    last_eps: float
    last_sigma2: float
    gjr: bool


def _filter_plain_garch(
    eps: np.ndarray,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    init_var: float,
) -> np.ndarray:
    n = len(eps)
    eps_list = eps.tolist()
    s2_list = [0.0] * n
    prev_s2 = max(float(init_var), 1e-8)
    s2_list[0] = prev_s2
    for t in range(1, n):
        e_prev = eps_list[t - 1]
        ind = 1.0 if (gamma != 0.0 and e_prev < 0.0) else 0.0
        val = omega + (alpha + gamma * ind) * (e_prev * e_prev) + beta * prev_s2
        if val < 1e-10:
            val = 1e-10
        s2_list[t] = val
        prev_s2 = val
    sigma2 = np.empty(n, dtype=float)
    sigma2[:] = s2_list
    return sigma2


def fit_normal_garch(r: np.ndarray, r_lag: np.ndarray) -> PlainGARCHResult:
    """Fit AR(1)-GARCH(1,1) with Gaussian innovations."""
    r_arr = np.asarray(r, dtype=float)
    r_lag_arr = np.asarray(r_lag, dtype=float)
    x_mean = np.column_stack([np.ones_like(r_arr), r_lag_arr])

    psi_ols, _, _, _ = np.linalg.lstsq(x_mean, r_arr, rcond=None)
    var_ols = max(float(np.var(r_arr - x_mean @ psi_ols, ddof=2)), 1e-6)

    def nll(p: np.ndarray) -> float:
        mu0, phi, omega, alpha, beta = p
        if omega <= 1e-10 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.999:
            return 1e12
        eps = r_arr - (mu0 + phi * r_lag_arr)
        s2 = _filter_plain_garch(eps, omega, alpha, 0.0, beta, var_ols)
        val = 0.5 * float(np.sum(np.log(2.0 * np.pi) + np.log(s2) + (eps ** 2) / s2))
        return val if np.isfinite(val) else 1e12

    bounds = [(-1.0, 1.0), (-0.95, 0.95), (1e-9, var_ols * 5.0), (0.0, 0.5), (0.0, 0.995)]
    constraints = [{"type": "ineq", "fun": lambda p: 0.998 - (p[3] + p[4])}]
    starts = [
        np.array([psi_ols[0], psi_ols[1], 0.05 * var_ols, 0.09, 0.86]),
        np.array([psi_ols[0], psi_ols[1], 0.08 * var_ols, 0.12, 0.80]),
    ]

    best = None
    for x0 in starts:
        res = minimize(nll, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 300})
        if best is None or res.fun < best.fun:
            best = res

    mu0, phi, omega, alpha, beta = best.x
    mu_hat = mu0 + phi * r_lag_arr
    eps = r_arr - mu_hat
    s2 = _filter_plain_garch(eps, omega, alpha, 0.0, beta, var_ols)
    sigma_hat = np.sqrt(s2)
    z = eps / sigma_hat

    return PlainGARCHResult(
        params=best.x.copy(),
        mu_hat=mu_hat,
        sigma_hat=sigma_hat,
        eps=eps,
        z=z,
        ell=-z,
        nu=None,
        loglik=-float(best.fun),
        converged=bool(best.success),
        last_eps=float(eps[-1]),
        last_sigma2=float(s2[-1]),
        gjr=False,
    )


def fit_student_t_gjr_garch(r: np.ndarray, r_lag: np.ndarray) -> PlainGARCHResult:
    """Fit AR(1)-GJR-GARCH(1,1) with standardized unit-variance Student-t_nu innovations."""
    r_arr = np.asarray(r, dtype=float)
    r_lag_arr = np.asarray(r_lag, dtype=float)
    x_mean = np.column_stack([np.ones_like(r_arr), r_lag_arr])

    psi_ols, _, _, _ = np.linalg.lstsq(x_mean, r_arr, rcond=None)
    var_ols = max(float(np.var(r_arr - x_mean @ psi_ols, ddof=2)), 1e-6)

    def nll(p: np.ndarray) -> float:
        mu0, phi, omega, alpha, gamma, beta, nu = p
        if omega <= 1e-10 or alpha < 0.0 or beta < 0.0 or alpha + gamma < 0.0:
            return 1e12
        if alpha + beta + 0.5 * gamma >= 0.999 or nu <= 2.1:
            return 1e12

        eps = r_arr - (mu0 + phi * r_lag_arr)
        s2 = _filter_plain_garch(eps, omega, alpha, gamma, beta, var_ols)
        z2 = (eps ** 2) / s2

        c_t = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
        ll_vec = c_t - 0.5 * np.log(s2) - 0.5 * (nu + 1.0) * np.log(1.0 + z2 / (nu - 2.0))
        val = -float(np.sum(ll_vec))
        return val if np.isfinite(val) else 1e12

    bounds = [
        (-1.0, 1.0),
        (-0.95, 0.95),
        (1e-9, var_ols * 5.0),
        (0.0, 0.5),
        (-0.4, 0.5),
        (0.0, 0.995),
        (2.2, 60.0),
    ]
    constraints = [
        {"type": "ineq", "fun": lambda p: p[3] + p[4]},
        {"type": "ineq", "fun": lambda p: 0.998 - (p[3] + p[5] + 0.5 * p[4])},
    ]
    starts = [
        np.array([psi_ols[0], psi_ols[1], 0.05 * var_ols, 0.08, 0.02, 0.86, 6.0]),
        np.array([psi_ols[0], psi_ols[1], 0.04 * var_ols, 0.10, -0.04, 0.87, 5.0]),
    ]

    best = None
    for x0 in starts:
        res = minimize(nll, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 350})
        if best is None or res.fun < best.fun:
            best = res

    mu0, phi, omega, alpha, gamma, beta, nu = best.x
    mu_hat = mu0 + phi * r_lag_arr
    eps = r_arr - mu_hat
    s2 = _filter_plain_garch(eps, omega, alpha, gamma, beta, var_ols)
    sigma_hat = np.sqrt(s2)
    z = eps / sigma_hat

    return PlainGARCHResult(
        params=best.x.copy(),
        mu_hat=mu_hat,
        sigma_hat=sigma_hat,
        eps=eps,
        z=z,
        ell=-z,
        nu=float(nu),
        loglik=-float(best.fun),
        converged=bool(best.success),
        last_eps=float(eps[-1]),
        last_sigma2=float(s2[-1]),
        gjr=True,
    )


def filter_plain_garch_series(
    fit: PlainGARCHResult,
    r: np.ndarray,
    r_lag: np.ndarray,
    prev_eps: Optional[float] = None,
    prev_sigma2: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter out-of-sample return series using fitted Normal-GARCH or Student-t GJR-GARCH."""
    r_arr = np.asarray(r, dtype=float)
    r_lag_arr = np.asarray(r_lag, dtype=float)

    if fit.gjr:
        mu0, phi, omega, alpha, gamma, beta, _ = fit.params
    else:
        mu0, phi, omega, alpha, beta = fit.params
        gamma = 0.0

    mu_hat = mu0 + phi * r_lag_arr
    eps = r_arr - mu_hat
    n = len(r_arr)

    e_prev = fit.last_eps if prev_eps is None else float(prev_eps)
    s2_prev = fit.last_sigma2 if prev_sigma2 is None else float(prev_sigma2)

    eps_list = eps.tolist()
    s2_list = [0.0] * n
    for t in range(n):
        ind = 1.0 if (gamma != 0.0 and e_prev < 0.0) else 0.0
        val = omega + (alpha + gamma * ind) * (e_prev * e_prev) + beta * s2_prev
        if val < 1e-10:
            val = 1e-10
        s2_list[t] = val
        e_prev = eps_list[t]
        s2_prev = val

    sigma2 = np.empty(n, dtype=float)
    sigma2[:] = s2_list
    sigma_hat = np.sqrt(sigma2)
    z = eps / sigma_hat
    return mu_hat, sigma_hat, eps, z


def normal_var_es(mu_hat: np.ndarray, sigma_hat: np.ndarray, q: float) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form Normal VaR and ES for loss L_t = -r_t."""
    z_q = float(norm.ppf(q))
    es_z = float(norm.pdf(z_q) / (1.0 - q))
    var_t = -np.asarray(mu_hat, dtype=float) + np.asarray(sigma_hat, dtype=float) * z_q
    es_t = -np.asarray(mu_hat, dtype=float) + np.asarray(sigma_hat, dtype=float) * es_z
    return var_t, es_t


def student_t_var_es(
    mu_hat: np.ndarray, sigma_hat: np.ndarray, nu: float, q: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form unit-variance Student-t_nu VaR and ES for loss L_t = -r_t."""
    scale = np.sqrt((nu - 2.0) / nu)
    t_q = float(student_t.ppf(q, df=nu))
    var_z = float(scale * t_q)
    es_t_std = float(student_t.pdf(t_q, df=nu) / (1.0 - q) * ((nu + t_q ** 2) / (nu - 1.0)))
    es_z = float(scale * es_t_std)
    var_t = -np.asarray(mu_hat, dtype=float) + np.asarray(sigma_hat, dtype=float) * var_z
    es_t = -np.asarray(mu_hat, dtype=float) + np.asarray(sigma_hat, dtype=float) * es_z
    return var_t, es_t


def rolling_historical_simulation(
    losses: np.ndarray,
    window: int = 250,
    q: float = 0.99,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling Historical Simulation (HS-W) VaR and ES using strictly lagged [t-window, t-1]."""
    l_arr = np.asarray(losses, dtype=float)
    n = len(l_arr)
    var_arr = np.full(n, np.nan, dtype=float)
    es_arr = np.full(n, np.nan, dtype=float)

    for t in range(window, n):
        hist = l_arr[t - window : t]
        v = float(np.quantile(hist, q))
        tail = hist[hist >= v]
        es_val = float(np.mean(tail)) if len(tail) > 0 else v
        var_arr[t] = v
        es_arr[t] = es_val

    return var_arr, es_arr


def plain_garch_evt_var_es(
    mu_hat: np.ndarray,
    sigma_hat: np.ndarray,
    gpd_fit: GPDFitResult,
    q: float,
    kappa: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Plain GARCH-EVT conditional VaR, ES, and leverage bound."""
    res = conditional_var_es_and_leverage(mu_hat, sigma_hat, gpd_fit, q=q, kappa=kappa)
    return res["var_t"], res["es_t"], res["l_max_t"]  # type: ignore[return-value]
