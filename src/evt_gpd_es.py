"""Stage 2 & Stage 3: Peaks-Over-Threshold (POT) EVT with GPD, VaR, ES, and Leverage Guardrail.

Implements:
- Mean Excess function e(u) and threshold stability diagnostics
- GPD Maximum Likelihood Estimation with Hessian-based standard errors
- Closed-form conditional VaR_q(Z), ES_q(Z), dynamic VaR_{q,t}, ES_{q,t}
- ES-implied dynamic maximum leverage bound L_{max,t} = kappa / ES_{q,t}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple
import numpy as np
from scipy.optimize import minimize


@dataclass
class GPDFitResult:
    """Fitted Generalized Pareto Distribution parameters and diagnostics."""

    xi: float
    beta: float
    se_xi: float
    se_beta: float
    threshold: float
    threshold_quantile: float
    n_total: int
    n_exceed: int
    loglik: float


def gpd_neg_loglik(params: np.ndarray, exceedances: np.ndarray) -> float:
    """Negative log-likelihood for GPD(xi, beta) on positive exceedances y > 0."""
    xi, log_beta = params
    beta = np.exp(log_beta)
    if beta <= 0.0 or xi <= -0.95 or xi >= 0.99:
        return 1e12

    y = exceedances
    if abs(xi) < 1e-6:
        # Exponential limit: g(y) = (1/beta) * exp(-y/beta)
        n = len(y)
        return float(n * log_beta + np.sum(y) / beta)

    z = 1.0 + xi * y / beta
    if np.any(z <= 1e-12):
        return 1e12

    n = len(y)
    nll = n * log_beta + (1.0 + 1.0 / xi) * np.sum(np.log(z))
    return float(nll)


def fit_pot_gpd(
    losses: np.ndarray,
    threshold_quantile: float = 0.90,
    threshold: float | None = None,
) -> GPDFitResult:
    """Fit GPD via MLE to exceedances y = ell_t - u > 0."""
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    n_total = len(x)
    if n_total < 50:
        raise ValueError(f"Insufficient observations ({n_total}) for POT-GPD estimation.")

    if threshold is None:
        u = float(np.quantile(x, threshold_quantile))
    else:
        u = float(threshold)
        threshold_quantile = float(np.mean(x <= u))

    exceedances = x[x > u] - u
    n_exceed = len(exceedances)
    if n_exceed < 15:
        raise ValueError(
            f"Too few exceedances ({n_exceed}) above threshold u={u:.4f} for reliable GPD fit."
        )

    # Method-of-moments (PWM / Hosking-Wallis) starting point for stability
    m1 = float(np.mean(exceedances))
    s2 = float(np.var(exceedances, ddof=1)) if n_exceed > 1 else m1 ** 2
    xi_init = float(np.clip(0.5 * (1.0 - (m1 ** 2) / max(s2, 1e-12)), -0.3, 0.5))
    beta_init = float(max(0.5 * m1 * (1.0 + (m1 ** 2) / max(s2, 1e-12)), 1e-4))

    init_candidates = [
        np.array([xi_init, np.log(beta_init)]),
        np.array([0.10, np.log(max(m1 * 0.9, 1e-4))]),
        np.array([0.25, np.log(max(m1 * 0.75, 1e-4))]),
    ]

    best_res = None
    for x0 in init_candidates:
        res = minimize(
            gpd_neg_loglik,
            x0=x0,
            args=(exceedances,),
            method="BFGS",
            options={"gtol": 1e-7, "maxiter": 500},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    # Polish with Nelder-Mead if BFGS failed to converge cleanly
    if not best_res.success:
        res_nm = minimize(
            gpd_neg_loglik,
            x0=best_res.x,
            args=(exceedances,),
            method="Nelder-Mead",
            options={"maxiter": 1000},
        )
        if res_nm.fun < best_res.fun:
            best_res = res_nm

    xi_hat = float(best_res.x[0])
    log_beta_hat = float(best_res.x[1])
    beta_hat = float(np.exp(log_beta_hat))
    loglik = float(-best_res.fun)

    # Numerical Hessian in (xi, beta) parameterization for standard errors
    se_xi, se_beta = _estimate_gpd_se(xi_hat, beta_hat, exceedances)

    return GPDFitResult(
        xi=xi_hat,
        beta=beta_hat,
        se_xi=se_xi,
        se_beta=se_beta,
        threshold=u,
        threshold_quantile=float(threshold_quantile),
        n_total=n_total,
        n_exceed=n_exceed,
        loglik=loglik,
    )


def _estimate_gpd_se(xi: float, beta: float, exceedances: np.ndarray) -> Tuple[float, float]:
    """Compute asymptotic standard errors via finite-difference Hessian of NLL(xi, beta)."""
    def nll_direct(theta: np.ndarray) -> float:
        return gpd_neg_loglik(np.array([theta[0], np.log(max(theta[1], 1e-12))]), exceedances)

    theta0 = np.array([xi, beta], dtype=float)
    eps = np.array([1e-4, max(1e-4, 1e-4 * beta)], dtype=float)
    hess = np.zeros((2, 2), dtype=float)
    f0 = nll_direct(theta0)

    for i in range(2):
        e_i = np.zeros(2)
        e_i[i] = eps[i]
        fp = nll_direct(theta0 + e_i)
        fm = nll_direct(theta0 - e_i)
        hess[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)

    e0 = np.array([eps[0], 0.0])
    e1 = np.array([0.0, eps[1]])
    fpp = nll_direct(theta0 + e0 + e1)
    fpm = nll_direct(theta0 + e0 - e1)
    fmp = nll_direct(theta0 - e0 + e1)
    fmm = nll_direct(theta0 - e0 - e1)
    hess[0, 1] = hess[1, 0] = (fpp - fpm - fmp + fmm) / (4.0 * eps[0] * eps[1])

    try:
        cov = np.linalg.inv(hess)
        se_xi = float(np.sqrt(max(cov[0, 0], 0.0)))
        se_beta = float(np.sqrt(max(cov[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        se_xi, se_beta = np.nan, np.nan
    return se_xi, se_beta


def evt_var_es(fit: GPDFitResult, q: float) -> Tuple[float, float]:
    """Closed-form VaR_q(Z) and ES_q(Z) for standardized residuals."""
    if not (0.5 < q < 1.0):
        raise ValueError(f"Confidence level q must lie in (0.5, 1.0), got {q}.")

    u = fit.threshold
    xi = fit.xi
    beta = fit.beta
    tail_ratio = (fit.n_total / fit.n_exceed) * (1.0 - q)

    if abs(xi) < 1e-6:
        var_z = u - beta * np.log(tail_ratio)
        es_z = var_z + beta
    else:
        var_z = u + (beta / xi) * (tail_ratio ** (-xi) - 1.0)
        if xi >= 1.0:
            es_z = np.inf
        else:
            es_z = (var_z + beta - xi * u) / (1.0 - xi)

    return float(var_z), float(es_z)


def conditional_var_es_and_leverage(
    mu_hat: np.ndarray,
    sigma_hat: np.ndarray,
    fit: GPDFitResult,
    q: float = 0.99,
    kappa: float = 0.25,
) -> Dict[str, np.ndarray | float]:
    """Rescale standardized EVT VaR_q(Z), ES_q(Z) to conditional return space and compute L_{max,t}."""
    var_z, es_z = evt_var_es(fit, q=q)
    mu_arr = np.asarray(mu_hat, dtype=float)
    sigma_arr = np.asarray(sigma_hat, dtype=float)

    var_t = -mu_arr + sigma_arr * var_z
    es_t = -mu_arr + sigma_arr * es_z

    # Guard against non-positive conditional ES in extreme benign mean regimes
    es_safe = np.maximum(es_t, 1e-6)
    l_max_t = kappa / es_safe

    return {
        "var_z": var_z,
        "es_z": es_z,
        "var_t": var_t,
        "es_t": es_t,
        "l_max_t": l_max_t,
    }


def mean_excess_diagnostics(
    losses: np.ndarray,
    quantiles: Iterable[float] | None = None,
) -> Dict[str, np.ndarray]:
    """Compute Mean Excess function e(u) and GPD threshold stability across candidate quantiles."""
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    if quantiles is None:
        quantiles = np.linspace(0.75, 0.97, 23)
    quantiles = np.asarray(list(quantiles), dtype=float)

    thresholds = np.quantile(x, quantiles)
    mean_excess = np.empty_like(thresholds)
    me_se = np.empty_like(thresholds)
    xi_est = np.empty_like(thresholds)
    xi_se = np.empty_like(thresholds)
    beta_star = np.empty_like(thresholds)
    n_exc = np.empty_like(thresholds, dtype=int)

    for i, (q_val, u) in enumerate(zip(quantiles, thresholds)):
        exc = x[x > u] - u
        n_exc[i] = len(exc)
        if len(exc) < 15:
            mean_excess[i] = np.nan
            me_se[i] = np.nan
            xi_est[i] = np.nan
            xi_se[i] = np.nan
            beta_star[i] = np.nan
            continue

        mean_excess[i] = float(np.mean(exc))
        me_se[i] = float(np.std(exc, ddof=1) / np.sqrt(len(exc)))
        fit = fit_pot_gpd(x, threshold=float(u))
        xi_est[i] = fit.xi
        xi_se[i] = fit.se_xi
        beta_star[i] = fit.beta - fit.xi * u

    return {
        "quantiles": quantiles,
        "thresholds": thresholds,
        "n_exceed": n_exc,
        "mean_excess": mean_excess,
        "mean_excess_se": me_se,
        "xi": xi_est,
        "xi_se": xi_se,
        "beta_star": beta_star,
    }
