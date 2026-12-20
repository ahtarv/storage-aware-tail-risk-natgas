"""Stage 1: Seasonal & Storage-Aware GJR-GARCH(1,1) Filter via Gaussian QML.

Mean equation:
    r_t = mu_0 + sum_{m=1}^2 [a_m cos(2*pi*m*d_t/252) + b_m sin(2*pi*m*d_t/252)]
          + phi * r_{t-1} + delta * S_{t-1} + eps_t

Variance equation:
    sigma_t^2 = omega + (alpha + gamma * I_{eps_{t-1} < 0}) * eps_{t-1}^2
                + beta * sigma_{t-1}^2 + theta * max(0, -S_{t-1})

Estimates parameters via Quasi-Maximum Likelihood (QML) and computes
Bollerslev-Wooldridge (1992) heteroskedasticity-consistent sandwich standard errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


PARAM_NAMES: List[str] = [
    "mu_0",
    "a_1",
    "b_1",
    "a_2",
    "b_2",
    "phi",
    "delta",
    "omega",
    "alpha",
    "gamma",
    "beta",
    "theta",
]


@dataclass
class StorageGJRGARCHResult:
    """Container for fitted Seasonal & Storage-Aware GJR-GARCH(1,1) model."""

    params: np.ndarray
    param_names: List[str]
    se_robust: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    mu_hat: np.ndarray
    sigma_hat: np.ndarray
    eps: np.ndarray
    z: np.ndarray
    ell: np.ndarray
    loglik: float
    aic: float
    bic: float
    converged: bool
    last_eps: float
    last_sigma2: float

    def summary_dict(self) -> Dict[str, Dict[str, float]]:
        """Return parameter estimates, robust SEs, t-stats, and p-values."""
        out: Dict[str, Dict[str, float]] = {}
        for i, name in enumerate(self.param_names):
            out[name] = {
                "estimate": float(self.params[i]),
                "robust_se": float(self.se_robust[i]),
                "t_stat": float(self.t_stats[i]),
                "p_val": float(self.p_values[i]),
            }
        return out


def build_mean_design_matrix(
    d_t: np.ndarray,
    r_lag: np.ndarray,
    s_lag: np.ndarray,
) -> np.ndarray:
    """Construct the 7-column mean equation design matrix [1, cos1, sin1, cos2, sin2, r_{t-1}, S_{t-1}]."""
    d_arr = np.asarray(d_t, dtype=float)
    angle1 = 2.0 * np.pi * d_arr / 252.0
    angle2 = 4.0 * np.pi * d_arr / 252.0
    return np.column_stack(
        [
            np.ones_like(d_arr),
            np.cos(angle1),
            np.sin(angle1),
            np.cos(angle2),
            np.sin(angle2),
            np.asarray(r_lag, dtype=float),
            np.asarray(s_lag, dtype=float),
        ]
    )


def _filter_variance(
    eps: np.ndarray,
    deficit_lag: np.ndarray,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    theta: float,
    init_var: float,
) -> np.ndarray:
    """Fast scalar recursion for conditional variance sigma_t^2."""
    n = len(eps)
    sigma2 = np.empty(n, dtype=float)
    eps_list = eps.tolist()
    def_list = deficit_lag.tolist()
    s2_list = [0.0] * n

    prev_s2 = max(float(init_var), 1e-8)
    s2_list[0] = prev_s2
    for t in range(1, n):
        e_prev = eps_list[t - 1]
        ind = 1.0 if e_prev < 0.0 else 0.0
        val = (
            omega
            + (alpha + gamma * ind) * (e_prev * e_prev)
            + beta * prev_s2
            + theta * def_list[t]
        )
        if val < 1e-10:
            val = 1e-10
        s2_list[t] = val
        prev_s2 = val

    sigma2[:] = s2_list
    return sigma2


def _gaussian_qml_loss_vec(
    params: np.ndarray,
    r: np.ndarray,
    x_mean: np.ndarray,
    deficit_lag: np.ndarray,
    init_var: float,
) -> np.ndarray:
    """Per-observation Gaussian negative log-likelihood contributions (up to constant)."""
    psi = params[:7]
    omega, alpha, gamma, beta, theta = params[7:]

    mu = x_mean @ psi
    eps = r - mu
    sigma2 = _filter_variance(eps, deficit_lag, omega, alpha, gamma, beta, theta, init_var)
    return 0.5 * (np.log(2.0 * np.pi) + np.log(sigma2) + (eps ** 2) / sigma2)


class StorageGJRGARCH:
    """Seasonal & Storage-Aware GJR-GARCH(1,1) model."""

    def __init__(self, compute_se: bool = True) -> None:
        self.compute_se = compute_se
        self.result_: Optional[StorageGJRGARCHResult] = None

    def fit(
        self,
        r: np.ndarray,
        d_t: np.ndarray,
        r_lag: np.ndarray,
        s_lag: np.ndarray,
    ) -> StorageGJRGARCHResult:
        """Fit Stage 1 model via constrained Gaussian QML."""
        r_arr = np.asarray(r, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
        deficit_lag = np.maximum(0.0, -s_lag_arr)

        # OLS initialization for conditional mean parameters
        psi_ols, _, _, _ = np.linalg.lstsq(x_mean, r_arr, rcond=None)
        eps_ols = r_arr - x_mean @ psi_ols
        var_ols = float(np.var(eps_ols, ddof=7))
        var_ols = max(var_ols, 1e-6)

        def _unpack(u: np.ndarray) -> np.ndarray:
            p = u.copy()
            p[7] *= var_ols    # omega
            p[11] *= var_ols   # theta
            return p

        def objective(u: np.ndarray) -> float:
            p = _unpack(u)
            omega, alpha, gamma, beta, theta = p[7:]
            if omega <= 1e-10 or alpha < 0.0 or beta < 0.0 or theta < 0.0:
                return 1e12
            if alpha + gamma < 0.0:
                return 1e12
            if alpha + beta + 0.5 * gamma >= 0.999:
                return 1e12
            nll_vec = _gaussian_qml_loss_vec(p, r_arr, x_mean, deficit_lag, var_ols)
            val = float(np.sum(nll_vec))
            return val if np.isfinite(val) else 1e12

        # Bounds: mean params unconstrained [-1, 1], variance params O(1)-scaled
        bounds = [(-1.0, 1.0)] * 7 + [
            (1e-6, 5.0),            # omega / var_ols
            (0.0, 0.50),            # alpha
            (-0.40, 0.50),          # gamma (signed; constrained by alpha + gamma >= 0)
            (0.0, 0.995),           # beta
            (0.0, 5.0),             # theta / var_ols
        ]

        constraints = [
            {"type": "ineq", "fun": lambda u: u[8] + u[9]},  # alpha + gamma >= 0
            {"type": "ineq", "fun": lambda u: 0.998 - (u[8] + u[10] + 0.5 * u[9])},
        ]

        starts = [
            np.concatenate([psi_ols, [0.05, 0.08, 0.02, 0.85, 0.02]]),
            np.concatenate([psi_ols, [0.03, 0.10, -0.04, 0.86, 0.05]]),
            np.concatenate([psi_ols, [0.08, 0.12, 0.05, 0.78, 0.01]]),
        ]

        best_res = None
        for u0 in starts:
            res = minimize(
                objective,
                x0=u0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 400, "ftol": 1e-8},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        p_hat = _unpack(best_res.x)
        psi_hat = p_hat[:7]
        omega, alpha, gamma, beta, theta = p_hat[7:]

        mu_hat = x_mean @ psi_hat
        eps = r_arr - mu_hat
        sigma2 = _filter_variance(eps, deficit_lag, omega, alpha, gamma, beta, theta, var_ols)
        sigma_hat = np.sqrt(sigma2)
        z = eps / sigma_hat
        ell = -z

        n_obs = len(r_arr)
        k_params = len(p_hat)
        loglik = -float(best_res.fun)
        aic = 2.0 * k_params - 2.0 * loglik
        bic = k_params * np.log(n_obs) - 2.0 * loglik

        if self.compute_se:
            se_robust = self._bollerslev_wooldridge_se(
                p_hat, r_arr, x_mean, deficit_lag, var_ols
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                t_stats = np.where(se_robust > 0, p_hat / se_robust, np.nan)
                p_vals = 2.0 * (1.0 - norm.cdf(np.abs(t_stats)))
        else:
            se_robust = np.full(k_params, np.nan)
            t_stats = np.full(k_params, np.nan)
            p_vals = np.full(k_params, np.nan)

        self.result_ = StorageGJRGARCHResult(
            params=p_hat,
            param_names=list(PARAM_NAMES),
            se_robust=se_robust,
            t_stats=t_stats,
            p_values=p_vals,
            mu_hat=mu_hat,
            sigma_hat=sigma_hat,
            eps=eps,
            z=z,
            ell=ell,
            loglik=loglik,
            aic=float(aic),
            bic=float(bic),
            converged=bool(best_res.success),
            last_eps=float(eps[-1]),
            last_sigma2=float(sigma2[-1]),
        )
        return self.result_

    def _bollerslev_wooldridge_se(
        self,
        p_hat: np.ndarray,
        r_arr: np.ndarray,
        x_mean: np.ndarray,
        deficit_lag: np.ndarray,
        init_var: float,
    ) -> np.ndarray:
        """Compute Bollerslev-Wooldridge QML sandwich covariance A^{-1} B A^{-1}."""
        k = len(p_hat)
        n = len(r_arr)
        eps_step = np.maximum(1e-5, 1e-4 * np.abs(p_hat))

        # Per-observation score matrix G (n x k) using central differences
        scores = np.zeros((n, k), dtype=float)
        for j in range(k):
            step = np.zeros(k)
            step[j] = eps_step[j]
            # Keep variance parameters positive during finite difference
            p_plus = p_hat + step
            p_minus = p_hat - step
            if p_minus[7] <= 1e-10 or p_minus[8] < 0 or p_minus[10] < 0 or p_minus[11] < 0:
                f0 = _gaussian_qml_loss_vec(p_hat, r_arr, x_mean, deficit_lag, init_var)
                fp = _gaussian_qml_loss_vec(p_plus, r_arr, x_mean, deficit_lag, init_var)
                scores[:, j] = (fp - f0) / eps_step[j]
            else:
                fp = _gaussian_qml_loss_vec(p_plus, r_arr, x_mean, deficit_lag, init_var)
                fm = _gaussian_qml_loss_vec(p_minus, r_arr, x_mean, deficit_lag, init_var)
                scores[:, j] = (fp - fm) / (2.0 * eps_step[j])

        # Outer product of gradients B (scaled by 1/n)
        b_mat = (scores.T @ scores) / n

        # Hessian A of mean NLL using central differences on total gradient
        def grad_mean_nll(theta: np.ndarray) -> np.ndarray:
            g = np.zeros(k, dtype=float)
            for j in range(k):
                st = np.zeros(k)
                st[j] = eps_step[j]
                p_p = theta + st
                p_m = theta - st
                if p_m[7] <= 1e-10 or p_m[8] < 0 or p_m[10] < 0 or p_m[11] < 0:
                    f0 = np.mean(_gaussian_qml_loss_vec(theta, r_arr, x_mean, deficit_lag, init_var))
                    fp = np.mean(_gaussian_qml_loss_vec(p_p, r_arr, x_mean, deficit_lag, init_var))
                    g[j] = (fp - f0) / eps_step[j]
                else:
                    fp = np.mean(_gaussian_qml_loss_vec(p_p, r_arr, x_mean, deficit_lag, init_var))
                    fm = np.mean(_gaussian_qml_loss_vec(p_m, r_arr, x_mean, deficit_lag, init_var))
                    g[j] = (fp - fm) / (2.0 * eps_step[j])
            return g

        a_mat = np.zeros((k, k), dtype=float)
        h_step = eps_step * 2.0
        for j in range(k):
            st = np.zeros(k)
            st[j] = h_step[j]
            if (p_hat - st)[7] <= 1e-10 or (p_hat - st)[8] < 0 or (p_hat - st)[10] < 0 or (p_hat - st)[11] < 0:
                g0 = grad_mean_nll(p_hat)
                gp = grad_mean_nll(p_hat + st)
                a_mat[:, j] = (gp - g0) / h_step[j]
            else:
                gp = grad_mean_nll(p_hat + st)
                gm = grad_mean_nll(p_hat - st)
                a_mat[:, j] = (gp - gm) / (2.0 * h_step[j])

        a_mat = 0.5 * (a_mat + a_mat.T)
        try:
            a_inv = np.linalg.pinv(a_mat, rcond=1e-8)
            cov = (a_inv @ b_mat @ a_inv) / n
            return np.sqrt(np.maximum(np.diag(cov), 0.0))
        except np.linalg.LinAlgError:
            return np.full(k, np.nan)

    def filter_series(
        self,
        r: np.ndarray,
        d_t: np.ndarray,
        r_lag: np.ndarray,
        s_lag: np.ndarray,
        prev_eps: Optional[float] = None,
        prev_sigma2: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Filter out-of-sample data using fitted parameters (zero refitting / zero look-ahead).

        Returns (mu_hat, sigma_hat, eps, z).
        """
        if self.result_ is None:
            raise RuntimeError("Model must be fitted before calling filter_series.")

        p = self.result_.params
        psi = p[:7]
        omega, alpha, gamma, beta, theta = p[7:]

        r_arr = np.asarray(r, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
        deficit_lag = np.maximum(0.0, -s_lag_arr)

        mu_hat = x_mean @ psi
        eps = r_arr - mu_hat

        n = len(r_arr)
        sigma2 = np.empty(n, dtype=float)

        e_prev = self.result_.last_eps if prev_eps is None else float(prev_eps)
        s2_prev = self.result_.last_sigma2 if prev_sigma2 is None else float(prev_sigma2)

        eps_list = eps.tolist()
        def_list = deficit_lag.tolist()
        s2_list = [0.0] * n

        for t in range(n):
            ind = 1.0 if e_prev < 0.0 else 0.0
            val = (
                omega
                + (alpha + gamma * ind) * (e_prev * e_prev)
                + beta * s2_prev
                + theta * def_list[t]
            )
            if val < 1e-10:
                val = 1e-10
            s2_list[t] = val
            e_prev = eps_list[t]
            s2_prev = val

        sigma2[:] = s2_list
        sigma_hat = np.sqrt(sigma2)
        z = eps / sigma_hat
        return mu_hat, sigma_hat, eps, z
