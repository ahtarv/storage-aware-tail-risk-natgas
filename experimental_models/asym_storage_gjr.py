"""Asymmetric Storage GJR-GARCH(1,1) model and likelihood-ratio test."""

Extends StorageGJRGARCH by splitting s_lag into two separate terms:
  s_plus  = max(s_lag, 0)   — storage surplus
  s_minus = min(s_lag, 0)   — storage deficit  (negative value)

Variance equation:
    sigma_t^2 = omega
                + (alpha + gamma * I_{eps_{t-1}<0}) * eps_{t-1}^2
                + beta * sigma_{t-1}^2
                + theta_p * max(0,  S_{t-1})       <-- surplus term
                + theta_n * max(0, -S_{t-1})        <-- deficit term

Economic hypothesis: theta_n > theta_p
  i.e. storage deficits amplify conditional variance more than surpluses dampen it.

Runs the asymmetric model on the full training set (70%) and prints parameter
estimates side-by-side with the symmetric version. Also runs a likelihood-ratio
test of the symmetric restriction theta_p == theta_n.

Usage
-----
    python experimental_models/asym_storage_gjr.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gjr_garch_storage import (
    StorageGJRGARCH,
    build_mean_design_matrix,
    _filter_variance,
    _gaussian_qml_loss_vec,
)
from src.evt_gpd_es import fit_pot_gpd, conditional_var_es_and_leverage
from src.backtests import evaluate_model_backtests

FEATURES_CSV = ROOT / "data" / "processed" / "features_daily.csv"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FRAC      = 0.70
GPD_THRESHOLD_Q = 0.90
Q_LEVELS        = [0.99, 0.995]
KAPPA           = 0.25
N_BOOT          = 2000

PARAM_NAMES_ASYM: List[str] = [
    "mu_0", "a_1", "b_1", "a_2", "b_2", "phi", "delta",
    "omega", "alpha", "gamma", "beta", "theta_p", "theta_n",
]


# ---------------------------------------------------------------------------
# Asymmetric variance filter
# ---------------------------------------------------------------------------

def _filter_variance_asym(
    eps: np.ndarray,
    surplus_lag: np.ndarray,
    deficit_lag: np.ndarray,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    theta_p: float,
    theta_n: float,
    init_var: float,
) -> np.ndarray:
    n = len(eps)
    sigma2 = np.empty(n, dtype=float)
    prev_s2 = max(float(init_var), 1e-8)
    sigma2[0] = prev_s2

    for t in range(1, n):
        e_prev = float(eps[t - 1])
        ind = 1.0 if e_prev < 0.0 else 0.0
        val = (
            omega
            + (alpha + gamma * ind) * (e_prev ** 2)
            + beta * prev_s2
            + theta_p * float(surplus_lag[t])
            + theta_n * float(deficit_lag[t])
        )
        val = max(val, 1e-10)
        sigma2[t] = val
        prev_s2 = val

    return sigma2


def _asym_nll_vec(
    params: np.ndarray,
    r: np.ndarray,
    x_mean: np.ndarray,
    surplus_lag: np.ndarray,
    deficit_lag: np.ndarray,
    init_var: float,
) -> np.ndarray:
    psi = params[:7]
    omega, alpha, gamma, beta, theta_p, theta_n = params[7:]
    mu = x_mean @ psi
    eps = r - mu
    sigma2 = _filter_variance_asym(
        eps, surplus_lag, deficit_lag,
        omega, alpha, gamma, beta, theta_p, theta_n, init_var
    )
    return 0.5 * (np.log(2.0 * np.pi) + np.log(sigma2) + (eps ** 2) / sigma2)


# ---------------------------------------------------------------------------
# Asymmetric model class
# ---------------------------------------------------------------------------

@dataclass
class AsymResult:
    params: np.ndarray
    param_names: List[str]
    se_robust: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    sigma_hat: np.ndarray
    z: np.ndarray
    ell: np.ndarray
    loglik: float
    aic: float
    bic: float
    converged: bool
    last_eps: float
    last_sigma2: float


class AsymStorageGJRGARCH:

    def __init__(self) -> None:
        self.result_: Optional[AsymResult] = None

    def fit(
        self,
        r: np.ndarray,
        d_t: np.ndarray,
        r_lag: np.ndarray,
        s_lag: np.ndarray,
    ) -> AsymResult:
        r_arr = np.asarray(r, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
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
            return p

        def objective(u: np.ndarray) -> float:
            p = _unpack(u)
            omega, alpha, gamma, beta, theta_p, theta_n = p[7:]
            if omega <= 1e-10 or alpha < 0 or beta < 0 or theta_p < 0 or theta_n < 0:
                return 1e12
            if alpha + gamma < 0:
                return 1e12
            if alpha + beta + 0.5 * gamma >= 0.999:
                return 1e12
            nll = _asym_nll_vec(p, r_arr, x_mean, surplus_lag, deficit_lag, var_ols)
            val = float(np.sum(nll))
            return val if np.isfinite(val) else 1e12

        bounds = [(-1.0, 1.0)] * 7 + [
            (1e-6, 5.0),           # omega / var_ols
            (0.0, 0.50),           # alpha
            (-0.40, 0.50),         # gamma
            (0.0, 0.995),          # beta
            (0.0, 5.0),            # theta_p / var_ols
            (0.0, 5.0),            # theta_n / var_ols
        ]
        constraints = [
            {"type": "ineq", "fun": lambda u: u[8] + u[9]},
            {"type": "ineq", "fun": lambda u: 0.998 - (u[8] + u[10] + 0.5 * u[9])},
        ]

        # Include warm start from nested StorageGJRGARCH so asymmetric nests symmetric cleanly
        sym_fit = StorageGJRGARCH(compute_se=False).fit(r_arr, d_t, r_lag, s_lag_arr)
        sym_p = sym_fit.params
        starts = [
            np.concatenate([sym_p[:7], [sym_p[7] / var_ols, sym_p[8], sym_p[9], sym_p[10], 0.0, sym_p[11] / var_ols]]),
            np.concatenate([psi_ols, [0.05, 0.08, 0.02, 0.85, 0.01, 0.03]]),
            np.concatenate([psi_ols, [0.03, 0.10, -0.04, 0.86, 0.02, 0.04]]),
            np.concatenate([psi_ols, [0.08, 0.12, 0.05, 0.78, 0.005, 0.05]]),
        ]

        best_res = None
        for u0 in starts:
            u0 = np.clip(u0, [b[0] + 1e-8 for b in bounds], [b[1] - 1e-8 for b in bounds])
            res = minimize(
                objective, x0=u0, method="SLSQP",
                bounds=bounds, constraints=constraints,
                options={"maxiter": 500, "ftol": 1e-8},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        p_hat = _unpack(best_res.x)
        psi_hat = p_hat[:7]
        omega, alpha, gamma, beta, theta_p, theta_n = p_hat[7:]

        mu_hat = x_mean @ psi_hat
        eps = r_arr - mu_hat
        sigma2 = _filter_variance_asym(
            eps, surplus_lag, deficit_lag,
            omega, alpha, gamma, beta, theta_p, theta_n, var_ols
        )
        sigma_hat = np.sqrt(sigma2)
        z = eps / sigma_hat
        ell = -z

        n_obs = len(r_arr)
        k = len(p_hat)
        loglik = -float(best_res.fun)
        aic = 2.0 * k - 2.0 * loglik
        bic = k * np.log(n_obs) - 2.0 * loglik

        # Robust SEs in O(1)-scaled coordinates to prevent Hessian ill-conditioning
        scales = np.ones(k, dtype=float)
        scales[7] = var_ols
        scales[11] = var_ols
        scales[12] = var_ols
        u_hat = p_hat / scales

        eps_step = np.full(k, 1e-4, dtype=float)
        nonneg_idx = {7, 8, 10, 11, 12}

        def _nll_u(u_vec: np.ndarray) -> np.ndarray:
            return _asym_nll_vec(u_vec * scales, r_arr, x_mean, surplus_lag, deficit_lag, var_ols)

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

        def grad_nll_u(u_vec: np.ndarray) -> np.ndarray:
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
        g0_u = grad_nll_u(u_hat)
        for j in range(k):
            st = np.zeros(k); st[j] = h_step[j]
            if j in nonneg_idx and (u_hat[j] - h_step[j]) < 1e-9:
                gp = grad_nll_u(u_hat + st)
                a_mat[:, j] = (gp - g0_u) / h_step[j]
            else:
                gp = grad_nll_u(u_hat + st)
                gm = grad_nll_u(u_hat - st)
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

        self.result_ = AsymResult(
            params=p_hat, param_names=PARAM_NAMES_ASYM,
            se_robust=se, t_stats=t_stats, p_values=p_vals,
            sigma_hat=sigma_hat, z=z, ell=ell,
            loglik=loglik, aic=float(aic), bic=float(bic),
            converged=bool(best_res.success),
            last_eps=float(eps[-1]), last_sigma2=float(sigma2[-1]),
        )
        return self.result_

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
        omega, alpha, gamma, beta, theta_p, theta_n = p[7:]
        r_arr = np.asarray(r, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
        surplus_lag = np.maximum(0.0,  s_lag_arr)
        deficit_lag = np.maximum(0.0, -s_lag_arr)
        mu_hat = x_mean @ psi
        eps = r_arr - mu_hat

        n = len(r_arr)
        sigma2 = np.empty(n, dtype=float)
        e_prev = self.result_.last_eps
        s2_prev = self.result_.last_sigma2

        for t in range(n):
            ind = 1.0 if e_prev < 0.0 else 0.0
            val = (
                omega + (alpha + gamma * ind) * (e_prev ** 2)
                + beta * s2_prev
                + theta_p * float(surplus_lag[t])
                + theta_n * float(deficit_lag[t])
            )
            val = max(val, 1e-10)
            sigma2[t] = val
            e_prev = float(eps[t])
            s2_prev = val

        sigma_hat = np.sqrt(sigma2)
        return mu_hat, sigma_hat, eps, eps / sigma_hat


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    df = df.dropna(subset=["log_return", "loss", "r_lag", "d_t", "s_lag"])
    df = df.sort_values("date").reset_index(drop=True)

    cut = int(np.floor(len(df) * TRAIN_FRAC))
    train = df.iloc[:cut]
    test  = df.iloc[cut:]
    print(f"Train: {len(train):,}  Test: {len(test):,}")

    # ---- Symmetric baseline ----
    print("\n[1] Fitting symmetric Storage-GJR-GARCH …")
    sym_model = StorageGJRGARCH(compute_se=True)
    sym_fit = sym_model.fit(
        r=train["log_return"].values, d_t=train["d_t"].values,
        r_lag=train["r_lag"].values,  s_lag=train["s_lag"].values,
    )
    print(f"  loglik={sym_fit.loglik:.4f}  AIC={sym_fit.aic:.4f}  BIC={sym_fit.bic:.4f}  converged={sym_fit.converged}")

    # ---- Asymmetric model ----
    print("\n[2] Fitting asymmetric Storage-GJR-GARCH …")
    asym_model = AsymStorageGJRGARCH()
    asym_fit = asym_model.fit(
        r=train["log_return"].values, d_t=train["d_t"].values,
        r_lag=train["r_lag"].values,  s_lag=train["s_lag"].values,
    )
    print(f"  loglik={asym_fit.loglik:.4f}  AIC={asym_fit.aic:.4f}  BIC={asym_fit.bic:.4f}  converged={asym_fit.converged}")

    # ---- Parameter table ----
    print("\n--- Asymmetric Model Parameters ---")
    print(f"{'Param':<12} {'Estimate':>12} {'Rob.SE':>10} {'t-stat':>10} {'p-val':>10}  {'Signif'}")
    print("-" * 65)
    for i, name in enumerate(asym_fit.param_names):
        est  = asym_fit.params[i]
        se   = asym_fit.se_robust[i]
        tst  = asym_fit.t_stats[i]
        pv   = asym_fit.p_values[i]
        sig  = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
        print(f"  {name:<10} {est:>12.6f} {se:>10.6f} {tst:>10.4f} {pv:>10.4f}  {sig}")

    # ---- Likelihood-ratio test: H0: theta_p == theta_n ----
    lr_stat = 2.0 * (asym_fit.loglik - sym_fit.loglik)
    lr_p    = float(1.0 - chi2.cdf(lr_stat, df=1))
    print(f"\n--- Likelihood-Ratio Test: theta_p == theta_n (symmetric restriction) ---")
    print(f"  LR stat = {lr_stat:.4f}   p-value = {lr_p:.6f}  {'[REJECT H0 at 5%]' if lr_p < 0.05 else '[Cannot reject H0]'}")

    theta_p = asym_fit.params[11]
    theta_n = asym_fit.params[12]
    print(f"\n  theta_p (surplus coefficient) = {theta_p:.6f}")
    print(f"  theta_n (deficit coefficient) = {theta_n:.6f}")
    asymmetry_ratio = theta_n / theta_p if abs(theta_p) > 1e-8 else float("inf")
    print(f"  Asymmetry ratio theta_n/theta_p = {asymmetry_ratio:.3f}")
    if theta_n > theta_p:
        print("  → Deficits amplify variance MORE than surpluses dampen it.  Hypothesis supported.")
    else:
        print("  → Surpluses dampen variance more.  Hypothesis NOT supported.")

    # ---- Out-of-sample VaR/ES backtest for asymmetric model ----
    print("\n[3] Out-of-sample backtest (asymmetric model, fixed estimation) …")
    sg_gpd = fit_pot_gpd(asym_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
    mu_t, sig_t, _, _ = asym_model.filter_series(
        r=test["log_return"].values, d_t=test["d_t"].values,
        r_lag=test["r_lag"].values,  s_lag=test["s_lag"].values,
    )
    losses_test = test["loss"].values

    print(f"\n{'q':<8} {'Exc.Rate':>10} {'p_uc':>10} {'p_cc':>10} {'MF_p':>10}")
    print("-" * 50)
    for q in Q_LEVELS:
        res_ev = conditional_var_es_and_leverage(mu_t, sig_t, sg_gpd, q=q, kappa=KAPPA)
        bt = evaluate_model_backtests(
            losses_test, res_ev["var_t"], res_ev["es_t"],
            alpha=1-q, sigma=sig_t, n_boot=N_BOOT
        )
        print(f"  {q:<6} {bt['exceedance_rate']:>10.4f} {bt['p_uc']:>10.4f} {bt['p_cc']:>10.4f} {bt['mf_p_onesided']:>10.4f}")

    # ---- Save summary ----
    rows = []
    for i, name in enumerate(asym_fit.param_names):
        rows.append({
            "param": name,
            "estimate": asym_fit.params[i],
            "robust_se": asym_fit.se_robust[i],
            "t_stat": asym_fit.t_stats[i],
            "p_val": asym_fit.p_values[i],
        })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "asym_gjr_params.csv", index=False)
    print(f"\nParams saved -> {RESULTS_DIR / 'asym_gjr_params.csv'}")

    with open(RESULTS_DIR / "asym_lr_test.txt", "w") as f:
        f.write(f"LR stat = {lr_stat:.4f}\np-value = {lr_p:.6f}\n")
        f.write(f"theta_p = {theta_p:.6f}\ntheta_n = {theta_n:.6f}\n")
        f.write(f"Asymmetry ratio = {asymmetry_ratio:.4f}\n")
    print(f"LR test saved -> {RESULTS_DIR / 'asym_lr_test.txt'}")


if __name__ == "__main__":
    main()
