"""Seasonal Volatility Multiplier GJR-GARCH(1,1) — DumbShit experiment.

Extends StorageGJRGARCH by adding a deterministic seasonal multiplier to the
variance equation via a cosine term in the trading-day clock d_t:

Variance equation:
    sigma_t^2 = [omega + (alpha + gamma*I_{eps_{t-1}<0})*eps_{t-1}^2
                 + beta*sigma_{t-1}^2 + theta*max(0,-S_{t-1})]
                * exp(kap * cos(2*pi*d_t/252))

The multiplicative factor exp(kap * cos(2*pi*d_t/252)) peaks in winter
(d_t near 1 or 252, i.e. Jan/Dec) when kap > 0, directly capturing the
well-known winter volatility premium in natural gas markets.

Fits this model on the 70% training set, reports whether kap is significant,
and runs a fixed-window backtest for comparison.

Usage
-----
    python experimental_models/seasonal_gjr.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gjr_garch_storage import (
    StorageGJRGARCH,
    build_mean_design_matrix,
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

PARAM_NAMES_SEAS: List[str] = [
    "mu_0", "a_1", "b_1", "a_2", "b_2", "phi", "delta",
    "omega", "alpha", "gamma", "beta", "theta", "kap",
]


# ---------------------------------------------------------------------------
# Seasonal variance filter
# ---------------------------------------------------------------------------

def _filter_variance_seasonal(
    eps: np.ndarray,
    deficit_lag: np.ndarray,
    d_t: np.ndarray,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    theta: float,
    kap: float,
    init_var: float,
) -> np.ndarray:
    n = len(eps)
    sigma2 = np.empty(n, dtype=float)
    prev_s2 = max(float(init_var), 1e-8)
    sigma2[0] = prev_s2

    two_pi = 2.0 * np.pi
    for t in range(1, n):
        e_prev = float(eps[t - 1])
        ind = 1.0 if e_prev < 0.0 else 0.0
        base = (
            omega
            + (alpha + gamma * ind) * (e_prev ** 2)
            + beta * prev_s2
            + theta * float(deficit_lag[t])
        )
        base = max(base, 1e-10)
        seas_mult = float(np.exp(kap * np.cos(two_pi * float(d_t[t]) / 252.0)))
        val = base * seas_mult
        val = max(val, 1e-10)
        sigma2[t] = val
        prev_s2 = val

    return sigma2


def _seasonal_nll_vec(
    params: np.ndarray,
    r: np.ndarray,
    x_mean: np.ndarray,
    deficit_lag: np.ndarray,
    d_t: np.ndarray,
    init_var: float,
) -> np.ndarray:
    psi = params[:7]
    omega, alpha, gamma, beta, theta, kap = params[7:]
    mu = x_mean @ psi
    eps = r - mu
    sigma2 = _filter_variance_seasonal(
        eps, deficit_lag, d_t,
        omega, alpha, gamma, beta, theta, kap, init_var
    )
    return 0.5 * (np.log(2.0 * np.pi) + np.log(sigma2) + (eps ** 2) / sigma2)


# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------

@dataclass
class SeasonalResult:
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


class SeasonalGJRGARCH:

    def __init__(self) -> None:
        self.result_: Optional[SeasonalResult] = None

    def fit(
        self,
        r: np.ndarray,
        d_t: np.ndarray,
        r_lag: np.ndarray,
        s_lag: np.ndarray,
    ) -> SeasonalResult:
        r_arr     = np.asarray(r, dtype=float)
        d_arr     = np.asarray(d_t, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean    = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
        deficit_lag = np.maximum(0.0, -s_lag_arr)

        psi_ols, _, _, _ = np.linalg.lstsq(x_mean, r_arr, rcond=None)
        eps_ols  = r_arr - x_mean @ psi_ols
        var_ols  = max(float(np.var(eps_ols, ddof=7)), 1e-6)

        def objective(p: np.ndarray) -> float:
            omega, alpha, gamma, beta, theta, kap = p[7:]
            if omega <= 1e-10 or alpha < 0 or beta < 0 or theta < 0:
                return 1e12
            if alpha + gamma < 0:
                return 1e12
            if alpha + beta + 0.5 * gamma >= 0.999:
                return 1e12
            nll = _seasonal_nll_vec(p, r_arr, x_mean, deficit_lag, d_arr, var_ols)
            val = float(np.sum(nll))
            return val if np.isfinite(val) else 1e12

        bounds = [(-1.0, 1.0)] * 7 + [
            (1e-9, var_ols * 5),  # omega
            (0.0, 0.50),          # alpha
            (-0.40, 0.50),        # gamma
            (0.0, 0.995),         # beta
            (0.0, var_ols * 5),   # theta
            (-2.0, 2.0),          # kap  (unrestricted sign)
        ]
        constraints = [
            {"type": "ineq", "fun": lambda p: p[8] + p[9]},
            {"type": "ineq", "fun": lambda p: 0.998 - (p[8] + p[10] + 0.5 * p[9])},
        ]

        starts = [
            np.concatenate([psi_ols, [0.05 * var_ols, 0.08, 0.02, 0.85, 0.02 * var_ols,  0.10]]),
            np.concatenate([psi_ols, [0.03 * var_ols, 0.10, -0.04, 0.86, 0.05 * var_ols, -0.05]]),
            np.concatenate([psi_ols, [0.08 * var_ols, 0.12, 0.05, 0.78, 0.01 * var_ols,  0.20]]),
        ]

        best_res = None
        for x0 in starts:
            res = minimize(
                objective, x0=x0, method="SLSQP",
                bounds=bounds, constraints=constraints,
                options={"maxiter": 500, "ftol": 1e-9},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        p_hat = best_res.x.copy()
        psi_hat = p_hat[:7]
        omega, alpha, gamma, beta, theta, kap = p_hat[7:]

        mu_hat    = x_mean @ psi_hat
        eps       = r_arr - mu_hat
        sigma2    = _filter_variance_seasonal(
            eps, deficit_lag, d_arr,
            omega, alpha, gamma, beta, theta, kap, var_ols
        )
        sigma_hat = np.sqrt(sigma2)
        z   = eps / sigma_hat
        ell = -z

        n_obs = len(r_arr)
        k     = len(p_hat)
        loglik = -float(best_res.fun)
        aic    = 2.0 * k - 2.0 * loglik
        bic    = k * np.log(n_obs) - 2.0 * loglik

        # Robust SEs
        eps_step = np.maximum(1e-5, 1e-4 * np.abs(p_hat))
        scores   = np.zeros((n_obs, k), dtype=float)
        for j in range(k):
            step = np.zeros(k); step[j] = eps_step[j]
            fp = _seasonal_nll_vec(p_hat + step, r_arr, x_mean, deficit_lag, d_arr, var_ols)
            fm = _seasonal_nll_vec(p_hat - step, r_arr, x_mean, deficit_lag, d_arr, var_ols)
            scores[:, j] = (fp - fm) / (2 * eps_step[j])

        b_mat = (scores.T @ scores) / n_obs

        def grad_nll(theta_v):
            g = np.zeros(k)
            for j in range(k):
                st = np.zeros(k); st[j] = eps_step[j]
                fp = np.mean(_seasonal_nll_vec(theta_v + st, r_arr, x_mean, deficit_lag, d_arr, var_ols))
                fm = np.mean(_seasonal_nll_vec(theta_v - st, r_arr, x_mean, deficit_lag, d_arr, var_ols))
                g[j] = (fp - fm) / (2 * eps_step[j])
            return g

        a_mat  = np.zeros((k, k))
        h_step = eps_step * 2
        for j in range(k):
            st = np.zeros(k); st[j] = h_step[j]
            gp = grad_nll(p_hat + st); gm = grad_nll(p_hat - st)
            a_mat[:, j] = (gp - gm) / (2 * h_step[j])
        a_mat = 0.5 * (a_mat + a_mat.T)

        try:
            a_inv = np.linalg.pinv(a_mat, rcond=1e-8)
            cov   = (a_inv @ b_mat @ a_inv) / n_obs
            se    = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except Exception:
            se = np.full(k, np.nan)

        with np.errstate(divide="ignore", invalid="ignore"):
            t_stats = np.where(se > 0, p_hat / se, np.nan)
            p_vals  = 2.0 * (1.0 - norm.cdf(np.abs(t_stats)))

        self.result_ = SeasonalResult(
            params=p_hat, param_names=PARAM_NAMES_SEAS,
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
        omega, alpha, gamma, beta, theta, kap = p[7:]
        r_arr     = np.asarray(r, dtype=float)
        d_arr     = np.asarray(d_t, dtype=float)
        s_lag_arr = np.asarray(s_lag, dtype=float)
        x_mean    = build_mean_design_matrix(d_t, r_lag, s_lag_arr)
        deficit_lag = np.maximum(0.0, -s_lag_arr)
        mu_hat = x_mean @ psi
        eps    = r_arr - mu_hat

        n = len(r_arr)
        sigma2 = np.empty(n, dtype=float)
        e_prev  = self.result_.last_eps
        s2_prev = self.result_.last_sigma2

        for t in range(n):
            ind  = 1.0 if e_prev < 0.0 else 0.0
            base = (
                omega + (alpha + gamma * ind) * (e_prev ** 2)
                + beta * s2_prev
                + theta * float(deficit_lag[t])
            )
            base = max(base, 1e-10)
            seas = float(np.exp(kap * np.cos(2.0 * np.pi * float(d_arr[t]) / 252.0)))
            val  = max(base * seas, 1e-10)
            sigma2[t] = val
            e_prev  = float(eps[t])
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

    cut   = int(np.floor(len(df) * TRAIN_FRAC))
    train = df.iloc[:cut]
    test  = df.iloc[cut:]
    print(f"Train: {len(train):,}  Test: {len(test):,}")

    # ---- Symmetric baseline ----
    print("\n[1] Fitting symmetric (baseline) Storage-GJR-GARCH …")
    sym_model = StorageGJRGARCH(compute_se=False)
    sym_fit   = sym_model.fit(
        r=train["log_return"].values, d_t=train["d_t"].values,
        r_lag=train["r_lag"].values,  s_lag=train["s_lag"].values,
    )
    print(f"  loglik={sym_fit.loglik:.4f}  AIC={sym_fit.aic:.4f}  BIC={sym_fit.bic:.4f}")

    # ---- Seasonal model ----
    print("\n[2] Fitting seasonal Storage-GJR-GARCH (+ kap term) …")
    seas_model = SeasonalGJRGARCH()
    seas_fit   = seas_model.fit(
        r=train["log_return"].values, d_t=train["d_t"].values,
        r_lag=train["r_lag"].values,  s_lag=train["s_lag"].values,
    )
    print(f"  loglik={seas_fit.loglik:.4f}  AIC={seas_fit.aic:.4f}  BIC={seas_fit.bic:.4f}  converged={seas_fit.converged}")

    # ---- Parameter table ----
    print("\n--- Seasonal Model Parameters ---")
    print(f"{'Param':<12} {'Estimate':>12} {'Rob.SE':>10} {'t-stat':>10} {'p-val':>10}  Signif")
    print("-" * 65)
    for i, name in enumerate(seas_fit.param_names):
        est = seas_fit.params[i]
        se  = seas_fit.se_robust[i]
        tst = seas_fit.t_stats[i]
        pv  = seas_fit.p_values[i]
        sig = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
        print(f"  {name:<10} {est:>12.6f} {se:>10.6f} {tst:>10.4f} {pv:>10.4f}  {sig}")

    kap   = seas_fit.params[12]
    kap_p = seas_fit.p_values[12]
    print(f"\n  kap = {kap:.6f}  (p = {kap_p:.4f})")
    if kap > 0:
        print("  → Volatility peaks in winter (d_t ≈ 1/252). Seasonal hypothesis supported.")
    else:
        print("  → Volatility peaks in summer. Unexpected direction.")

    # ---- LR test: H0: kap == 0 ----
    lr_stat = 2.0 * (seas_fit.loglik - sym_fit.loglik)
    lr_p    = float(1.0 - chi2.cdf(lr_stat, df=1))
    print(f"\n--- LR Test: kap == 0 ---")
    print(f"  LR stat = {lr_stat:.4f}   p = {lr_p:.6f}  {'[REJECT H0 at 5%]' if lr_p < 0.05 else '[Cannot reject H0]'}")

    # ---- Model comparison table ----
    print(f"\n--- Model Comparison ---")
    print(f"  {'Model':<30} {'loglik':>10} {'AIC':>10} {'BIC':>10}")
    print(f"  {'Symmetric Storage-GJR':<30} {sym_fit.loglik:>10.2f} {sym_fit.aic:>10.2f} {sym_fit.bic:>10.2f}")
    print(f"  {'Seasonal Storage-GJR':<30} {seas_fit.loglik:>10.2f} {seas_fit.aic:>10.2f} {seas_fit.bic:>10.2f}")

    # ---- OOS Backtest ----
    print("\n[3] Out-of-sample backtest (seasonal model) …")
    seas_gpd = fit_pot_gpd(seas_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
    mu_t, sig_t, _, _ = seas_model.filter_series(
        r=test["log_return"].values, d_t=test["d_t"].values,
        r_lag=test["r_lag"].values,  s_lag=test["s_lag"].values,
    )
    losses_test = test["loss"].values

    print(f"\n{'q':<8} {'Exc.Rate':>10} {'p_uc':>10} {'p_cc':>10} {'MF_p':>10}")
    print("-" * 50)
    for q in Q_LEVELS:
        res_ev = conditional_var_es_and_leverage(mu_t, sig_t, seas_gpd, q=q, kappa=KAPPA)
        bt = evaluate_model_backtests(
            losses_test, res_ev["var_t"], res_ev["es_t"],
            alpha=1-q, sigma=sig_t, n_boot=N_BOOT
        )
        print(f"  {q:<6} {bt['exceedance_rate']:>10.4f} {bt['p_uc']:>10.4f} {bt['p_cc']:>10.4f} {bt['mf_p_onesided']:>10.4f}")

    # ---- Save ----
    rows = [{"param": n, "estimate": seas_fit.params[i],
             "robust_se": seas_fit.se_robust[i], "t_stat": seas_fit.t_stats[i],
             "p_val": seas_fit.p_values[i]}
            for i, n in enumerate(seas_fit.param_names)]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "seasonal_gjr_params.csv", index=False)
    print(f"\nParams saved -> {RESULTS_DIR / 'seasonal_gjr_params.csv'}")

    with open(RESULTS_DIR / "seasonal_lr_test.txt", "w") as f:
        f.write(f"kap = {kap:.6f}\nkap_p = {kap_p:.6f}\n")
        f.write(f"LR stat = {lr_stat:.4f}\nLR p = {lr_p:.6f}\n")
        f.write(f"Symmetric AIC = {sym_fit.aic:.4f}\nSeasonal AIC = {seas_fit.aic:.4f}\n")
    print(f"LR test saved -> {RESULTS_DIR / 'seasonal_lr_test.txt'}")


if __name__ == "__main__":
    main()
