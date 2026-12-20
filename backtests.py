"""Out-of-sample VaR and Expected Shortfall backtesting suite.

Implements:
1. Empirical exceedance rate vs nominal tail level alpha = 1 - q.
2. Kupiec (1995) Unconditional Coverage test (LR_uc).
3. Christoffersen (1998) Independence & Conditional Coverage tests (LR_ind, LR_cc).
4. McNeil & Frey (2000) exceedance residual bootstrap test for Expected Shortfall.
5. Acerbi & Szekely (2014) Z2 Expected Shortfall backtest statistic.
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np
from scipy.stats import chi2


def _safe_log_likelihood_bernoulli(n_fail: int, n_total: int, p: float) -> float:
    """Compute binomial log-likelihood safely handling 0/1 boundary probabilities."""
    if n_total == 0:
        return 0.0
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    ll = 0.0
    if n_fail > 0:
        ll += n_fail * np.log(p)
    if n_total - n_fail > 0:
        ll += (n_total - n_fail) * np.log(1.0 - p)
    return float(ll)


def kupiec_uc_test(hits: np.ndarray, alpha: float) -> Dict[str, float]:
    """Kupiec (1995) Proportion-of-Failures unconditional coverage test.

    Parameters
    ----------
    hits : array-like of {0, 1}
        Indicator sequence where 1 denotes loss > VaR.
    alpha : float
        Nominal tail probability (1 - q), e.g., 0.01 for 99% VaR.
    """
    hits = np.asarray(hits, dtype=int)
    t_len = len(hits)
    n_hits = int(np.sum(hits))
    emp_rate = n_hits / t_len if t_len > 0 else np.nan

    ll_null = _safe_log_likelihood_bernoulli(n_hits, t_len, alpha)
    ll_alt = _safe_log_likelihood_bernoulli(n_hits, t_len, emp_rate)
    lr_uc = max(0.0, -2.0 * (ll_null - ll_alt))
    p_val = float(1.0 - chi2.cdf(lr_uc, df=1))

    return {
        "n_obs": int(t_len),
        "n_hits": int(n_hits),
        "expected_hits": float(t_len * alpha),
        "exceedance_rate": float(emp_rate),
        "lr_uc": float(lr_uc),
        "p_uc": p_val,
    }


def christoffersen_cc_test(hits: np.ndarray, alpha: float) -> Dict[str, float]:
    """Christoffersen (1998) Markov independence and conditional coverage test."""
    hits = np.asarray(hits, dtype=int)
    uc_res = kupiec_uc_test(hits, alpha)

    if len(hits) < 2:
        return {**uc_res, "lr_ind": np.nan, "p_ind": np.nan, "lr_cc": np.nan, "p_cc": np.nan}

    h_prev = hits[:-1]
    h_curr = hits[1:]

    n00 = int(np.sum((h_prev == 0) & (h_curr == 0)))
    n01 = int(np.sum((h_prev == 0) & (h_curr == 1)))
    n10 = int(np.sum((h_prev == 1) & (h_curr == 0)))
    n11 = int(np.sum((h_prev == 1) & (h_curr == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    n_all = n0 + n1

    pi = (n01 + n11) / n_all if n_all > 0 else 0.0
    pi0 = n01 / n0 if n0 > 0 else 0.0
    pi1 = n11 / n1 if n1 > 0 else 0.0

    ll_ind_null = _safe_log_likelihood_bernoulli(n01 + n11, n_all, pi)
    ll_ind_alt = (
        _safe_log_likelihood_bernoulli(n01, n0, pi0)
        + _safe_log_likelihood_bernoulli(n11, n1, pi1)
    )

    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    p_ind = float(1.0 - chi2.cdf(lr_ind, df=1))

    lr_cc = float(uc_res["lr_uc"] + lr_ind)
    p_cc = float(1.0 - chi2.cdf(lr_cc, df=2))

    return {
        **uc_res,
        "lr_ind": float(lr_ind),
        "p_ind": p_ind,
        "lr_cc": lr_cc,
        "p_cc": p_cc,
    }


def mcneil_frey_es_test(
    losses: np.ndarray,
    var: np.ndarray,
    es: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """McNeil & Frey (2000) exceedance residual bootstrap test for Expected Shortfall.

    Tests whether standardized exceedance residuals r_i = (L_t - ES_t) / sigma_t
    on VaR breach days have zero mean against the one-sided alternative that ES
    underestimates tail losses (mean > 0), and also reports the two-sided p-value.
    """
    losses = np.asarray(losses, dtype=float)
    var = np.asarray(var, dtype=float)
    es = np.asarray(es, dtype=float)
    mask = losses > var
    n_exc = int(np.sum(mask))

    if n_exc < 2:
        return {
            "mf_n_exc": n_exc,
            "mf_mean_resid": np.nan,
            "mf_t_stat": np.nan,
            "mf_p_onesided": np.nan,
            "mf_p_twosided": np.nan,
        }

    if sigma is not None:
        scale = np.maximum(np.asarray(sigma, dtype=float)[mask], 1e-8)
    else:
        scale = np.ones(n_exc, dtype=float)

    resids = (losses[mask] - es[mask]) / scale
    mean_r = float(np.mean(resids))
    std_r = float(np.std(resids, ddof=1))
    se_r = std_r / np.sqrt(n_exc) if std_r > 0 else 1e-8
    t_obs = mean_r / se_r

    # Efron-Tibshirani one-sample bootstrap test centered at null mean 0
    rng = np.random.default_rng(seed)
    centered = resids - mean_r
    boot_idx = rng.integers(0, n_exc, size=(n_boot, n_exc))
    boot_samples = centered[boot_idx]
    boot_means = np.mean(boot_samples, axis=1)
    boot_stds = np.std(boot_samples, axis=1, ddof=1)
    boot_ses = np.where(boot_stds > 1e-12, boot_stds / np.sqrt(n_exc), 1e-8)
    t_boot = boot_means / boot_ses

    p_one = float(np.mean(t_boot >= t_obs))
    p_two = float(np.mean(np.abs(t_boot) >= abs(t_obs)))

    return {
        "mf_n_exc": n_exc,
        "mf_mean_resid": mean_r,
        "mf_t_stat": float(t_obs),
        "mf_p_onesided": p_one,
        "mf_p_twosided": p_two,
    }


def acerbi_szekely_z2_test(
    losses: np.ndarray,
    var: np.ndarray,
    es: np.ndarray,
    alpha: float,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Acerbi & Szekely (2014) Z2 Expected Shortfall backtest.

    Using positive loss convention (L_t > 0, VaR_t > 0, ES_t > 0):
        Z2 = 1 - (1 / (T * alpha)) * sum_t [ L_t * I_{L_t > VaR_t} / ES_t ]

    Under a correctly calibrated (VaR, ES) pair, E[Z2] = 0.
    Negative Z2 values indicate underestimated tail risk (excessive tail losses
    relative to predicted ES). Standard error and two-sided / lower-tail
    bootstrap p-values of the summand mean are reported alongside Z2.
    """
    losses = np.asarray(losses, dtype=float)
    var = np.asarray(var, dtype=float)
    es = np.asarray(es, dtype=float)

    t_len = len(losses)
    hits = (losses > var).astype(float)
    safe_es = np.maximum(es, 1e-8)

    # Individual summand contributions u_t such that Z2 = mean(1 - u_t / alpha)
    contrib = 1.0 - (losses * hits) / (alpha * safe_es)
    z2_stat = float(np.mean(contrib))

    std_c = float(np.std(contrib, ddof=1)) if t_len > 1 else np.nan
    se_z2 = std_c / np.sqrt(t_len) if t_len > 1 and std_c > 0 else 1e-8
    z2_t = z2_stat / se_z2

    # Stationary/circular block-free IID bootstrap check on centered summands
    # (standardized by se to assess distance from 0)
    rng = np.random.default_rng(seed)
    centered = contrib - z2_stat
    # Chunked bootstrap to keep memory tiny
    t_stats = np.empty(n_boot, dtype=float)
    batch = 500
    for start in range(0, n_boot, batch):
        cur = min(batch, n_boot - start)
        idx = rng.integers(0, t_len, size=(cur, t_len))
        samp = centered[idx]
        m = np.mean(samp, axis=1)
        s = np.std(samp, axis=1, ddof=1) / np.sqrt(t_len)
        t_stats[start : start + cur] = np.where(s > 1e-12, m / s, 0.0)

    p_lower = float(np.mean(t_stats <= z2_t))
    p_two = float(np.mean(np.abs(t_stats) >= abs(z2_t)))

    return {
        "z2_stat": z2_stat,
        "z2_se": float(se_z2),
        "z2_t": float(z2_t),
        "z2_p_underest": p_lower,
        "z2_p_twosided": p_two,
    }


def evaluate_model_backtests(
    losses: np.ndarray,
    var: np.ndarray,
    es: np.ndarray,
    alpha: float,
    sigma: Optional[np.ndarray] = None,
    n_boot: int = 3000,
    seed: int = 42,
) -> Dict[str, float]:
    """Run all VaR and ES backtest diagnostics on an out-of-sample forecast series."""
    losses = np.asarray(losses, dtype=float)
    var = np.asarray(var, dtype=float)
    es = np.asarray(es, dtype=float)

    valid = np.isfinite(losses) & np.isfinite(var) & np.isfinite(es)
    losses_v = losses[valid]
    var_v = var[valid]
    es_v = es[valid]
    sigma_v = np.asarray(sigma, dtype=float)[valid] if sigma is not None else None

    hits = (losses_v > var_v).astype(int)
    cc_res = christoffersen_cc_test(hits, alpha=alpha)
    mf_res = mcneil_frey_es_test(losses_v, var_v, es_v, sigma=sigma_v, n_boot=n_boot, seed=seed)
    z2_res = acerbi_szekely_z2_test(losses_v, var_v, es_v, alpha=alpha, n_boot=n_boot, seed=seed)

    return {**cc_res, **mf_res, **z2_res}
