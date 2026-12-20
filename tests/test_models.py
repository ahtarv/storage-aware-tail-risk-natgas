"""Unit tests for Stage 1 GJR-GARCH-Storage, Stage 2/3 POT-GPD-ES, benchmarks, and backtests."""

from __future__ import annotations

import numpy as np

from src.backtests import (
    acerbi_szekely_z2_test,
    christoffersen_cc_test,
    kupiec_uc_test,
    mcneil_frey_es_test,
)
from src.benchmarks import (
    fit_normal_garch,
    fit_student_t_gjr_garch,
    normal_var_es,
    rolling_historical_simulation,
    student_t_var_es,
)
from src.evt_gpd_es import conditional_var_es_and_leverage, evt_var_es, fit_pot_gpd
from src.gjr_garch_storage import StorageGJRGARCH


def _simulate_storage_gjr(n: int = 1500, seed: int = 123):
    rng = np.random.default_rng(seed)
    d_t = np.arange(n) % 252
    s_lag = np.sin(2.0 * np.pi * np.arange(n) / 100.0) + 0.4 * rng.standard_normal(n)

    r = np.zeros(n)
    eps = np.zeros(n)
    sigma2 = np.full(n, 0.0008)
    z = rng.standard_t(df=5, size=n) / np.sqrt(5.0 / 3.0)

    omega, alpha, gamma, beta, theta = 1e-4, 0.08, 0.05, 0.80, 2e-4
    for t in range(1, n):
        ind = 1.0 if eps[t - 1] < 0 else 0.0
        sigma2[t] = (
            omega
            + (alpha + gamma * ind) * eps[t - 1] ** 2
            + beta * sigma2[t - 1]
            + theta * max(0.0, -s_lag[t])
        )
        mu_t = 0.0002 + 0.001 * np.cos(2 * np.pi * d_t[t] / 252.0) + 0.05 * r[t - 1] - 0.0005 * s_lag[t]
        eps[t] = np.sqrt(sigma2[t]) * z[t]
        r[t] = mu_t + eps[t]

    r_lag = np.roll(r, 1)
    r_lag[0] = 0.0
    return r[10:], d_t[10:], r_lag[10:], s_lag[10:]


def test_storage_gjr_garch_and_evt_pipeline():
    r, d_t, r_lag, s_lag = _simulate_storage_gjr(1200)
    model = StorageGJRGARCH(compute_se=True)
    res = model.fit(r, d_t, r_lag, s_lag)

    assert res.sigma_hat.shape == r.shape
    assert np.all(res.sigma_hat > 0)
    assert np.all(np.isfinite(res.z))
    assert np.isfinite(res.loglik)

    gpd = fit_pot_gpd(res.ell, threshold_quantile=0.90)
    assert gpd.xi > -0.5 and gpd.xi < 1.0
    assert gpd.beta > 0.0

    var99, es99 = evt_var_es(gpd, 0.99)
    assert es99 > var99 > gpd.threshold

    out = conditional_var_es_and_leverage(res.mu_hat, res.sigma_hat, gpd, q=0.99, kappa=0.25)
    assert np.all(out["es_t"] >= out["var_t"])
    assert np.all(out["l_max_t"] > 0)


def test_benchmarks_and_backtests():
    r, _, r_lag, _ = _simulate_storage_gjr(800, seed=99)
    norm_fit = fit_normal_garch(r, r_lag)
    t_fit = fit_student_t_gjr_garch(r, r_lag)

    v_n, es_n = normal_var_es(norm_fit.mu_hat, norm_fit.sigma_hat, 0.99)
    v_t, es_t = student_t_var_es(t_fit.mu_hat, t_fit.sigma_hat, t_fit.nu or 6.0, 0.99)
    v_hs, es_hs = rolling_historical_simulation(-r, window=250, q=0.99)

    assert np.all(es_n > v_n)
    assert np.all(es_t > v_t)
    assert np.all(es_hs[250:] >= v_hs[250:])

    hits = ((-r) > v_t).astype(int)
    uc = kupiec_uc_test(hits, 0.01)
    cc = christoffersen_cc_test(hits, 0.01)
    mf = mcneil_frey_es_test(-r, v_t, es_t, sigma=t_fit.sigma_hat, n_boot=300)
    z2 = acerbi_szekely_z2_test(-r, v_t, es_t, alpha=0.01, n_boot=300)

    assert 0.0 <= uc["p_uc"] <= 1.0
    assert 0.0 <= cc["p_cc"] <= 1.0
    assert np.isfinite(z2["z2_stat"])
    assert "mf_p_onesided" in mf
