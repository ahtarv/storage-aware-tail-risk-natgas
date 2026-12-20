"""
Subsample backtest (2013-2026, storage-active period) and high-deficit
Diebold-Mariano test (s_lag < -1) for t-Asym-Storage-EVT vs Student-t GJR.

Outputs results to experimental_models/results/subsample_deficit_results.txt
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm as norm_dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experimental_models.student_t_asym_storage_gjr import StudentTAsymStorageGJR
from src.evt_gpd_es import fit_pot_gpd, conditional_var_es_and_leverage
from src.benchmarks import fit_student_t_gjr_garch, filter_plain_garch_series, student_t_var_es
from src.backtests import evaluate_model_backtests

FEATURES_CSV = ROOT / "data" / "processed" / "features_daily.csv"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 1260; REFIT = 252; Q = 0.99; ALPHA = 0.01; KAPPA = 0.25; GPD_Q = 0.90


def fz_score(var_t, es_t, loss_t, alpha):
    """Patton-Ziegel-Chen (2019) / Fissler-Ziegel (2016) zero-homogeneous joint (VaR, ES) score."""
    V = np.asarray(var_t, dtype=float)
    E = np.maximum(np.asarray(es_t, dtype=float), 1e-6)
    L = np.asarray(loss_t, dtype=float)
    hit = (L > V).astype(float)
    return (hit * (L - V)) / (alpha * E) + (V / E) + np.log(E) - 1.0


def newey_west_dm(s_new, s_bm):
    d = s_bm - s_new; d = d[np.isfinite(d)]; n = len(d)
    if n < 10: return np.nan, np.nan
    ml = max(1, int(np.floor(4*(n/100)**(2/9))))
    dc = d - d.mean()
    nw = float(np.dot(dc, dc) / n)
    for lag in range(1, ml+1):
        nw += 2*(1-lag/(ml+1)) * float(np.dot(dc[lag:], dc[:-lag]) / n)
    dm_stat = d.mean() / np.sqrt(max(nw, 1e-16) / n)
    return float(dm_stat), float(1 - norm_dist.cdf(dm_stat))


def main():
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    df = df.dropna(subset=["log_return","loss","r_lag","d_t","s_lag"]).sort_values("date").reset_index(drop=True)
    n = len(df); n_test = n - WINDOW

    ta_model = StudentTAsymStorageGJR()
    ta_var = np.full(n_test, np.nan)
    ta_es  = np.full(n_test, np.nan)
    tg_var = np.full(n_test, np.nan)
    tg_es  = np.full(n_test, np.nan)
    ta_sigma = np.full(n_test, np.nan)
    tg_sigma = np.full(n_test, np.nan)
    ta_gpd = None; tg_fit = None

    for t in range(0, n_test, REFIT):
        abs_t = WINDOW + t
        b_end = min(n_test, t + REFIT)
        abs_end = WINDOW + b_end
        w = df.iloc[abs_t - WINDOW : abs_t]
        print(f"  refit t={t:4d}  {df.iloc[abs_t - WINDOW]['date'].date()} - {df.iloc[abs_t - 1]['date'].date()}")
        try:
            ta_fit = ta_model.fit(r=w.log_return.values, d_t=w.d_t.values,
                                  r_lag=w.r_lag.values, s_lag=w.s_lag.values)
            ta_gpd = fit_pot_gpd(ta_fit.ell, threshold_quantile=GPD_Q)
        except Exception as e: print(f"    TA fail: {e}")
        try:
            tg_fit = fit_student_t_gjr_garch(w.log_return.values, w.r_lag.values)
        except Exception as e: print(f"    TG fail: {e}")

        blk = df.iloc[abs_t:abs_end]
        if ta_model.result_ is not None and ta_gpd is not None:
            try:
                mu_a, sig_a, _, _ = ta_model.filter_series(
                    r=blk.log_return.values, d_t=blk.d_t.values,
                    r_lag=blk.r_lag.values, s_lag=blk.s_lag.values
                )
                ta_sigma[t:b_end] = sig_a
                res = conditional_var_es_and_leverage(mu_a, sig_a, ta_gpd, q=Q, kappa=KAPPA)
                ta_var[t:b_end] = res["var_t"]; ta_es[t:b_end] = res["es_t"]
            except Exception as e:
                print(f"    TA filter fail: {e}")
        if tg_fit is not None:
            try:
                mu_a, sig_a, _, _ = filter_plain_garch_series(
                    tg_fit, blk.log_return.values, blk.r_lag.values
                )
                tg_sigma[t:b_end] = sig_a
                v, e = student_t_var_es(mu_a, sig_a, float(tg_fit.nu), Q)
                tg_var[t:b_end] = v; tg_es[t:b_end] = e
            except Exception as e:
                print(f"    TG filter fail: {e}")

    dates  = pd.to_datetime(df.iloc[WINDOW:]["date"].values)
    losses = df.iloc[WINDOW:]["loss"].values
    s_lags = df.iloc[WINDOW:]["s_lag"].values

    lines = []

    # --- 2013-2026 subsample backtest ---
    mask_2013 = dates >= pd.Timestamp("2013-01-01")
    lines.append(f"\n=== 2013-2026 Subsample Backtest (storage-active, n={mask_2013.sum()}) ===")
    lines.append(f"{'Model':<26} {'Exc.Rate':>9} {'p_uc':>8} {'p_cc':>8} {'MF_p':>8} {'Z2_p':>8}")
    lines.append("-" * 70)
    for name, v, e, sig in [("t-Asym-Storage-EVT", ta_var, ta_es, ta_sigma),
                            ("Student-t GJR",      tg_var, tg_es, tg_sigma)]:
        valid = mask_2013 & np.isfinite(v) & np.isfinite(e) & np.isfinite(losses)
        bt = evaluate_model_backtests(losses[valid], v[valid], e[valid], alpha=ALPHA, sigma=sig[valid], n_boot=1000)
        lines.append(
            f"  {name:<24} {bt['exceedance_rate']:>9.4f} {bt['p_uc']:>8.4f} "
            f"{bt['p_cc']:>8.4f} {bt['mf_p_onesided']:>8.4f} {bt['z2_p_twosided']:>8.4f}"
        )

    # --- High-deficit DM test ---
    mask_def = (s_lags < -1.0) & np.isfinite(ta_var) & np.isfinite(tg_var) & np.isfinite(losses)
    lines.append(f"\n=== High-Deficit Regime DM Test (s_lag < -1,  n={mask_def.sum()}) ===")
    sc_ta = fz_score(ta_var[mask_def], ta_es[mask_def], losses[mask_def], ALPHA)
    sc_tg = fz_score(tg_var[mask_def], tg_es[mask_def], losses[mask_def], ALPHA)
    dm_stat, dm_p = newey_west_dm(sc_ta, sc_tg)
    lines.append(f"  Mean FZ (t-Asym-Storage-EVT): {np.nanmean(sc_ta):.6f}")
    lines.append(f"  Mean FZ (Student-t GJR):       {np.nanmean(sc_tg):.6f}")
    lines.append(f"  DM stat: {dm_stat:+.4f}   p (1-sided): {dm_p:.4f}")
    if dm_p < 0.05:
        lines.append("  -> t-Asym-Storage-EVT SIGNIFICANTLY BETTER in deficit regime")
    else:
        lines.append("  -> No significant difference in deficit regime")

    # --- High-volatility non-deficit placebo DM test (addresses conditionality critique) ---
    mask_nondef = mask_2013 & (s_lags >= 0.0) & np.isfinite(ta_var) & np.isfinite(tg_var) & np.isfinite(losses) & np.isfinite(tg_sigma)
    if mask_nondef.sum() > 50:
        n_def = int(mask_def.sum())
        nondef_idx = np.where(mask_nondef)[0]
        # Top-N highest Student-t GJR conditional volatility days when storage is in surplus/neutral
        top_k = min(n_def, len(nondef_idx))
        high_vol_idx = nondef_idx[np.argsort(tg_sigma[nondef_idx])[-top_k:]]
        high_vol_idx = np.sort(high_vol_idx)
        sc_ta_p = fz_score(ta_var[high_vol_idx], ta_es[high_vol_idx], losses[high_vol_idx], ALPHA)
        sc_tg_p = fz_score(tg_var[high_vol_idx], tg_es[high_vol_idx], losses[high_vol_idx], ALPHA)
        dm_p_stat, dm_p_val = newey_west_dm(sc_ta_p, sc_tg_p)
        lines.append(f"\n=== Placebo Split: High-Volatility Non-Deficit Days (s_lag >= 0, n={top_k}) ===")
        lines.append(f"  Mean FZ (t-Asym-Storage-EVT): {np.nanmean(sc_ta_p):.6f}")
        lines.append(f"  Mean FZ (Student-t GJR):       {np.nanmean(sc_tg_p):.6f}")
        lines.append(f"  DM stat: {dm_p_stat:+.4f}   p (1-sided): {dm_p_val:.4f}")

    # --- Full-period DM for reference ---
    mask_full = np.isfinite(ta_var) & np.isfinite(tg_var) & np.isfinite(losses)
    sc_ta_f = fz_score(ta_var[mask_full], ta_es[mask_full], losses[mask_full], ALPHA)
    sc_tg_f = fz_score(tg_var[mask_full], tg_es[mask_full], losses[mask_full], ALPHA)
    dm_full, p_full = newey_west_dm(sc_ta_f, sc_tg_f)
    lines.append(f"\n=== Full-Period DM (reference, n={mask_full.sum()}) ===")
    lines.append(f"  DM stat: {dm_full:+.4f}   p: {p_full:.4f}")

    out = "\n".join(lines)
    print(out)
    out_path = RESULTS_DIR / "subsample_deficit_results.txt"
    out_path.write_text(out)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
