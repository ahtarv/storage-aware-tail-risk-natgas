"""Diebold-Mariano test with Fissler-Ziegel ES scoring function — DumbShit experiment.

Tests whether Storage-GJR-EVT (rolling) produces statistically better
(VaR, ES) forecasts than each benchmark, using the Fissler-Ziegel (2016)
strictly consistent joint scoring function for (VaR, ES).

Fissler-Ziegel score (Class 1, equation 5.2):
    S(VaR_t, ES_t, L_t; alpha) =
        (I_{L_t > VaR_t} - alpha) * VaR_t
        - I_{L_t > VaR_t} * L_t
        + ES_t
        + (1/ES_t) * I_{L_t > VaR_t} * (L_t - VaR_t)^2 / (2*alpha)
        - log(-ES_t)                                    [sign convention: ES > 0 means loss]

A *lower* score is better.

DM test statistic:
    d_t = S(Model_A)_t - S(Model_B)_t
    DM  = mean(d_t) / (long-run_std(d_t) / sqrt(T))

Long-run variance estimated with Newey-West (Bartlett kernel, automatic bandwidth).

We test:
    H0: E[S(benchmark)] <= E[S(proposed)]   (benchmark is at least as good)
    H1: E[S(proposed)]  <  E[S(benchmark)]  (proposed is strictly better)

One-sided p-value reported.  Positive DM stat means proposed beats benchmark.

Inputs: rolling VaR/ES arrays from experimental_models/results/rolling_backtest_q990.csv
        (but those only have summary stats — we re-run rolling estimation here
         to get the full per-day series needed for DM).

Usage
-----
    python experimental_models/diebold_mariano.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gjr_garch_storage import StorageGJRGARCH
from src.evt_gpd_es import fit_pot_gpd, conditional_var_es_and_leverage
from src.benchmarks import (
    fit_normal_garch,
    fit_student_t_gjr_garch,
    filter_plain_garch_series,
    normal_var_es,
    student_t_var_es,
    rolling_historical_simulation,
    plain_garch_evt_var_es,
)

FEATURES_CSV = ROOT / "data" / "processed" / "features_daily.csv"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_DAYS     = 1260
REFIT_FREQ      = 252
Q_LEVELS        = [0.99, 0.995]
KAPPA           = 0.25
GPD_THRESHOLD_Q = 0.90


# ---------------------------------------------------------------------------
# Fissler-Ziegel scoring function
# ---------------------------------------------------------------------------

def fissler_ziegel_score(
    var_t: np.ndarray,
    es_t: np.ndarray,
    loss_t: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Per-observation Fissler-Ziegel score.  Lower = better.

    Convention: VaR_t, ES_t > 0 (loss domain), L_t > 0.
    ES_t must be strictly positive; guarded below.
    """
    V = np.asarray(var_t,  dtype=float)
    E = np.maximum(np.asarray(es_t,   dtype=float), 1e-8)
    L = np.asarray(loss_t, dtype=float)

    hit = (L > V).astype(float)   # 1 if VaR breach

    score = (
        (hit - alpha) * V
        - hit * L
        + E
        + (1.0 / E) * hit * ((L - V) ** 2) / (2.0 * alpha)
        - np.log(E)
    )
    return score


# ---------------------------------------------------------------------------
# Newey-West long-run variance
# ---------------------------------------------------------------------------

def newey_west_variance(x: np.ndarray, max_lag: int | None = None) -> float:
    """Newey-West (1987) heteroskedasticity and autocorrelation consistent variance of mean(x)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    d = x - x.mean()
    if max_lag is None:
        max_lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    max_lag = max(1, min(max_lag, n - 1))

    gamma0 = float(np.dot(d, d) / n)
    nw_var = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_l = float(np.dot(d[lag:], d[:-lag]) / n)
        nw_var += 2.0 * weight * gamma_l

    return max(nw_var, 1e-16) / n


# ---------------------------------------------------------------------------
# DM test
# ---------------------------------------------------------------------------

def dm_test(
    score_proposed: np.ndarray,
    score_benchmark: np.ndarray,
    name_proposed: str = "Proposed",
    name_benchmark: str = "Benchmark",
) -> dict:
    """One-sided DM test: H1 = proposed has lower (better) score than benchmark."""
    d = score_benchmark - score_proposed   # positive = proposed better
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"dm_stat": np.nan, "p_onesided": np.nan, "mean_diff": np.nan, "n": n}

    mean_d  = float(np.mean(d))
    nw_var  = newey_west_variance(d)
    dm_stat = mean_d / np.sqrt(max(nw_var, 1e-16))

    # One-sided p-value: P(Z > dm_stat) under H0
    p_onesided = float(1.0 - norm.cdf(dm_stat))

    return {
        "name_proposed":  name_proposed,
        "name_benchmark": name_benchmark,
        "mean_score_proposed":  float(np.mean(score_proposed[np.isfinite(score_proposed)])),
        "mean_score_benchmark": float(np.mean(score_benchmark[np.isfinite(score_benchmark)])),
        "mean_diff":    mean_d,
        "dm_stat":      dm_stat,
        "p_onesided":   p_onesided,
        "significant":  p_onesided < 0.05,
        "n":            n,
    }


# ---------------------------------------------------------------------------
# Rolling estimation (mirrors run_rolling_comparison.py, returns full arrays)
# ---------------------------------------------------------------------------

def run_rolling(df: pd.DataFrame) -> dict:
    n      = len(df)
    n_test = n - WINDOW_DAYS
    sg_model = StorageGJRGARCH(compute_se=False)

    out = {k: {q: np.full(n_test, np.nan) for q in Q_LEVELS}
           for k in ["NG_var", "NG_es", "TG_var", "TG_es",
                     "PG_var", "PG_es", "SG_var", "SG_es"]}
    out["NG_sigma"] = np.full(n_test, np.nan)
    out["TG_sigma"] = np.full(n_test, np.nan)
    out["SG_sigma"] = np.full(n_test, np.nan)

    ng_fit = tg_fit = sg_fit = ng_gpd = sg_gpd = None

    for t in range(n_test):
        abs_t = WINDOW_DAYS + t

        if t % REFIT_FREQ == 0:
            w = df.iloc[abs_t - WINDOW_DAYS : abs_t]
            r_w    = w["log_return"].values
            rlag_w = w["r_lag"].values
            dt_w   = w["d_t"].values
            slag_w = w["s_lag"].values
            print(f"  refit t={t:4d}  [{df.iloc[abs_t-WINDOW_DAYS]['date'].date()} – {df.iloc[abs_t-1]['date'].date()}]")

            try: ng_fit = fit_normal_garch(r_w, rlag_w)
            except Exception: pass
            try: tg_fit = fit_student_t_gjr_garch(r_w, rlag_w)
            except Exception: pass
            try:
                sg_fit = sg_model.fit(r=r_w, d_t=dt_w, r_lag=rlag_w, s_lag=slag_w)
                sg_gpd = fit_pot_gpd(sg_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
            except Exception: pass
            if ng_fit is not None:
                try: ng_gpd = fit_pot_gpd(ng_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
                except Exception: pass

        win_r    = df.iloc[abs_t - WINDOW_DAYS : abs_t + 1]["log_return"].values
        win_rlag = df.iloc[abs_t - WINDOW_DAYS : abs_t + 1]["r_lag"].values
        win_dt   = df.iloc[abs_t - WINDOW_DAYS : abs_t + 1]["d_t"].values
        win_slag = df.iloc[abs_t - WINDOW_DAYS : abs_t + 1]["s_lag"].values

        if ng_fit is not None:
            try:
                mu_a, sig_a, _, _ = filter_plain_garch_series(ng_fit, win_r, win_rlag)
                mu_t_ = mu_a[-1]; sig_t_ = sig_a[-1]
                out["NG_sigma"][t] = sig_t_
                for q in Q_LEVELS:
                    v, e = normal_var_es(np.array([mu_t_]), np.array([sig_t_]), q)
                    out["NG_var"][q][t] = v[0]; out["NG_es"][q][t] = e[0]
                if ng_gpd is not None:
                    for q in Q_LEVELS:
                        v, e, _ = plain_garch_evt_var_es(np.array([mu_t_]), np.array([sig_t_]), ng_gpd, q=q, kappa=KAPPA)
                        out["PG_var"][q][t] = v[0]; out["PG_es"][q][t] = e[0]
            except Exception: pass

        if tg_fit is not None:
            try:
                mu_a, sig_a, _, _ = filter_plain_garch_series(tg_fit, win_r, win_rlag)
                mu_t_ = mu_a[-1]; sig_t_ = sig_a[-1]
                out["TG_sigma"][t] = sig_t_
                for q in Q_LEVELS:
                    v, e = student_t_var_es(np.array([mu_t_]), np.array([sig_t_]), float(tg_fit.nu), q)
                    out["TG_var"][q][t] = v[0]; out["TG_es"][q][t] = e[0]
            except Exception: pass

        if sg_fit is not None and sg_gpd is not None:
            try:
                mu_a, sig_a, _, _ = sg_model.filter_series(r=win_r, d_t=win_dt, r_lag=win_rlag, s_lag=win_slag)
                mu_t_ = mu_a[-1]; sig_t_ = sig_a[-1]
                out["SG_sigma"][t] = sig_t_
                for q in Q_LEVELS:
                    res = conditional_var_es_and_leverage(np.array([mu_t_]), np.array([sig_t_]), sg_gpd, q=q, kappa=KAPPA)
                    out["SG_var"][q][t] = res["var_t"][0]; out["SG_es"][q][t] = res["es_t"][0]
            except Exception: pass

        if (t + 1) % 1000 == 0:
            print(f"    … {t+1}/{n_test}")

    # HS — purely rolling
    hs_var_all, hs_es_all = rolling_historical_simulation(df["loss"].values, window=250)
    out["HS_var"] = {q: hs_var_all[WINDOW_DAYS:] for q in Q_LEVELS}
    out["HS_es"]  = {q: hs_es_all[WINDOW_DAYS:] for q in Q_LEVELS}

    out["losses"] = df.iloc[WINDOW_DAYS:]["loss"].values
    out["dates"]  = pd.to_datetime(df.iloc[WINDOW_DAYS:]["date"].values)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    df = df.dropna(subset=["log_return", "loss", "r_lag", "d_t", "s_lag"])
    df = df.sort_values("date").reset_index(drop=True)
    print(f"[DM] {len(df):,} rows  ({df['date'].min().date()} – {df['date'].max().date()})")

    print("[DM] Running rolling estimation for all models …")
    out    = run_rolling(df)
    losses = out["losses"]
    dates  = out["dates"]

    benchmarks = {
        "HS-250":          ("HS_var",  "HS_es"),
        "Normal-GARCH":    ("NG_var",  "NG_es"),
        "Student-t GJR":   ("TG_var",  "TG_es"),
        "Plain GARCH-EVT": ("PG_var",  "PG_es"),
    }

    all_results = []
    score_cache = {}   # cache per-day scores to avoid recomputing

    print("\n[DM] Computing Fissler-Ziegel scores and running DM tests …\n")

    for q in Q_LEVELS:
        alpha = 1.0 - q
        print(f"{'='*70}")
        print(f"q = {q}  (alpha = {alpha})")
        print(f"{'='*70}")

        sg_var = out["SG_var"][q]
        sg_es  = out["SG_es"][q]
        valid_sg = np.isfinite(sg_var) & np.isfinite(sg_es) & np.isfinite(losses)
        sg_scores = fissler_ziegel_score(sg_var, sg_es, losses, alpha)

        print(f"  Proposed model (Storage-GJR-EVT): mean FZ score = {np.nanmean(sg_scores):.6f}")

        for bname, (var_key, es_key) in benchmarks.items():
            bm_var = out[var_key][q]
            bm_es  = out[es_key][q]
            valid_bm = np.isfinite(bm_var) & np.isfinite(bm_es) & np.isfinite(losses)
            valid = valid_sg & valid_bm

            bm_scores = fissler_ziegel_score(bm_var, bm_es, losses, alpha)

            result = dm_test(
                sg_scores[valid], bm_scores[valid],
                name_proposed="Storage-GJR-EVT", name_benchmark=bname,
            )
            result["q"] = q

            sig_str = "✓ SIGNIFICANT" if result["significant"] else ""
            print(
                f"  vs {bname:<22}  "
                f"DM={result['dm_stat']:+.4f}  "
                f"p={result['p_onesided']:.4f}  "
                f"mean_diff={result['mean_diff']:+.6f}  "
                f"{sig_str}"
            )
            all_results.append(result)

    # ---- Save CSV ----
    dm_df = pd.DataFrame(all_results)
    out_csv = RESULTS_DIR / "dm_test_results.csv"
    dm_df.to_csv(out_csv, index=False)
    print(f"\nDM results saved -> {out_csv}")

    # ---- Plot: mean FZ scores per model per q ----
    fig, axes = plt.subplots(1, len(Q_LEVELS), figsize=(13, 5), sharey=False)
    colors = {
        "HS-250":          "#888888",
        "Normal-GARCH":    "#2196F3",
        "Student-t GJR":   "#FF9800",
        "Plain GARCH-EVT": "#9C27B0",
        "Storage-GJR-EVT": "#E53935",
    }

    for ax, q in zip(axes, Q_LEVELS):
        alpha = 1.0 - q
        model_scores = {}
        # Proposed
        sg_var = out["SG_var"][q]; sg_es = out["SG_es"][q]
        model_scores["Storage-GJR-EVT"] = np.nanmean(
            fissler_ziegel_score(sg_var, sg_es, losses, alpha)
        )
        for bname, (var_key, es_key) in benchmarks.items():
            bm_var = out[var_key][q]; bm_es = out[es_key][q]
            model_scores[bname] = np.nanmean(
                fissler_ziegel_score(bm_var, bm_es, losses, alpha)
            )

        names  = list(model_scores.keys())
        scores = [model_scores[n] for n in names]
        bar_colors = [colors.get(n, "#444444") for n in names]
        bars = ax.bar(range(len(names)), scores, color=bar_colors, alpha=0.8, edgecolor="white")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"Mean FZ Score  ($q={q}$)\n(lower = better)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Mean Fissler-Ziegel Score", fontsize=9)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        # Annotate bars
        for i, (bar, sc) in enumerate(zip(bars, scores)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                    f"{sc:.4f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle(
        "Fissler-Ziegel Joint (VaR, ES) Scores — Rolling-Window Estimation\n"
        "Natural Gas Henry Hub",
        fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "dm_fz_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved -> {RESULTS_DIR / 'dm_fz_scores.png'}")

    # ---- Summary table ----
    print("\n--- DM Test Summary (H1: Storage-GJR-EVT has lower FZ score) ---")
    print(f"{'Benchmark':<24} {'q':>6} {'DM stat':>9} {'p (1-sided)':>13} {'Significant?':>14}")
    print("-" * 72)
    for r in all_results:
        sig = "YES ***" if r["significant"] else "no"
        print(f"  {r['name_benchmark']:<22} {r['q']:>6}  {r['dm_stat']:>+9.4f}  {r['p_onesided']:>13.4f}  {sig:>14}")

    print("\n[DM] Done.")


if __name__ == "__main__":
    main()
