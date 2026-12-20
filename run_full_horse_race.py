"""Full 6-model horse race — rolling backtest + Diebold-Mariano test.

Models
------
1. HS-250                   : Historical Simulation rolling 250-day window
2. Normal-GARCH             : AR(1)-GARCH(1,1) + Normal innovations
3. Student-t GJR            : AR(1)-GJR-GARCH(1,1) + Student-t innovations
4. Plain GARCH-EVT          : Normal-GARCH + POT-GPD tail
5. Storage-GJR-EVT          : Gaussian GJR + asymmetric storage + POT-GPD  [original proposed]
6. t-Asym-Storage-EVT       : Student-t GJR + asymmetric storage + POT-GPD  [new best]

All parametric models use rolling re-estimation:
  - Window  : 1260 trading days (~5 years)
  - Re-fit  : every 252 days (~1 year)

Outputs (all in experimental_models/results/)
-----------------------------------
  horse_race_backtest_q990.csv / _q995.csv   — coverage stats for all 6 models
  horse_race_dm_results.csv                  — DM tests: model 6 vs every other
  horse_race_es_comparison.png               — conditional ES timeseries
  horse_race_exceedance_rate.png             — rolling 252-day breach rate
  horse_race_fz_scores.png                   — bar chart of mean FZ scores
  horse_race_params_log.csv                  — fitted params at each refit point for model 6

Usage
-----
    python experimental_models/run_full_horse_race.py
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
from src.backtests import evaluate_model_backtests
from experimental_models.student_t_asym_storage_gjr import StudentTAsymStorageGJR

FEATURES_CSV = ROOT / "data" / "processed" / "features_daily.csv"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_DAYS     = 1260
REFIT_FREQ      = 252
Q_LEVELS        = [0.99, 0.995]
KAPPA           = 0.25
GPD_THRESHOLD_Q = 0.90
N_BOOT          = 2000

COLORS = {
    "HS-250":             "#888888",
    "Normal-GARCH":       "#2196F3",
    "Student-t GJR":      "#FF9800",
    "Plain GARCH-EVT":    "#9C27B0",
    "Storage-GJR-EVT":   "#E53935",
    "t-Asym-Storage-EVT": "#00897B",
}
LINESTYLES = {
    "HS-250":             "--",
    "Normal-GARCH":       "-.",
    "Student-t GJR":      ":",
    "Plain GARCH-EVT":    (0, (3, 1, 1, 1)),
    "Storage-GJR-EVT":   (0, (5, 2)),
    "t-Asym-Storage-EVT": "-",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["log_return", "loss", "r_lag", "d_t", "s_lag"])
    return df.sort_values("date").reset_index(drop=True)


def newey_west_var(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0: return np.nan
    d = x - x.mean()
    ml = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    nw = float(np.dot(d, d) / n)
    for lag in range(1, ml + 1):
        w = 1.0 - lag / (ml + 1.0)
        nw += 2.0 * w * float(np.dot(d[lag:], d[:-lag]) / n)
    return max(nw, 1e-16) / n


def fz_score(var_t, es_t, loss_t, alpha):
    V = np.asarray(var_t, dtype=float)
    E = np.maximum(np.asarray(es_t,  dtype=float), 1e-8)
    L = np.asarray(loss_t, dtype=float)
    hit = (L > V).astype(float)
    return (hit - alpha) * V - hit * L + E + (1.0 / E) * hit * (L - V)**2 / (2*alpha) - np.log(E)


def dm_test(score_new, score_bm):
    d = score_bm - score_new
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10: return np.nan, np.nan
    dm = np.mean(d) / np.sqrt(newey_west_var(d))
    return float(dm), float(1.0 - norm.cdf(dm))


def print_table(title, rows):
    if not rows: return
    keys = list(rows[0].keys())
    def _f(v): return f"{v:.4f}" if isinstance(v, float) else str(v)
    cw = {k: max(len(k), max(len(_f(r[k])) for r in rows)) for k in keys}
    h  = "  ".join(f"{k:<{cw[k]}}" for k in keys)
    print(f"\n{'='*len(h)}\n{title}\n{'='*len(h)}")
    print(h)
    print("  ".join("-"*cw[k] for k in keys))
    for r in rows:
        print("  ".join(f"{_f(r[k]):<{cw[k]}}" for k in keys))


# ---------------------------------------------------------------------------
# Rolling estimation engine
# ---------------------------------------------------------------------------

def run_rolling(df: pd.DataFrame) -> dict:
    n      = len(df)
    n_test = n - WINDOW_DAYS
    print(f"  Burn-in : {WINDOW_DAYS:,}  |  Test : {n_test:,}  |  Re-fits : ~{n_test//REFIT_FREQ}")

    keys = ["HS", "NG", "TG", "PG", "SG", "TA"]
    out  = {k: {q: np.full(n_test, np.nan) for q in Q_LEVELS} for k in ["var_"+k for k in keys] + ["es_"+k for k in keys]}
    for k in ["NG", "TG", "SG", "TA"]:
        out[f"sig_{k}"] = np.full(n_test, np.nan)

    sg_model = StorageGJRGARCH(compute_se=False)
    ta_model = StudentTAsymStorageGJR()

    ng_fit = tg_fit = sg_fit = ta_fit = None
    ng_gpd = sg_gpd = ta_gpd = None
    param_log = []

    for t in range(n_test):
        abs_t = WINDOW_DAYS + t

        if t % REFIT_FREQ == 0:
            w      = df.iloc[abs_t - WINDOW_DAYS : abs_t]
            r_w    = w["log_return"].values
            rlag_w = w["r_lag"].values
            dt_w   = w["d_t"].values
            slag_w = w["s_lag"].values
            refit_date = df.iloc[abs_t]["date"]
            print(f"  refit t={t:4d}  [{df.iloc[abs_t-WINDOW_DAYS]['date'].date()} "
                  f"– {df.iloc[abs_t-1]['date'].date()}]  → {refit_date.date()}")

            try: ng_fit = fit_normal_garch(r_w, rlag_w)
            except Exception as e: print(f"    NG failed: {e}")

            try: tg_fit = fit_student_t_gjr_garch(r_w, rlag_w)
            except Exception as e: print(f"    TG failed: {e}")

            try:
                sg_fit = sg_model.fit(r=r_w, d_t=dt_w, r_lag=rlag_w, s_lag=slag_w)
                sg_gpd = fit_pot_gpd(sg_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
            except Exception as e: print(f"    SG failed: {e}")

            try:
                ta_fit = ta_model.fit(r=r_w, d_t=dt_w, r_lag=rlag_w, s_lag=slag_w)
                ta_gpd = fit_pot_gpd(ta_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
                param_log.append({
                    "refit_date": refit_date,
                    "converged":  ta_fit.converged,
                    "loglik":     ta_fit.loglik,
                    "nu":         ta_fit.nu,
                    "theta_p":    ta_fit.params[11],
                    "theta_n":    ta_fit.params[12],
                    "gpd_xi":     ta_gpd.xi,
                    "gpd_beta":   ta_gpd.beta,
                })
            except Exception as e: print(f"    TA failed: {e}")

            if ng_fit is not None:
                try: ng_gpd = fit_pot_gpd(ng_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
                except Exception: pass

        # --- one-step-ahead filter ---
        sl = abs_t - WINDOW_DAYS
        win_r    = df.iloc[sl:abs_t+1]["log_return"].values
        win_rlag = df.iloc[sl:abs_t+1]["r_lag"].values
        win_dt   = df.iloc[sl:abs_t+1]["d_t"].values
        win_slag = df.iloc[sl:abs_t+1]["s_lag"].values

        # Normal-GARCH
        if ng_fit is not None:
            try:
                mu_a, sig_a, _, _ = filter_plain_garch_series(ng_fit, win_r, win_rlag)
                mu_, s_ = mu_a[-1], sig_a[-1]
                out["sig_NG"][t] = s_
                for q in Q_LEVELS:
                    v, e = normal_var_es(np.array([mu_]), np.array([s_]), q)
                    out["var_NG"][q][t] = v[0]; out["es_NG"][q][t] = e[0]
                if ng_gpd is not None:
                    for q in Q_LEVELS:
                        v, e, _ = plain_garch_evt_var_es(np.array([mu_]), np.array([s_]), ng_gpd, q=q, kappa=KAPPA)
                        out["var_PG"][q][t] = v[0]; out["es_PG"][q][t] = e[0]
            except Exception: pass

        # Student-t GJR
        if tg_fit is not None:
            try:
                mu_a, sig_a, _, _ = filter_plain_garch_series(tg_fit, win_r, win_rlag)
                mu_, s_ = mu_a[-1], sig_a[-1]
                out["sig_TG"][t] = s_
                for q in Q_LEVELS:
                    v, e = student_t_var_es(np.array([mu_]), np.array([s_]), float(tg_fit.nu), q)
                    out["var_TG"][q][t] = v[0]; out["es_TG"][q][t] = e[0]
            except Exception: pass

        # Storage-GJR-EVT (Gaussian, symmetric)
        if sg_fit is not None and sg_gpd is not None:
            try:
                mu_a, sig_a, _, _ = sg_model.filter_series(r=win_r, d_t=win_dt, r_lag=win_rlag, s_lag=win_slag)
                mu_, s_ = mu_a[-1], sig_a[-1]
                out["sig_SG"][t] = s_
                for q in Q_LEVELS:
                    res = conditional_var_es_and_leverage(np.array([mu_]), np.array([s_]), sg_gpd, q=q, kappa=KAPPA)
                    out["var_SG"][q][t] = res["var_t"][0]; out["es_SG"][q][t] = res["es_t"][0]
            except Exception: pass

        # t-Asym-Storage-EVT  [new best model]
        if ta_fit is not None and ta_gpd is not None:
            try:
                mu_a, sig_a, _, _ = ta_model.filter_series(r=win_r, d_t=win_dt, r_lag=win_rlag, s_lag=win_slag)
                mu_, s_ = mu_a[-1], sig_a[-1]
                out["sig_TA"][t] = s_

                # --- VaR/ES: Student-t parametric ---
                var_t_st, es_t_st = ta_fit_var_es = ta_model.result_.params, None
                vt, et = ta_model.var_es_student_t(np.array([mu_]), np.array([s_]), 0.99)  # placeholder
                for q in Q_LEVELS:
                    vt, et = ta_model.var_es_student_t(np.array([mu_]), np.array([s_]), q)
                    out["var_TA"][q][t] = vt[0]; out["es_TA"][q][t] = et[0]

                # --- ALSO store EVT-based ES (use ta_gpd on top of Student-t vol) ---
                # This gives the full three-stage version; store in separate arrays
                for q in Q_LEVELS:
                    res = conditional_var_es_and_leverage(np.array([mu_]), np.array([s_]), ta_gpd, q=q, kappa=KAPPA)
                    # Overwrite with EVT version — strictly more conservative in the tail
                    out["var_TA"][q][t] = res["var_t"][0]
                    out["es_TA"][q][t]  = res["es_t"][0]
            except Exception: pass

        if (t + 1) % 1000 == 0:
            print(f"    … {t+1}/{n_test}")

    # HS — purely rolling, no re-fit
    hs_v, hs_e = rolling_historical_simulation(df["loss"].values, window=250)
    for q in Q_LEVELS:
        out["var_HS"][q] = hs_v[WINDOW_DAYS:]
        out["es_HS"][q]  = hs_e[WINDOW_DAYS:]

    out["losses"]    = df.iloc[WINDOW_DAYS:]["loss"].values
    out["dates"]     = pd.to_datetime(df.iloc[WINDOW_DAYS:]["date"].values)
    out["param_log"] = param_log
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    df = load_features(FEATURES_CSV)
    print(f"[horse_race] {len(df):,} rows  ({df['date'].min().date()} – {df['date'].max().date()})")

    print("[horse_race] Rolling estimation …")
    out    = run_rolling(df)
    losses = out["losses"]
    dates  = out["dates"]

    # Save parameter log
    if out["param_log"]:
        pd.DataFrame(out["param_log"]).to_csv(RESULTS_DIR / "horse_race_params_log.csv", index=False)
        print(f"  Param log saved.")

    model_keys = {
        "HS-250":             ("var_HS",  "es_HS",  None),
        "Normal-GARCH":       ("var_NG",  "es_NG",  "sig_NG"),
        "Student-t GJR":      ("var_TG",  "es_TG",  "sig_TG"),
        "Plain GARCH-EVT":    ("var_PG",  "es_PG",  "sig_NG"),
        "Storage-GJR-EVT":   ("var_SG",  "es_SG",  "sig_SG"),
        "t-Asym-Storage-EVT": ("var_TA",  "es_TA",  "sig_TA"),
    }

    # ===========================================================
    # Coverage backtests
    # ===========================================================
    print("\n[horse_race] Running coverage backtests …")
    all_tables = {q: [] for q in Q_LEVELS}

    for mname, (vk, ek, sk) in model_keys.items():
        for q in Q_LEVELS:
            vq = out[vk][q]; eq = out[ek][q]
            sq = out[sk] if sk else None
            valid = np.isfinite(vq) & np.isfinite(eq) & np.isfinite(losses)
            L = losses[valid]; V = vq[valid]; E = eq[valid]
            S = sq[valid] if sq is not None else None
            res = evaluate_model_backtests(L, V, E, alpha=1-q, sigma=S, n_boot=N_BOOT)
            all_tables[q].append({
                "Model":    mname,
                "Exc.Rate": res["exceedance_rate"],
                "Nominal":  1.0 - q,
                "LR_uc":    res["lr_uc"],
                "p_uc":     res["p_uc"],
                "LR_cc":    res["lr_cc"],
                "p_cc":     res["p_cc"],
                "MF_t":     res["mf_t_stat"],
                "MF_p":     res["mf_p_onesided"],
                "Z2":       res["z2_stat"],
                "Z2_p":     res["z2_p_twosided"],
            })

    for q in Q_LEVELS:
        print_table(f"Horse Race — q={q}  (alpha={1-q:.3f})", all_tables[q])
        pd.DataFrame(all_tables[q]).to_csv(
            RESULTS_DIR / f"horse_race_backtest_q{int(q*1000)}.csv", index=False
        )

    # ===========================================================
    # Diebold-Mariano: t-Asym-Storage-EVT vs all others
    # ===========================================================
    print("\n[horse_race] Diebold-Mariano tests (t-Asym-Storage-EVT vs each benchmark) …")
    dm_rows = []
    for q in Q_LEVELS:
        alpha = 1.0 - q
        ta_v = out["var_TA"][q]; ta_e = out["es_TA"][q]
        ta_scores = fz_score(ta_v, ta_e, losses, alpha)

        print(f"\n  q={q}  mean FZ (t-Asym-Storage-EVT) = {np.nanmean(ta_scores):.6f}")
        for mname, (vk, ek, _) in model_keys.items():
            if mname == "t-Asym-Storage-EVT": continue
            bm_v = out[vk][q]; bm_e = out[ek][q]
            bm_scores = fz_score(bm_v, bm_e, losses, alpha)
            valid = np.isfinite(ta_scores) & np.isfinite(bm_scores)
            dm, p = dm_test(ta_scores[valid], bm_scores[valid])
            sig = "✓ SIGNIFICANT" if (np.isfinite(p) and p < 0.05) else ""
            print(f"    vs {mname:<24}  DM={dm:+.4f}  p={p:.4f}  {sig}")
            dm_rows.append({"q": q, "benchmark": mname, "dm_stat": dm, "p_onesided": p,
                            "mean_fz_new": np.nanmean(ta_scores), "mean_fz_bm": np.nanmean(bm_scores)})

    pd.DataFrame(dm_rows).to_csv(RESULTS_DIR / "horse_race_dm_results.csv", index=False)
    print(f"\n  DM results saved.")

    # ===========================================================
    # Plot 1: Conditional ES comparison (q=0.99)
    # ===========================================================
    q_plot = 0.99
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.fill_between(dates, 0, losses, alpha=0.12, color="#444", label="Actual loss $L_t$")
    for mname, (vk, ek, _) in model_keys.items():
        eq = out[ek][q_plot]
        lw = 2.4 if mname == "t-Asym-Storage-EVT" else 1.2
        ax.plot(dates, eq, color=COLORS[mname], linestyle=LINESTYLES[mname],
                linewidth=lw, label=mname)
    ax.set_title(f"Conditional ES — All 6 Models  ($q={q_plot}$)\nRolling 5-yr window, annual refit",
                 fontsize=11, fontweight="bold")
    ax.set_ylabel(f"$ES_{{q,t}}$", fontsize=10)
    ax.set_xlabel("Date", fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "horse_race_es_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ===========================================================
    # Plot 2: Rolling exceedance rates
    # ===========================================================
    fig, axes = plt.subplots(len(Q_LEVELS), 1, figsize=(16, 9), sharex=True)
    for ax_i, q in enumerate(Q_LEVELS):
        ax = axes[ax_i]
        alpha = 1.0 - q
        for mname, (vk, ek, _) in model_keys.items():
            vq   = out[vk][q]
            hits = (losses > vq).astype(float)
            roll = pd.Series(hits).rolling(252, min_periods=60).mean().values
            lw = 2.2 if mname == "t-Asym-Storage-EVT" else 1.1
            ax.plot(dates, roll, color=COLORS[mname], linestyle=LINESTYLES[mname],
                    linewidth=lw, label=mname)
        ax.axhline(alpha, color="black", linewidth=1.2, linestyle="--", label=f"Nominal {alpha}")
        ax.set_ylabel(f"Rolling breach rate\n($q={q}$)", fontsize=9)
        ax.legend(fontsize=7, ncol=3, loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_title(f"252-Day Rolling VaR Breach Rate  ($q={q}$)", fontsize=10)
    axes[-1].set_xlabel("Date", fontsize=10)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Rolling VaR Exceedance Rate — 6-Model Horse Race", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "horse_race_exceedance_rate.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ===========================================================
    # Plot 3: Mean FZ scores bar chart
    # ===========================================================
    fig, axes = plt.subplots(1, len(Q_LEVELS), figsize=(13, 5))
    for ax, q in zip(axes, Q_LEVELS):
        alpha = 1.0 - q
        names, scores_mean = [], []
        for mname, (vk, ek, _) in model_keys.items():
            vq = out[vk][q]; eq = out[ek][q]
            names.append(mname)
            scores_mean.append(float(np.nanmean(fz_score(vq, eq, losses, alpha))))
        bar_colors = [COLORS[n] for n in names]
        bars = ax.bar(range(len(names)), scores_mean, color=bar_colors, alpha=0.85, edgecolor="white")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
        ax.set_title(f"Mean FZ Score  ($q={q}$)\nlower = better", fontsize=10, fontweight="bold")
        ax.set_ylabel("Mean Fissler-Ziegel Score", fontsize=9)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        for bar, sc in zip(bars, scores_mean):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f"{sc:.4f}", ha="center", va="bottom", fontsize=6.5)
    fig.suptitle("Fissler-Ziegel Joint (VaR, ES) Scores — 6-Model Horse Race\nNatural Gas Henry Hub",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "horse_race_fz_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[horse_race] All outputs saved to {RESULTS_DIR}")
    print("[horse_race] Done.")


if __name__ == "__main__":
    main()
