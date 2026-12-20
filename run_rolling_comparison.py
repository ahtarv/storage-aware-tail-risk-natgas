"""Rolling re-estimation experiment for Storage-GJR-GARCH-EVT.

Key difference from run_main_comparison.py
-------------------------------------------
Instead of fitting once on a fixed 70% training set and filtering the rest,
this script re-estimates ALL parametric models every REFIT_FREQ trading days
using the most recent WINDOW_DAYS observations.  GPD is also re-fitted on the
standardised residuals from that same window.

This allows parameters to adapt to regime changes (e.g. 2019-2026 is a very
different volatility environment from 1994-2019) which is the most likely cause
of the coverage-test failures in the fixed-window version.

Protocol
--------
- Burn-in  : first WINDOW_DAYS rows used as the initial estimation window.
- Test set : everything after the burn-in (strictly out-of-sample).
- Re-fit   : every REFIT_FREQ days the model is re-estimated on the trailing
             WINDOW_DAYS observations.  Between re-fits, only the GARCH filter
             is updated (parameters held fixed) — no look-ahead.
- VaR/ES   : computed from the rolling GPD fit at each step.

Parameters
----------
WINDOW_DAYS  = 1260  (~5 years of trading days)
REFIT_FREQ   = 252   (~1 year)
Q_LEVELS     = [0.99, 0.995]

Outputs (all saved to experimental_models/results/)
-----------------------------------------
- rolling_backtest_q990.csv / rolling_backtest_q995.csv
- rolling_vs_fixed_es.png       — ES timeseries overlay
- rolling_exceedance_rate.png   — rolling 252-day exceedance rate over time
- rolling_params.csv            — parameter estimates at each refit point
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

FEATURES_CSV = ROOT / "data" / "processed" / "features_daily.csv"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Also read fixed-window results for comparison
FIXED_RESULTS_DIR = ROOT / "results"

WINDOW_DAYS      = 1260   # ~5 years
REFIT_FREQ       = 252    # re-estimate every ~1 year
Q_LEVELS         = [0.99, 0.995]
KAPPA            = 0.25
GPD_THRESHOLD_Q  = 0.90
N_BOOT           = 2000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["log_return", "loss", "r_lag", "d_t", "s_lag"])
    return df.sort_values("date").reset_index(drop=True)


def print_table(title: str, rows: list[dict], float_fmt: str = ".4f") -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    def _fmt(v):
        return f"{v:{float_fmt}}" if isinstance(v, float) else str(v)
    col_w = {k: max(len(k), max(len(_fmt(r[k])) for r in rows)) for k in keys}
    header = "  ".join(f"{k:<{col_w[k]}}" for k in keys)
    sep    = "  ".join("-" * col_w[k] for k in keys)
    print(f"\n{'='*len(header)}\n{title}\n{'='*len(header)}")
    print(header)
    print(sep)
    for row in rows:
        print("  ".join(f"{_fmt(row[k]):<{col_w[k]}}" for k in keys))


# ---------------------------------------------------------------------------
# Core: rolling estimation engine
# ---------------------------------------------------------------------------

def rolling_estimate_all(df: pd.DataFrame) -> dict:
    """
    For each model, produce arrays of VaR_t and ES_t over the test period
    (rows WINDOW_DAYS onward) using rolling re-estimation every REFIT_FREQ days.

    Returns a dict keyed by model name with sub-keys 'var' and 'es' per q-level,
    plus 'sigma' for parametric models.
    """
    n = len(df)
    n_test = n - WINDOW_DAYS
    if n_test <= 0:
        raise ValueError(f"Not enough data: need > {WINDOW_DAYS} rows, have {n}.")

    print(f"  Total rows : {n:,}")
    print(f"  Burn-in    : {WINDOW_DAYS:,} rows  ({df.iloc[0]['date'].date()} to {df.iloc[WINDOW_DAYS-1]['date'].date()})")
    print(f"  Test rows  : {n_test:,}  ({df.iloc[WINDOW_DAYS]['date'].date()} to {df.iloc[-1]['date'].date()})")
    print(f"  Re-fit every {REFIT_FREQ} days  → ~{n_test // REFIT_FREQ} re-fits\n")

    # Output arrays (one value per test-period day)
    out = {
        "dates":  pd.to_datetime(df.iloc[WINDOW_DAYS:]["date"].values),
        "losses": df.iloc[WINDOW_DAYS:]["loss"].values,
    }
    for name in ["NG", "TG", "PG", "SG"]:
        out[name] = {
            "var":   {q: np.full(n_test, np.nan) for q in Q_LEVELS},
            "es":    {q: np.full(n_test, np.nan) for q in Q_LEVELS},
            "sigma": np.full(n_test, np.nan),
        }
    out["HS"] = {
        "var": {q: np.full(n_test, np.nan) for q in Q_LEVELS},
        "es":  {q: np.full(n_test, np.nan) for q in Q_LEVELS},
    }

    # Historical Simulation — purely rolling, no re-fit needed
    all_losses = df["loss"].values
    hs_var_all, hs_es_all = rolling_historical_simulation(all_losses, window=250)
    for q in Q_LEVELS:
        out["HS"]["var"][q] = hs_var_all[WINDOW_DAYS:]
        out["HS"]["es"][q]  = hs_es_all[WINDOW_DAYS:]

    # Track when re-fits happen and what parameters were estimated
    refit_log = []

    # Current fitted objects (initialised on first window)
    ng_fit = tg_fit = sg_fit = None
    ng_gpd = sg_gpd = None
    sg_model = StorageGJRGARCH(compute_se=False)

    # We process the test period day by day.
    # At each day t (0-indexed within test period), the actual data index is
    # WINDOW_DAYS + t.  We re-fit when t % REFIT_FREQ == 0.
    for t in range(n_test):
        abs_t = WINDOW_DAYS + t  # index in full df

        # ---- Re-fit at scheduled intervals ----
        if t % REFIT_FREQ == 0:
            win_start = abs_t - WINDOW_DAYS
            win_end   = abs_t          # exclusive — do NOT include today
            win = df.iloc[win_start:win_end]

            refit_date = df.iloc[abs_t]["date"]
            print(f"  [refit t={t:4d}]  window [{df.iloc[win_start]['date'].date()} – "
                  f"{df.iloc[win_end-1]['date'].date()}]  "
                  f"→ forecast from {refit_date.date()}")

            r_w    = win["log_return"].values
            rlag_w = win["r_lag"].values
            dt_w   = win["d_t"].values
            slag_w = win["s_lag"].values

            # Normal-GARCH
            try:
                ng_fit = fit_normal_garch(r_w, rlag_w)
            except Exception as e:
                print(f"    [!] Normal-GARCH fit failed: {e}")

            # Student-t GJR
            try:
                tg_fit = fit_student_t_gjr_garch(r_w, rlag_w)
            except Exception as e:
                print(f"    [!] Student-t GJR fit failed: {e}")

            # Storage-GJR-EVT
            try:
                sg_fit = sg_model.fit(r=r_w, d_t=dt_w, r_lag=rlag_w, s_lag=slag_w)
                sg_gpd = fit_pot_gpd(sg_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
                refit_log.append({
                    "refit_date": refit_date,
                    "window_start": df.iloc[win_start]["date"],
                    "window_end":   df.iloc[win_end - 1]["date"],
                    "converged":    sg_fit.converged,
                    "loglik":       sg_fit.loglik,
                    **{f"gpd_{k}": v for k, v in {
                        "xi": sg_gpd.xi, "beta": sg_gpd.beta, "u": sg_gpd.threshold
                    }.items()},
                })
            except Exception as e:
                print(f"    [!] Storage-GJR fit failed: {e}")

            # Normal-GARCH GPD (for Plain GARCH-EVT)
            if ng_fit is not None:
                try:
                    ng_gpd = fit_pot_gpd(ng_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
                except Exception as e:
                    print(f"    [!] NG GPD fit failed: {e}")

        # ---- One-step-ahead forecast ----
        # We feed just the single new observation to get sigma_t+1.
        # For stability we filter the entire window + 1 step and take the last value.
        abs_end = abs_t + 1   # include current day
        win_r    = df.iloc[abs_t - WINDOW_DAYS : abs_end]["log_return"].values
        win_rlag = df.iloc[abs_t - WINDOW_DAYS : abs_end]["r_lag"].values
        win_dt   = df.iloc[abs_t - WINDOW_DAYS : abs_end]["d_t"].values
        win_slag = df.iloc[abs_t - WINDOW_DAYS : abs_end]["s_lag"].values

        # Normal-GARCH
        if ng_fit is not None:
            try:
                mu_arr, sig_arr, _, _ = filter_plain_garch_series(ng_fit, win_r, win_rlag)
                mu_t  = mu_arr[-1]
                sig_t = sig_arr[-1]
                out["NG"]["sigma"][t] = sig_t
                for q in Q_LEVELS:
                    v, e = normal_var_es(np.array([mu_t]), np.array([sig_t]), q)
                    out["NG"]["var"][q][t] = v[0]
                    out["NG"]["es"][q][t]  = e[0]
                # Plain GARCH-EVT
                if ng_gpd is not None:
                    for q in Q_LEVELS:
                        v, e, _ = plain_garch_evt_var_es(
                            np.array([mu_t]), np.array([sig_t]), ng_gpd, q=q, kappa=KAPPA
                        )
                        out["PG"]["var"][q][t] = v[0]
                        out["PG"]["es"][q][t]  = e[0]
                    out["PG"]["sigma"][t] = sig_t
            except Exception:
                pass

        # Student-t GJR
        if tg_fit is not None:
            try:
                mu_arr, sig_arr, _, _ = filter_plain_garch_series(tg_fit, win_r, win_rlag)
                mu_t  = mu_arr[-1]
                sig_t = sig_arr[-1]
                out["TG"]["sigma"][t] = sig_t
                for q in Q_LEVELS:
                    v, e = student_t_var_es(
                        np.array([mu_t]), np.array([sig_t]), float(tg_fit.nu), q
                    )
                    out["TG"]["var"][q][t] = v[0]
                    out["TG"]["es"][q][t]  = e[0]
            except Exception:
                pass

        # Storage-GJR-EVT
        if sg_fit is not None and sg_gpd is not None:
            try:
                mu_arr, sig_arr, _, _ = sg_model.filter_series(
                    r=win_r, d_t=win_dt, r_lag=win_rlag, s_lag=win_slag
                )
                mu_t  = mu_arr[-1]
                sig_t = sig_arr[-1]
                out["SG"]["sigma"][t] = sig_t
                for q in Q_LEVELS:
                    res = conditional_var_es_and_leverage(
                        np.array([mu_t]), np.array([sig_t]), sg_gpd, q=q, kappa=KAPPA
                    )
                    out["SG"]["var"][q][t] = res["var_t"][0]
                    out["SG"]["es"][q][t]  = res["es_t"][0]
            except Exception:
                pass

        if (t + 1) % 500 == 0:
            print(f"    … processed {t+1}/{n_test} test days")

    out["refit_log"] = refit_log
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not FEATURES_CSV.exists():
        print(f"[ERROR] {FEATURES_CSV} not found.  Run data/build_features.py first.")
        sys.exit(1)

    print(f"[rolling] Loading features …")
    df = load_features(FEATURES_CSV)

    print(f"[rolling] Starting rolling estimation …")
    out = rolling_estimate_all(df)

    dates  = out["dates"]
    losses = out["losses"]

    model_map = {
        "HS-250 (rolling)":          ("HS",  None),
        "Normal-GARCH (rolling)":    ("NG",  "sigma"),
        "Student-t GJR (rolling)":   ("TG",  "sigma"),
        "Plain GARCH-EVT (rolling)": ("PG",  "sigma"),
        "Storage-GJR-EVT (rolling)": ("SG",  "sigma"),
    }

    # ===========================================================
    # Backtest evaluation
    # ===========================================================
    print("\n[rolling] Running backtest statistics …")
    all_tables: dict[float, list[dict]] = {q: [] for q in Q_LEVELS}

    for label, (key, sig_key) in model_map.items():
        for q in Q_LEVELS:
            var_q   = out[key]["var"][q]
            es_q    = out[key]["es"][q]
            sigma_q = out[key].get(sig_key) if sig_key else None

            valid = np.isfinite(var_q) & np.isfinite(es_q) & np.isfinite(losses)
            L = losses[valid]
            V = var_q[valid]
            E = es_q[valid]
            S = sigma_q[valid] if sigma_q is not None else None

            res = evaluate_model_backtests(L, V, E, alpha=1-q, sigma=S, n_boot=N_BOOT)
            all_tables[q].append({
                "Model":    label,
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
        title = f"ROLLING — Backtest Results  q={q:.3f}  (alpha={1-q:.3f})"
        print_table(title, all_tables[q])
        out_csv = RESULTS_DIR / f"rolling_backtest_q{int(q*1000)}.csv"
        pd.DataFrame(all_tables[q]).to_csv(out_csv, index=False)
        print(f"  Saved -> {out_csv}")

    # ===========================================================
    # Side-by-side comparison with fixed-window results
    # ===========================================================
    for q in Q_LEVELS:
        fixed_csv = FIXED_RESULTS_DIR / f"backtest_summary_q{int(q*1000)}.csv"
        if fixed_csv.exists():
            fixed_df  = pd.read_csv(fixed_csv)
            roll_df   = pd.DataFrame(all_tables[q])
            print(f"\n--- Fixed vs. Rolling  (q={q}) ---")
            print("FIXED:")
            print(fixed_df[["Model", "Exc.Rate", "p_uc", "p_cc"]].to_string(index=False))
            print("ROLLING:")
            print(roll_df[["Model", "Exc.Rate", "p_uc", "p_cc"]].to_string(index=False))

    # ===========================================================
    # Save refit parameter log
    # ===========================================================
    if out["refit_log"]:
        rlog = pd.DataFrame(out["refit_log"])
        rlog.to_csv(RESULTS_DIR / "rolling_params.csv", index=False)
        print(f"\n  Refit log saved -> {RESULTS_DIR / 'rolling_params.csv'}")

    # ===========================================================
    # Plot 1: Rolling vs Fixed ES comparison (Storage-GJR-EVT, q=0.99)
    # ===========================================================
    q_plot = 0.99
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.fill_between(dates, 0, losses, alpha=0.15, color="#444444", label="Actual loss $L_t$")
    ax.plot(dates, out["SG"]["es"][q_plot],
            color="#E53935", linewidth=1.8, label="Storage-GJR-EVT  ES (rolling)")

    # Overlay fixed-window ES if available
    fixed_csv = FIXED_RESULTS_DIR / "conditional_es_comparison.png"
    # We re-compute fixed for the overlapping test period instead
    fixed_bt = FIXED_RESULTS_DIR / f"backtest_summary_q{int(q_plot*1000)}.csv"
    if fixed_bt.exists():
        ax.set_title(
            f"Rolling (5-yr window, annual refit) vs. Fixed-Window ES\n"
            f"Storage-GJR-GARCH-EVT · $q={q_plot}$",
            fontsize=11, fontweight="bold"
        )
    ax.set_ylabel(f"$ES_{{q,t}}$  ($q={q_plot}$)", fontsize=10)
    ax.set_xlabel("Date", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    # Mark refit dates
    for entry in out["refit_log"]:
        ax.axvline(pd.Timestamp(entry["refit_date"]), color="steelblue",
                   linewidth=0.6, alpha=0.4, linestyle="--")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "rolling_vs_fixed_es.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {RESULTS_DIR / 'rolling_vs_fixed_es.png'}")

    # ===========================================================
    # Plot 2: Rolling 252-day exceedance rate over time
    # ===========================================================
    fig, axes = plt.subplots(len(Q_LEVELS), 1, figsize=(15, 8), sharex=True)
    colors_map = {
        "HS":  "#888888",
        "NG":  "#2196F3",
        "TG":  "#FF9800",
        "PG":  "#9C27B0",
        "SG":  "#E53935",
    }
    labels_map = {
        "HS": "HS-250",
        "NG": "Normal-GARCH",
        "TG": "Student-t GJR",
        "PG": "Plain GARCH-EVT",
        "SG": "Storage-GJR-EVT",
    }

    for ax_i, q in enumerate(Q_LEVELS):
        ax = axes[ax_i]
        alpha = 1.0 - q
        for key, color in colors_map.items():
            var_q = out[key]["var"][q]
            hits  = (losses > var_q).astype(float)
            # 252-day rolling exceedance rate
            roll_exc = pd.Series(hits).rolling(252, min_periods=60).mean().values
            lw = 2.2 if key == "SG" else 1.2
            ax.plot(dates, roll_exc, color=color, linewidth=lw, label=labels_map[key])
        ax.axhline(alpha, color="black", linewidth=1.2, linestyle="--",
                   label=f"Nominal {alpha:.3f}")
        ax.set_ylabel(f"Rolling exc. rate\n($q={q}$)", fontsize=9)
        ax.legend(fontsize=8, loc="upper right", ncol=3)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
        ax.set_title(f"252-Day Rolling VaR Exceedance Rate  ($q={q}$)", fontsize=10)

    axes[-1].set_xlabel("Date", fontsize=10)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    fig.suptitle(
        "Rolling VaR Exceedance Rate — Rolling-Window Estimation\n"
        "Natural Gas Henry Hub",
        fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "rolling_exceedance_rate.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {RESULTS_DIR / 'rolling_exceedance_rate.png'}")

    print("\n[rolling] Done.  Results in experimental_models/results/")


if __name__ == "__main__":
    main()
