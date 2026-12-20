"""Out-of-sample statistical backtest comparison across all five models.

Models evaluated
----------------
1. HS-250            : Historical Simulation rolling 250-day window
2. Normal-GARCH      : AR(1)-GARCH(1,1) with Gaussian innovations
3. Student-t GJR     : AR(1)-GJR-GARCH(1,1) with Student-t innovations
4. Plain GARCH-EVT   : AR(1)-GARCH(1,1) + POT-GPD (no seasonal/storage terms)
5. Storage-GJR-EVT   : Seasonal & storage-aware GJR-GARCH + POT-GPD  [proposed]

Protocol
--------
- Train / test split: first 70 % of rows for in-sample estimation, remaining
  30 % for strictly out-of-sample evaluation.
- Each parametric model is estimated once on the training set.  Out-of-sample
  conditional volatility is produced by filtering (no re-estimation) so that
  zero future information leaks into the test set.
- GPD is fitted on training-set standardised residuals; the same (xi, beta, u)
  is applied to test-set filtered residuals to obtain conditional VaR and ES.
- Confidence levels q ∈ {0.99, 0.995}.

Outputs
-------
- Console: formatted comparison tables (exceedance rates, Kupiec / Christoffersen
  p-values, McNeil-Frey and Acerbi-Szekely ES test results).
- results/backtest_summary_q99.csv  and  results/backtest_summary_q995.csv
- results/conditional_es_comparison.png  (time-series plot of ES_{q,t} for all
  models over the out-of-sample window)
- results/gjr_storage_params.csv  (fitted parameter table for the proposed model)

Usage
-----
    python experiments/run_main_comparison.py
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
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FRAC = 0.70
Q_LEVELS = [0.99, 0.995]
KAPPA = 0.25          # max tolerable drawdown for leverage bound
GPD_THRESHOLD_Q = 0.90
N_BOOT = 3000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["log_return", "loss", "r_lag", "d_t", "s_lag"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def train_test_split(df: pd.DataFrame, frac: float = TRAIN_FRAC):
    n = len(df)
    cut = int(np.floor(n * frac))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def print_table(title: str, rows: list[dict], float_fmt: str = ".4f") -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    def _fmt(v: object) -> str:
        if isinstance(v, float):
            return f"{v:{float_fmt}}"
        return str(v)
    col_w = {k: max(len(k), max(len(_fmt(r[k])) for r in rows)) for k in keys}
    header = "  ".join(f"{k:<{col_w[k]}}" for k in keys)
    sep = "  ".join("-" * col_w[k] for k in keys)
    print(f"\n{'='*len(header)}")
    print(title)
    print(f"{'='*len(header)}")
    print(header)
    print(sep)
    for row in rows:
        line = "  ".join(f"{_fmt(row[k]):<{col_w[k]}}" for k in keys)
        print(line)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    # ---- Load data -------------------------------------------------------
    if not FEATURES_CSV.exists():
        print(f"[ERROR] Feature file not found: {FEATURES_CSV}")
        print("  Run:  python data/build_features.py  first.")
        sys.exit(1)

    print(f"[run_main_comparison] Loading features from {FEATURES_CSV} …")
    df = load_features(FEATURES_CSV)
    train, test = train_test_split(df)
    n_train, n_test = len(train), len(test)
    print(
        f"  Train: {n_train:,} obs  ({train['date'].min().date()} to {train['date'].max().date()})\n"
        f"  Test : {n_test:,} obs  ({test['date'].min().date()} to {test['date'].max().date()})"
    )

    losses_test = test["loss"].values
    dates_test = pd.to_datetime(test["date"].values)

    # ===========================================================
    # MODEL 1 — Historical Simulation HS-250
    # ===========================================================
    print("\n[1/5] Historical Simulation (HS-250) …")
    # Use all losses (train + test) with strict window so no look-ahead
    all_losses = df["loss"].values
    cut = n_train
    hs_var_all, hs_es_all = rolling_historical_simulation(all_losses, window=250)
    hs_var_test = hs_var_all[cut:]
    hs_es_test = hs_es_all[cut:]

    # ===========================================================
    # MODEL 2 — Normal-GARCH(1,1)
    # ===========================================================
    print("[2/5] Normal-GARCH(1,1) …")
    ng_fit = fit_normal_garch(train["log_return"].values, train["r_lag"].values)
    ng_mu_test, ng_sigma_test, _, _ = filter_plain_garch_series(
        ng_fit, test["log_return"].values, test["r_lag"].values
    )
    ng_var_test = {}
    ng_es_test = {}
    for q in Q_LEVELS:
        v, e = normal_var_es(ng_mu_test, ng_sigma_test, q)
        ng_var_test[q] = v
        ng_es_test[q] = e

    # ===========================================================
    # MODEL 3 — Student-t GJR-GARCH(1,1)
    # ===========================================================
    print("[3/5] Student-t GJR-GARCH(1,1) …")
    tg_fit = fit_student_t_gjr_garch(train["log_return"].values, train["r_lag"].values)
    tg_mu_test, tg_sigma_test, _, _ = filter_plain_garch_series(
        tg_fit, test["log_return"].values, test["r_lag"].values
    )
    tg_var_test = {}
    tg_es_test = {}
    for q in Q_LEVELS:
        v, e = student_t_var_es(tg_mu_test, tg_sigma_test, float(tg_fit.nu), q)
        tg_var_test[q] = v
        tg_es_test[q] = e

    # ===========================================================
    # MODEL 4 — Plain GARCH-EVT
    # ===========================================================
    print("[4/5] Plain GARCH-EVT …")
    # Reuse Normal-GARCH fit for the volatility filter, add EVT on residuals
    pg_z_train = ng_fit.ell  # -z from training set
    pg_gpd = fit_pot_gpd(pg_z_train, threshold_quantile=GPD_THRESHOLD_Q)
    print(
        f"  Plain-GARCH-EVT GPD: xi={pg_gpd.xi:.4f}  beta={pg_gpd.beta:.4f}  "
        f"u={pg_gpd.threshold:.4f}  N_u={pg_gpd.n_exceed}"
    )
    pg_var_test = {}
    pg_es_test = {}
    pg_lmax_test = {}
    for q in Q_LEVELS:
        v, e, lm = plain_garch_evt_var_es(ng_mu_test, ng_sigma_test, pg_gpd, q=q, kappa=KAPPA)
        pg_var_test[q] = v
        pg_es_test[q] = e
        pg_lmax_test[q] = lm

    # ===========================================================
    # MODEL 5 — Storage-GJR-GARCH-EVT  [proposed]
    # ===========================================================
    print("[5/5] Storage-GJR-GARCH-EVT (proposed) …")
    sg_model = StorageGJRGARCH(compute_se=True)
    sg_fit = sg_model.fit(
        r=train["log_return"].values,
        d_t=train["d_t"].values,
        r_lag=train["r_lag"].values,
        s_lag=train["s_lag"].values,
    )
    print(
        f"  Converged: {sg_fit.converged}  "
        f"loglik={sg_fit.loglik:.2f}  AIC={sg_fit.aic:.2f}  BIC={sg_fit.bic:.2f}"
    )

    # Save parameter table
    param_df = pd.DataFrame(sg_fit.summary_dict()).T.reset_index()
    param_df.columns = ["param", "estimate", "robust_se", "t_stat", "p_val"]
    param_df.to_csv(RESULTS_DIR / "gjr_storage_params.csv", index=False)
    print(f"  Params saved -> {RESULTS_DIR / 'gjr_storage_params.csv'}")

    sg_mu_test, sg_sigma_test, _, _ = sg_model.filter_series(
        r=test["log_return"].values,
        d_t=test["d_t"].values,
        r_lag=test["r_lag"].values,
        s_lag=test["s_lag"].values,
    )
    # GPD on training-set standardised losses
    sg_gpd = fit_pot_gpd(sg_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
    print(
        f"  Storage-GJR-EVT GPD: xi={sg_gpd.xi:.4f}  beta={sg_gpd.beta:.4f}  "
        f"u={sg_gpd.threshold:.4f}  N_u={sg_gpd.n_exceed}"
    )
    sg_var_test = {}
    sg_es_test = {}
    sg_lmax_test = {}
    for q in Q_LEVELS:
        res = conditional_var_es_and_leverage(sg_mu_test, sg_sigma_test, sg_gpd, q=q, kappa=KAPPA)
        sg_var_test[q] = res["var_t"]
        sg_es_test[q] = res["es_t"]
        sg_lmax_test[q] = res["l_max_t"]

    # ===========================================================
    # Backtest evaluation
    # ===========================================================
    print("\n[Backtests] Running statistical tests …")

    model_specs = {
        "HS-250": {
            "var": {q: hs_var_test for q in Q_LEVELS},
            "es": {q: hs_es_test for q in Q_LEVELS},
            "sigma": None,
        },
        "Normal-GARCH": {
            "var": ng_var_test,
            "es": ng_es_test,
            "sigma": ng_sigma_test,
        },
        "Student-t GJR": {
            "var": tg_var_test,
            "es": tg_es_test,
            "sigma": tg_sigma_test,
        },
        "Plain GARCH-EVT": {
            "var": pg_var_test,
            "es": pg_es_test,
            "sigma": ng_sigma_test,
        },
        "Storage-GJR-EVT": {
            "var": sg_var_test,
            "es": sg_es_test,
            "sigma": sg_sigma_test,
        },
    }

    all_tables: dict[float, list[dict]] = {q: [] for q in Q_LEVELS}

    for model_name, spec in model_specs.items():
        for q in Q_LEVELS:
            alpha = 1.0 - q
            var_q = spec["var"][q]
            es_q = spec["es"][q]
            sigma_q = spec["sigma"]

            # Align lengths (HS has NaNs at the front for the first window)
            valid = np.isfinite(var_q) & np.isfinite(es_q) & np.isfinite(losses_test)
            L = losses_test[valid]
            V = var_q[valid]
            E = es_q[valid]
            S = sigma_q[valid] if sigma_q is not None else None

            res = evaluate_model_backtests(L, V, E, alpha=alpha, sigma=S, n_boot=N_BOOT)

            row = {
                "Model": model_name,
                "Exc.Rate": res["exceedance_rate"],
                "Nominal": alpha,
                "LR_uc": res["lr_uc"],
                "p_uc": res["p_uc"],
                "LR_cc": res["lr_cc"],
                "p_cc": res["p_cc"],
                "MF_t": res["mf_t_stat"],
                "MF_p": res["mf_p_onesided"],
                "Z2": res["z2_stat"],
                "Z2_p": res["z2_p_twosided"],
            }
            all_tables[q].append(row)

    for q in Q_LEVELS:
        title = f"Backtest Results — q = {q:.3f}  (alpha = {1-q:.3f})"
        print_table(title, all_tables[q])
        out_csv = RESULTS_DIR / f"backtest_summary_q{int(q*1000)}.csv"
        pd.DataFrame(all_tables[q]).to_csv(out_csv, index=False)
        print(f"  Saved -> {out_csv}")

    # ===========================================================
    # Plot: Conditional ES comparison over out-of-sample window
    # ===========================================================
    print("\n[Plot] Generating conditional ES comparison …")
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    colors = {
        "HS-250": "#888888",
        "Normal-GARCH": "#2196F3",
        "Student-t GJR": "#FF9800",
        "Plain GARCH-EVT": "#9C27B0",
        "Storage-GJR-EVT": "#E53935",
    }
    linestyles = {
        "HS-250": "--",
        "Normal-GARCH": "-.",
        "Student-t GJR": ":",
        "Plain GARCH-EVT": (0, (3, 1, 1, 1)),
        "Storage-GJR-EVT": "-",
    }
    lwidths = {
        "Storage-GJR-EVT": 2.2,
    }

    for ax_idx, q in enumerate(Q_LEVELS):
        ax = axes[ax_idx]
        # Actual losses as grey fill
        ax.fill_between(dates_test, 0, losses_test, alpha=0.15, color="#444444", label="Actual loss $L_t$")

        for model_name, spec in model_specs.items():
            es_q = spec["es"][q]
            lw = lwidths.get(model_name, 1.4)
            ax.plot(
                dates_test,
                es_q,
                color=colors[model_name],
                linestyle=linestyles[model_name],
                linewidth=lw,
                label=model_name,
            )

        ax.set_ylabel(f"$ES_{{q,t}}$  ($q={q}$)", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
        ax.set_title(f"Conditional Expected Shortfall — $q = {q}$", fontsize=11)

    axes[-1].set_xlabel("Date", fontsize=10)
    fig.suptitle(
        "Out-of-Sample Conditional ES: All Models vs. Actual Losses\n"
        "(Natural Gas Henry Hub · Test Period)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    plot_path = RESULTS_DIR / "conditional_es_comparison.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {plot_path}")

    # ===========================================================
    # Plot: Leverage bounds for proposed model
    # ===========================================================
    print("[Plot] Generating leverage bound timeline …")
    fig2, ax2 = plt.subplots(figsize=(14, 5))
    for q in Q_LEVELS:
        ax2.plot(
            dates_test,
            sg_lmax_test[q],
            label=f"$L_{{\\max,t}}$  ($q={q}$, Storage-GJR-EVT)",
            linewidth=1.8,
        )
    ax2.axhline(y=10, color="red", linestyle="--", linewidth=1.2, label="Leverage = 10× (reference)")
    ax2.set_ylabel("$L_{\\max,t} = \\kappa / ES_{q,t}$", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.set_title(
        f"ES-Implied Maximum Leverage Bound  ($\\kappa = {KAPPA}$)\nStorage-GJR-GARCH-EVT · Out-of-Sample",
        fontsize=11,
    )
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.legend(fontsize=9)
    ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    fig2.tight_layout()
    lev_path = RESULTS_DIR / "leverage_bound_proposed.png"
    fig2.savefig(lev_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"  Saved -> {lev_path}")

    print("\n[run_main_comparison] Done.")


if __name__ == "__main__":
    main()
