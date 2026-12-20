"""Stress episode analysis and dynamic leverage timeline.

Analyses four labelled stress windows in natural gas markets under the
same strictly out-of-sample rolling protocol (W=1,260, refit every 252 days)
used in the main horse race:
  1. Amaranth Advisors Collapse     — Jul–Nov 2006  (pre-2010, s_lag=0)
  2. 2008 Financial Crisis          — Jun–Dec 2008  (pre-2010, s_lag=0)
  3. 2014 Polar Vortex Deficit      — Jan–Apr 2014  (active storage deficit, S_{t-1} < -1.5)
  4. Winter Storm Uri               — Jan–Mar 2021  (extreme demand shock, S_{t-1} > 0)

Outputs (all in results/):
  - stress_amaranth_2006.png
  - stress_crisis_2008.png
  - stress_polar_vortex_2014.png
  - stress_uri_2021.png
  - leverage_full_timeline.png
  - stress_episode_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experimental_models.student_t_asym_storage_gjr import StudentTAsymStorageGJR
from src.evt_gpd_es import fit_pot_gpd, conditional_var_es_and_leverage
from src.benchmarks import (
    fit_normal_garch,
    filter_plain_garch_series,
    normal_var_es,
    plain_garch_evt_var_es,
)

FEATURES_CSV = ROOT / "data" / "processed" / "features_daily.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_DAYS = 1260
REFIT_FREQ = 252
Q = 0.99
ALPHA = 1.0 - Q
KAPPA = 0.25
GPD_THRESHOLD_Q = 0.90


# ---------------------------------------------------------------------------
# Episode definitions
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    name: str
    label: str           # short slug for filenames
    start: str           # ISO date string (window start)
    end: str             # ISO date string (window end)
    context: str         # one-line annotation for the chart


EPISODES = [
    Episode(
        name="Amaranth Advisors Collapse",
        label="amaranth_2006",
        start="2006-07-01",
        end="2006-11-30",
        context="Amaranth unwind: Sep 2006 dislocation (storage inactive)",
    ),
    Episode(
        name="2008 Financial Crisis",
        label="crisis_2008",
        start="2008-06-01",
        end="2008-12-31",
        context="Commodity boom-bust Jun–Dec 2008 (storage inactive)",
    ),
    Episode(
        name="2014 Polar Vortex Deficit",
        label="polar_vortex_2014",
        start="2014-01-01",
        end="2014-04-30",
        context="Severe winter inventory drawdown (S_{t-1} < -1.5 throughout)",
    ),
    Episode(
        name="Winter Storm Uri",
        label="uri_2021",
        start="2021-01-15",
        end="2021-03-31",
        context="Texas freeze: extreme demand shock Feb 2021 (storage surplus)",
    ),
]


# ---------------------------------------------------------------------------
# Data loading and strictly out-of-sample rolling estimation
# ---------------------------------------------------------------------------

def load_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["log_return", "loss", "r_lag", "d_t", "s_lag"])
    return df.sort_values("date").reset_index(drop=True)


def fit_all_models(df: pd.DataFrame):
    """Run rolling estimation (W=1260, refit=252) for t-Asym-Storage-EVT, Normal-GARCH, and Plain-EVT."""
    n = len(df)
    n_test = n - WINDOW_DAYS
    print(f"[stress] Rolling OOS fit over {n_test:,} days ({df.iloc[WINDOW_DAYS]['date'].date()} to {df.iloc[-1]['date'].date()}) …")

    ta_model = StudentTAsymStorageGJR()
    ta_sigma = np.full(n_test, np.nan)
    ta_var = np.full(n_test, np.nan)
    ta_es = np.full(n_test, np.nan)
    ta_lmax = np.full(n_test, np.nan)

    ng_sigma = np.full(n_test, np.nan)
    ng_var = np.full(n_test, np.nan)
    ng_es = np.full(n_test, np.nan)

    pg_var = np.full(n_test, np.nan)
    pg_es = np.full(n_test, np.nan)
    pg_lmax = np.full(n_test, np.nan)

    ng_fit = ta_fit = ng_gpd = ta_gpd = None

    for t in range(0, n_test, REFIT_FREQ):
        abs_t = WINDOW_DAYS + t
        b_end = min(n_test, t + REFIT_FREQ)
        abs_end = WINDOW_DAYS + b_end

        w = df.iloc[abs_t - WINDOW_DAYS : abs_t]
        r_w = w["log_return"].values
        rlag_w = w["r_lag"].values
        dt_w = w["d_t"].values
        slag_w = w["s_lag"].values

        try:
            ng_fit = fit_normal_garch(r_w, rlag_w)
            ng_gpd = fit_pot_gpd(ng_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
        except Exception:
            pass

        try:
            ta_fit = ta_model.fit(r=r_w, d_t=dt_w, r_lag=rlag_w, s_lag=slag_w)
            ta_gpd = fit_pot_gpd(ta_fit.ell, threshold_quantile=GPD_THRESHOLD_Q)
        except Exception:
            pass

        blk = df.iloc[abs_t:abs_end]
        blk_r = blk["log_return"].values
        blk_rlag = blk["r_lag"].values
        blk_dt = blk["d_t"].values
        blk_slag = blk["s_lag"].values

        if ng_fit is not None:
            mu_a, sig_a, _, _ = filter_plain_garch_series(ng_fit, blk_r, blk_rlag)
            ng_sigma[t:b_end] = sig_a
            v, e = normal_var_es(mu_a, sig_a, Q)
            ng_var[t:b_end] = v
            ng_es[t:b_end] = e
            if ng_gpd is not None:
                pv, pe, pl = plain_garch_evt_var_es(mu_a, sig_a, ng_gpd, q=Q, kappa=KAPPA)
                pg_var[t:b_end] = pv
                pg_es[t:b_end] = pe
                pg_lmax[t:b_end] = pl

        if ta_fit is not None and ta_gpd is not None:
            mu_a, sig_a, _, _ = ta_model.filter_series(
                r=blk_r, d_t=blk_dt, r_lag=blk_rlag, s_lag=blk_slag
            )
            ta_sigma[t:b_end] = sig_a
            res = conditional_var_es_and_leverage(mu_a, sig_a, ta_gpd, q=Q, kappa=KAPPA)
            ta_var[t:b_end] = res["var_t"]
            ta_es[t:b_end] = res["es_t"]
            ta_lmax[t:b_end] = res["l_max_t"]

    oos = df.iloc[WINDOW_DAYS:].reset_index(drop=True)
    result = {
        "dates": pd.to_datetime(oos["date"].values),
        "losses": oos["loss"].values,
        "s_lag": oos["s_lag"].values,
        # Proposed model (t-Asym-Storage-EVT)
        "sg_sigma": ta_sigma,
        "sg_var": ta_var,
        "sg_es": ta_es,
        "sg_lmax": ta_lmax,
        # Normal-GARCH benchmark
        "ng_sigma": ng_sigma,
        "ng_var": ng_var,
        "ng_es": ng_es,
        # Plain GARCH-EVT benchmark
        "pg_var": pg_var,
        "pg_es": pg_es,
        "pg_lmax": pg_lmax,
        "train_cutoff": pd.Timestamp("2013-01-01"),
    }
    return result


# ---------------------------------------------------------------------------
# Per-episode four-panel figure
# ---------------------------------------------------------------------------

def _episode_window(series_data: dict, episode: Episode):
    dates = series_data["dates"]
    mask = (dates >= pd.Timestamp(episode.start)) & (dates <= pd.Timestamp(episode.end))
    if mask.sum() == 0:
        return None
    return mask


def plot_episode(series_data: dict, episode: Episode) -> Optional[Path]:
    mask = _episode_window(series_data, episode)
    if mask is None:
        print(f"  [!] No data for episode '{episode.name}' — skipping.")
        return None

    dates = series_data["dates"][mask]
    losses = series_data["losses"][mask]
    sg_var = series_data["sg_var"][mask]
    sg_es = series_data["sg_es"][mask]
    sg_sigma = series_data["sg_sigma"][mask]
    ng_sigma = series_data["ng_sigma"][mask]
    sg_lmax = series_data["sg_lmax"][mask]
    s_lag = series_data["s_lag"][mask]

    hits = losses > sg_var

    fig, axes = plt.subplots(4, 1, figsize=(13, 14), sharex=True)
    fig.suptitle(
        f"{episode.name}\n{episode.context}",
        fontsize=13, fontweight="bold", y=0.995,
    )

    # --- Panel 1: Losses vs VaR and ES ---
    ax = axes[0]
    ax.fill_between(dates, 0, losses, alpha=0.25, color="#444444", label="Daily loss $L_t$")
    ax.plot(dates, losses, color="#444444", linewidth=0.7, alpha=0.6)
    ax.plot(dates, sg_var, color="#1565C0", linewidth=1.6, linestyle="--", label=f"VaR$_{{q,t}}$ ($q={Q}$)")
    ax.plot(dates, sg_es, color="#E53935", linewidth=2.0, label=f"ES$_{{q,t}}$ ($q={Q}$)")
    # Mark VaR breach days
    ax.scatter(dates[hits], losses[hits], color="red", zorder=5, s=35, label="VaR breach", marker="x")
    ax.set_ylabel("Daily loss ($-r_t$)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_title("Actual Losses vs. VaR & ES  (t-Asym-Storage-EVT)", fontsize=10)

    # --- Panel 2: Conditional volatility comparison ---
    ax = axes[1]
    ax.plot(dates, sg_sigma * np.sqrt(252) * 100, color="#00897B", linewidth=1.8,
            label="t-Asym-Storage-EVT  $\\hat{\\sigma}_t$ (ann. %)")
    ax.plot(dates, ng_sigma * np.sqrt(252) * 100, color="#2196F3", linewidth=1.4,
            linestyle="--", label="Normal-GARCH  $\\hat{\\sigma}_t$ (ann. %)")
    ax.set_ylabel("Annualised vol. (%)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_title("Conditional Volatility: Proposed vs. Normal-GARCH", fontsize=10)

    # --- Panel 3: Dynamic leverage bound ---
    ax = axes[2]
    ax.plot(dates, sg_lmax, color="#6A1B9A", linewidth=2.0,
            label=f"$L_{{\\max,t}} = \\kappa / ES_{{q,t}}$  ($\\kappa={KAPPA}$)")
    ax.axhline(y=10, color="red", linestyle="--", linewidth=1.2, alpha=0.8, label="10× reference")
    ax.axhline(y=5, color="darkorange", linestyle=":", linewidth=1.2, alpha=0.8, label="5× reference")
    ax.set_ylabel("Max. leverage $L_{\\max,t}$", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_title("ES-Implied Maximum Leverage Bound", fontsize=10)

    # --- Panel 4: Storage z-score ---
    ax = axes[3]
    ax.bar(dates, s_lag, color=np.where(s_lag < 0, "#E53935", "#1E88E5"),
           width=1.5, alpha=0.75, label="$S_{t-1}$ (storage z-score)")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.axhline(y=-1, color="darkorange", linestyle="--", linewidth=1.0, alpha=0.7, label="$-1\\sigma$ deficit")
    ax.axhline(y=-2, color="red", linestyle="--", linewidth=1.0, alpha=0.7, label="$-2\\sigma$ deficit")
    ax.set_ylabel("$S_{t-1}$", fontsize=9)
    ax.set_xlabel("Date", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_title("Physical Storage Surprise Index", fontsize=10)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.995])
    out = RESULTS_DIR / f"stress_{episode.label}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")
    return out


# ---------------------------------------------------------------------------
# Full-timeline leverage comparison figure
# ---------------------------------------------------------------------------

def plot_full_leverage_timeline(series_data: dict) -> Path:
    dates = series_data["dates"]
    sg_lmax = series_data["sg_lmax"]
    pg_lmax = series_data["pg_lmax"]
    losses = series_data["losses"]
    train_cut = pd.Timestamp(series_data["train_cutoff"])

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)

    # Panel 1: leverage bounds
    ax = axes[0]
    ax.plot(dates, sg_lmax, color="#00897B", linewidth=1.6,
            label=f"t-Asym-Storage-EVT  $L_{{\\max,t}}$  ($q={Q}$, $\\kappa={KAPPA}$)")
    ax.plot(dates, pg_lmax, color="#2196F3", linewidth=1.2, linestyle="--",
            label=f"Plain GARCH-EVT  $L_{{\\max,t}}$  ($q={Q}$, $\\kappa={KAPPA}$)")
    ax.axhline(y=10, color="grey", linestyle=":", linewidth=1.0, label="10× reference")
    ax.axvline(x=train_cut, color="green", linestyle="--", linewidth=1.2, alpha=0.7, label="Storage active (2013)")

    # Annotate episodes
    ep_colors = ["#FF6F00", "#7B1FA2", "#D32F2F", "#00695C"]
    for ep, col in zip(EPISODES, ep_colors):
        t0 = pd.Timestamp(ep.start)
        t1 = pd.Timestamp(ep.end)
        if t0 >= dates[0] and t1 <= dates[-1]:
            ax.axvspan(t0, t1, alpha=0.12, color=col, label=ep.name)

    ax.set_ylabel("$L_{\\max,t}$", fontsize=10)
    ax.set_title(
        "Full-Timeline ES-Implied Maximum Leverage Bounds (Rolling OOS)\n"
        "t-Asym-Storage-EVT vs. Plain GARCH-EVT",
        fontsize=11,
    )
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)

    # Panel 2: actual losses for context
    ax2 = axes[1]
    ax2.fill_between(dates, 0, losses, alpha=0.3, color="#444444", label="Daily loss $L_t$")
    ax2.axvline(x=train_cut, color="green", linestyle="--", linewidth=1.2, alpha=0.7)
    for ep, col in zip(EPISODES, ep_colors):
        t0 = pd.Timestamp(ep.start)
        t1 = pd.Timestamp(ep.end)
        if t0 >= dates[0] and t1 <= dates[-1]:
            ax2.axvspan(t0, t1, alpha=0.12, color=col)
    ax2.set_ylabel("Daily loss ($-r_t$)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_major_locator(mdates.YearLocator())

    fig.tight_layout()
    out = RESULTS_DIR / "leverage_full_timeline.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")
    return out


# ---------------------------------------------------------------------------
# Summary statistics table
# ---------------------------------------------------------------------------

def compute_episode_summary(series_data: dict) -> pd.DataFrame:
    rows = []
    for ep in EPISODES:
        mask = _episode_window(series_data, ep)
        if mask is None or mask.sum() == 0:
            continue

        losses = series_data["losses"][mask]
        sg_var = series_data["sg_var"][mask]
        sg_es = series_data["sg_es"][mask]
        sg_lmax = series_data["sg_lmax"][mask]
        ng_es = series_data["ng_es"][mask]

        hits = losses > sg_var
        rows.append({
            "Episode": ep.name,
            "Start": ep.start,
            "End": ep.end,
            "N_days": int(mask.sum()),
            "Max_loss": float(np.nanmax(losses)),
            "Mean_loss": float(np.nanmean(losses)),
            "Peak_ES_proposed": float(np.nanmax(sg_es)),
            "Peak_ES_NormalGARCH": float(np.nanmax(ng_es)),
            "Min_Lmax": float(np.nanmin(sg_lmax)),
            "Mean_Lmax": float(np.nanmean(sg_lmax)),
            "VaR_breaches": int(np.sum(hits)),
            "VaR_breach_rate": float(np.mean(hits)),
        })

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "stress_episode_summary.csv"
    df.to_csv(out, index=False)
    print(f"\n  Stress episode summary saved -> {out}")
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    if not FEATURES_CSV.exists():
        print(f"[ERROR] Feature file not found: {FEATURES_CSV}")
        print("  Run:  python data/build_features.py  first.")
        sys.exit(1)

    print(f"[run_stress_episodes] Loading features from {FEATURES_CSV} …")
    df = load_features(FEATURES_CSV)
    print(f"  {len(df):,} rows  ({df['date'].min().date()} to {df['date'].max().date()})")

    # Check whether any stress episodes fall in the data range
    date_min = pd.Timestamp(df["date"].min())
    date_max = pd.Timestamp(df["date"].max())
    for ep in EPISODES:
        t0 = pd.Timestamp(ep.start)
        t1 = pd.Timestamp(ep.end)
        if t1 < date_min or t0 > date_max:
            print(
                f"  [!] Episode '{ep.name}' ({ep.start} – {ep.end}) is outside the "
                f"dataset range ({date_min.date()} – {date_max.date()}).  It will be skipped."
            )

    series_data = fit_all_models(df)

    print("\n[run_stress_episodes] Generating episode plots …")
    for ep in EPISODES:
        print(f"  → {ep.name}")
        plot_episode(series_data, ep)

    print("\n[run_stress_episodes] Generating full leverage timeline …")
    plot_full_leverage_timeline(series_data)

    print("\n[run_stress_episodes] Computing summary statistics …")
    summary = compute_episode_summary(series_data)
    print(summary.to_string(index=False))

    print("\n[run_stress_episodes] Done.")


if __name__ == "__main__":
    main()
