"""Build look-ahead-free features for natural gas tail-risk modeling.

Outputs a single aligned daily feature CSV:
    data/processed/features_daily.csv

Price series construction
-------------------------
We splice two price series to extend true daily coverage back to 1994:
  1. FRED DHHNGSP (Henry Hub spot, daily from 2008-01-02 onward) — primary
  2. EIA NYMEX front-month futures fut_c1 (1994-01-13 to 2007-12-31) — daily backfill

Note: FRED DHHNGSP is sparse/weekly-like during 1997-2007 (58-143 obs/yr),
so using EIA daily NYMEX front-month futures through 2007-12-31 avoids multi-week
gaps being misclassified as 1-day returns. On the splice date (2008-01-02) the
futures series is rescaled by spot/futures on that date so the transition return
equals the continuous futures return with no artificial basis jump.

Storage z-score
---------------
EIA Lower-48 weekly storage is available from 2010-01-01 (indexed by week-ending
Friday). To prevent look-ahead bias, each weekly observation is released on the
following Thursday (week_ending + 6 days, matching EIA's Thursday 10:30 AM ET
publication schedule) and aligned via backward as-of merge before taking s_lag.

Columns produced
----------------
date            : pandas Timestamp (business days only)
spot_price      : spliced price series ($/MMBtu)
price_source    : 'spot' | 'futures_scaled' — which raw series was used
log_return      : r_t  = ln(P_t / P_{t-1})
loss            : L_t  = -r_t  (positive = loss)
d_t             : calendar day-of-year trading-day clock (1–252)
r_lag           : r_{t-1}  (AR(1) lag)
storage_bcf     : latest weekly EIA storage level (Bcf), 0 before 2010
s_score         : trailing 3-year seasonal storage z-score (0 before 2015)
s_lag           : S_{t-1}  (the lag fed into the GJR-GARCH equations)

Usage
-----
    python data/build_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FRED_CSV     = RAW_DIR / "fred_dhhngsp.csv"
STORAGE_CSV  = RAW_DIR / "eia_storage_lower48.csv"
FUTURES_CSV  = RAW_DIR / "eia_nymex_futures.csv"

LOOKBACK_YEARS = 3        # trailing years for seasonal z-score (3 y = 156 same-week obs max)
MIN_SAME_WEEK  = 3        # minimum prior years of same-week data before emitting a z-score


# ---------------------------------------------------------------------------
# 1. Build the spliced price series
# ---------------------------------------------------------------------------

SPLICE_CUTOFF = pd.Timestamp("2008-01-02")  # FRED DHHNGSP is true daily from 2008 onward


def build_spliced_price(
    fred_path: Path,
    futures_path: Path,
) -> pd.DataFrame:
    """Return daily DataFrame with columns [date, spot_price, price_source]."""

    fred = pd.read_csv(fred_path, parse_dates=["date"])
    fred = fred.dropna(subset=["date", "spot_price"]).sort_values("date").reset_index(drop=True)
    fred = fred[fred["date"] >= SPLICE_CUTOFF].copy()
    fred["price_source"] = "spot"

    fut = pd.read_csv(futures_path, parse_dates=["date"])
    fut = fut.dropna(subset=["date", "fut_c1"]).sort_values("date").reset_index(drop=True)
    fut = fut.rename(columns={"fut_c1": "spot_price"})
    fut = fut[["date", "spot_price"]]
    fut["price_source"] = "futures_scaled"

    # Find the first date where daily FRED begins
    fred_start = fred["date"].min()

    # Scale futures onto the FRED level using the ratio on the first overlap day
    overlap = fut[fut["date"] >= fred_start].merge(
        fred[["date", "spot_price"]], on="date", suffixes=("_fut", "_spot")
    )
    if len(overlap) == 0:
        raise RuntimeError("No overlapping dates between futures and FRED spot.")
    first_overlap = overlap.iloc[0]
    scale = first_overlap["spot_price_spot"] / first_overlap["spot_price_fut"]
    print(
        f"  Splice scale factor: {scale:.6f}  "
        f"(at {first_overlap['date'].date()}: "
        f"spot={first_overlap['spot_price_spot']:.4f}, "
        f"futures={first_overlap['spot_price_fut']:.4f})"
    )
    fut["spot_price"] = fut["spot_price"] * scale

    # Use daily futures prior to SPLICE_CUTOFF
    fut_pre = fut[fut["date"] < fred_start].copy()

    combined = pd.concat([fut_pre, fred], ignore_index=True)
    combined = combined.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return combined[["date", "spot_price", "price_source"]]


# ---------------------------------------------------------------------------
# 2. Load EIA storage
# ---------------------------------------------------------------------------

def load_storage(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["date", "storage_bcf"])
    return df.sort_values("date").reset_index(drop=True)[["date", "storage_bcf"]]


# ---------------------------------------------------------------------------
# 3. Look-ahead-free seasonal storage z-score
#    Uses LOOKBACK_YEARS trailing same-week observations (strictly prior).
#    Requires MIN_SAME_WEEK prior observations before emitting a score.
# ---------------------------------------------------------------------------

def compute_weekly_zscore(storage: pd.DataFrame) -> pd.DataFrame:
    df = storage.copy()
    # Fold ISO week 53 into week 52 so leap-week years retain full 3-year history
    df["iso_week"] = df["date"].dt.isocalendar().week.astype(int).clip(upper=52)
    n = len(df)
    s_score = np.full(n, np.nan, dtype=float)

    for i in range(n):
        w = int(df.at[i, "iso_week"])
        past_mask = (df["iso_week"] == w) & (df.index < i)
        past_vals = df.loc[past_mask, "storage_bcf"].values
        if len(past_vals) < MIN_SAME_WEEK:
            continue
        window = past_vals[-LOOKBACK_YEARS:] if len(past_vals) >= LOOKBACK_YEARS else past_vals
        mu    = float(np.mean(window))
        sigma = float(np.std(window, ddof=1))
        s_score[i] = 0.0 if sigma < 1e-6 else (float(df.at[i, "storage_bcf"]) - mu) / sigma

    df["s_score"] = s_score
    # EIA Weekly Natural Gas Storage Report for week ending Friday is published
    # the following Thursday at 10:30 AM ET (+6 calendar days).
    df["release_date"] = df["date"] + pd.Timedelta(days=6)
    return df[["date", "release_date", "storage_bcf", "s_score"]]


# ---------------------------------------------------------------------------
# 4. Align storage to daily using release_date (strictly zero look-ahead)
# ---------------------------------------------------------------------------

def align_storage_to_daily(
    price_daily: pd.DataFrame,
    storage_weekly: pd.DataFrame,
) -> pd.DataFrame:
    daily = price_daily.sort_values("date").reset_index(drop=True)
    weekly = storage_weekly[["release_date", "storage_bcf", "s_score"]].sort_values("release_date")
    merged = pd.merge_asof(
        daily,
        weekly,
        left_on="date",
        right_on="release_date",
        direction="backward",
    )
    return merged.drop(columns=["release_date"])


# ---------------------------------------------------------------------------
# 5. Build final feature set
# ---------------------------------------------------------------------------

def build_features(
    fred_path:    Path = FRED_CSV,
    futures_path: Path = FUTURES_CSV,
    storage_path: Path = STORAGE_CSV,
    out_path:     Path = OUT_DIR / "features_daily.csv",
) -> pd.DataFrame:

    print("[build_features] Building spliced price series …")
    price = build_spliced_price(fred_path, futures_path)
    print(
        f"  Spliced price: {len(price):,} rows "
        f"({price['date'].min().date()} to {price['date'].max().date()})\n"
        f"  Sources: {price['price_source'].value_counts().to_dict()}"
    )

    print("[build_features] Loading EIA storage …")
    storage_raw = load_storage(storage_path)
    print(
        f"  Storage: {len(storage_raw):,} weeks "
        f"({storage_raw['date'].min().date()} to {storage_raw['date'].max().date()})"
    )

    # --- Log returns ---
    price = price.sort_values("date").reset_index(drop=True)
    price["log_return"] = np.log(price["spot_price"] / price["spot_price"].shift(1))
    price["loss"]  = -price["log_return"]
    price = price.dropna(subset=["log_return"]).reset_index(drop=True)

    # --- AR(1) lag ---
    price["r_lag"] = price["log_return"].shift(1)

    # --- Trading-day clock d_t ---
    price["_year"] = price["date"].dt.year
    price["d_t"]   = price.groupby("_year").cumcount() + 1
    price["d_t"]   = price["d_t"].clip(1, 252)
    price = price.drop(columns=["_year"])

    # --- Weekly z-score ---
    print("[build_features] Computing 3-year seasonal z-scores …")
    storage_scored = compute_weekly_zscore(storage_raw)

    # --- Align storage to daily ---
    daily = align_storage_to_daily(price[["date", "spot_price", "price_source"]], storage_scored)

    # Paste return columns back (align by position — same rows after dropna)
    daily["log_return"] = price["log_return"].values
    daily["loss"]       = price["loss"].values
    daily["r_lag"]      = price["r_lag"].values
    daily["d_t"]        = price["d_t"].values

    # --- Fill storage NaN (pre-2010) with 0 ---
    # s_score = 0 means "neutral" — model reduces to plain GJR-GARCH-EVT
    daily["storage_bcf"] = daily["storage_bcf"].fillna(0.0)
    daily["s_score"]     = daily["s_score"].fillna(0.0)

    # --- s_lag ---
    daily["s_lag"] = daily["s_score"].shift(1).fillna(0.0)

    # --- Drop rows missing model-required columns ---
    model_cols = ["log_return", "loss", "r_lag", "d_t"]
    n_before = len(daily)
    daily = daily.dropna(subset=model_cols).reset_index(drop=True)
    n_dropped = n_before - len(daily)

    out_cols = [
        "date", "spot_price", "price_source", "log_return", "loss",
        "d_t", "r_lag", "storage_bcf", "s_score", "s_lag",
    ]
    daily = daily[out_cols]

    daily.to_csv(out_path, index=False)
    print(
        f"[build_features] Saved {len(daily):,} rows "
        f"({daily['date'].min().date()} to {daily['date'].max().date()}) "
        f"[dropped {n_dropped} NaN rows]\n"
        f"  -> {out_path}"
    )
    return daily


if __name__ == "__main__":
    build_features()
