"""Fetch raw natural gas price and physical storage datasets.

Sources:
1. FRED Daily Henry Hub Natural Gas Spot Price (DHHNGSP)
2. EIA Weekly Lower 48 Working Gas in Underground Storage (nw2_epg0_swo_r48_bcfw)
3. EIA Daily NYMEX Henry Hub Futures Contract 1 & Contract 4 (rngc1d, rngc4d)

Outputs CSVs to data/raw/:
- fred_dhhngsp.csv
- eia_storage_lower48.csv
- eia_nymex_futures.csv
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


RAW_DIR = Path(__file__).resolve().parent / "raw"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHHNGSP"
EIA_STORAGE_PAGE = "https://www.eia.gov/dnav/ng/hist/nw2_epg0_swo_r48_bcfw.htm"
EIA_FUT1_PAGE = "https://www.eia.gov/dnav/ng/hist/rngc1d.htm"
EIA_FUT4_PAGE = "https://www.eia.gov/dnav/ng/hist/rngc4d.htm"


def _make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


SESSION = _make_session()


def fetch_fred_henry_hub(out_path: Path) -> pd.DataFrame:
    """Download daily Henry Hub spot price (DHHNGSP) from FRED."""
    resp = SESSION.get(FRED_URL, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = ["date", "spot_price"]
    df["date"] = pd.to_datetime(df["date"])
    df["spot_price"] = pd.to_numeric(df["spot_price"], errors="coerce")
    df = df.dropna(subset=["date", "spot_price"]).sort_values("date").reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(
        f"[FRED DHHNGSP] Saved {len(df):,} rows "
        f"({df['date'].min().date()} to {df['date'].max().date()}) -> {out_path}"
    )
    return df


def _find_eia_xls_url(page_url: str) -> str:
    """Scrape the exact .xls/.xlsx download link from an EIA historical data page."""
    resp = SESSION.get(page_url, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    for link in soup.find_all("a", href=True):
        href = link["href"]
        if ".xls" in href.lower():
            return urljoin(page_url, href)
    raise RuntimeError(f"Could not find an .xls download link on {page_url}")


def _parse_eia_xls(xls_bytes: bytes, value_col_name: str) -> pd.DataFrame:
    """Parse an EIA Data 1 spreadsheet dynamically regardless of leading metadata rows."""
    excel = pd.ExcelFile(io.BytesIO(xls_bytes))
    target_sheet: Optional[str] = None
    for name in excel.sheet_names:
        if "data" in name.lower():
            target_sheet = name
            break
    if target_sheet is None:
        target_sheet = excel.sheet_names[-1]

    raw = pd.read_excel(excel, sheet_name=target_sheet, header=None)
    header_idx: Optional[int] = None
    for idx in range(min(15, len(raw))):
        first_cell = str(raw.iloc[idx, 0]).strip().lower()
        if first_cell == "date" or "week" in first_cell:
            header_idx = idx
            break
    if header_idx is None:
        header_idx = 2

    df = raw.iloc[header_idx + 1 :, :2].copy()
    df.columns = ["date", value_col_name]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[value_col_name] = pd.to_numeric(df[value_col_name], errors="coerce")
    df = df.dropna(subset=["date", value_col_name]).sort_values("date").reset_index(drop=True)
    return df


def fetch_eia_series(page_url: str, value_col_name: str) -> pd.DataFrame:
    """Fetch an EIA historical series via its linked XLS file."""
    xls_url = _find_eia_xls_url(page_url)
    resp = SESSION.get(xls_url, timeout=30)
    resp.raise_for_status()
    return _parse_eia_xls(resp.content, value_col_name)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    fetch_fred_henry_hub(RAW_DIR / "fred_dhhngsp.csv")

    storage_df = fetch_eia_series(EIA_STORAGE_PAGE, "storage_bcf")
    storage_path = RAW_DIR / "eia_storage_lower48.csv"
    storage_df.to_csv(storage_path, index=False)
    print(
        f"[EIA Storage]  Saved {len(storage_df):,} rows "
        f"({storage_df['date'].min().date()} to {storage_df['date'].max().date()}) -> {storage_path}"
    )

    fut1_df = fetch_eia_series(EIA_FUT1_PAGE, "fut_c1")
    fut4_df = fetch_eia_series(EIA_FUT4_PAGE, "fut_c4")
    fut_df = pd.merge(fut1_df, fut4_df, on="date", how="outer").sort_values("date").reset_index(drop=True)
    fut_path = RAW_DIR / "eia_nymex_futures.csv"
    fut_df.to_csv(fut_path, index=False)
    print(
        f"[EIA Futures]  Saved {len(fut_df):,} rows "
        f"({fut_df['date'].min().date()} to {fut_df['date'].max().date()}) -> {fut_path}"
    )


if __name__ == "__main__":
    main()
