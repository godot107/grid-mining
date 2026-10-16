"""EIA-930 hourly balancing-authority data: download, tidy, cache.

EIA-930 (https://www.eia.gov/electricity/gridmonitor/) is the hourly report every US balancing
authority (BA, the operator that keeps supply = demand in its area) files with the Energy Information
Administration: demand, its own day-ahead demand forecast, net generation by fuel, interchange, plus
flags where EIA imputed missing or bad values. Public domain (US government work); no API key.

Bulk half-year files: EIA930_BALANCE_<year>_<Jan_Jun|Jul_Dec>.csv (~48 MB each).
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{half}.csv"
HEADERS = {"User-Agent": "grid-mining research (contact@willieman.com)"}
HALVES = ("Jan_Jun", "Jul_Dec")

# Raw column -> tidy name. Fuel columns are added by pattern in tidy().
COLUMNS = {
    "Balancing Authority": "ba",
    "Region": "region",
    "UTC Time at End of Hour": "utc",
    "Local Time at End of Hour": "local",
    "Demand Forecast (MW)": "demand_forecast",
    "Demand (MW)": "demand",
    "Net Generation (MW)": "net_generation",
    "Total Interchange (MW)": "interchange",
    "Demand (MW) (Imputed)": "demand_imputed",
    "Net Generation (MW) (Imputed)": "net_generation_imputed",
    "Demand (MW) (Adjusted)": "demand_adjusted",
}


def fetch(years=range(2019, 2026)) -> list[Path]:
    """Download the half-year files for `years` into data/raw (skips files already there)."""
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for y in years:
        for h in HALVES:
            dest = RAW / f"EIA930_BALANCE_{y}_{h}.csv"
            if not dest.exists() or dest.stat().st_size < 1_000_000:
                req = urllib.request.Request(URL.format(year=y, half=h), headers=HEADERS)
                with urllib.request.urlopen(req, timeout=300) as r:
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(r.read())
                    tmp.replace(dest)
                print(f"got {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)", flush=True)
            out.append(dest)
    return out


def tidy(path: Path) -> pd.DataFrame:
    """One half-year file -> one row per (BA, hour) with snake_case columns and UTC timestamps.

    `demand_imputed` / `net_generation_imputed` hold EIA's replacement value where the BA's report was
    missing or implausible (empty otherwise); `imputed` is True where either one is present: a
    data-quality event, which the streaming lessons count. 12 BAs are generation-only (no demand at all).
    """
    df = pd.read_csv(path, thousands=",", low_memory=False)
    # Fuel columns; newer files split storage out, so the set grows over time. "(Imputed)" -> _imputed.
    fuel = {c: "gen_" + c.split(" from ")[1].lower().replace(" (imputed)", "_imputed").replace(" ", "_")
            for c in df.columns if c.startswith("Net Generation (MW) from ") and "(Adjusted)" not in c}
    keep = {k: v for k, v in COLUMNS.items() if k in df.columns} | fuel
    df = df[list(keep)].rename(columns=keep)
    df["utc"] = pd.to_datetime(df["utc"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
    df["imputed"] = df["demand_imputed"].notna() | df["net_generation_imputed"].notna()
    return df


def build(years=range(2019, 2026)) -> pd.DataFrame:
    """Tidy every fetched file into data/processed/balance.parquet, sorted by time then BA."""
    frames = [tidy(p) for p in fetch(years)]
    df = pd.concat(frames, ignore_index=True).sort_values(["utc", "ba"], kind="stable").reset_index(drop=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "balance.parquet", index=False)
    print(f"{len(df):,} rows, {df['ba'].nunique()} BAs, {df['utc'].min()} -> {df['utc'].max()}")
    return df


def load(columns=None) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "balance.parquet", columns=columns)
