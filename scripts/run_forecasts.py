"""Rolling-origin day-ahead forecasts for 2025 -> results/forecasts_<year>_<BA>.parquet, then combined.

Run one process per BA, single-threaded (BLAS threads fighting each other made one process slower):
    for ba in ERCO PJM CISO MISO; do OMP_NUM_THREADS=1 python scripts/run_forecasts.py $ba & done; wait
    python scripts/run_forecasts.py --combine

For each BA and each complete local day D of 2025, every model sees only data before local midnight
of D. The BA's own day-ahead forecast is read from EIA-930 for the same hours.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridmining import decompose, eia, forecast as fc

BAS = ["ERCO", "PJM", "CISO", "MISO"]
ROOT = Path(__file__).resolve().parents[1]


def main(bas=BAS, year=2025):
    suspect = json.loads((ROOT / "results" / "suspect_forecast_bas.json").read_text())
    df = eia.load(["ba", "utc", "demand", "demand_forecast"])
    rows = []
    for ba in bas:
        assert ba not in suspect, f"{ba} has a suspect forecast field (lesson 3)"
        t = time.perf_counter()
        s = decompose.hourly(df, ba)
        sf = decompose.hourly(df, ba, column="demand_forecast")
        # EIA-930 timestamps of some operators' forecasts are off by an hour (PJM: +1). Pick the shift on
        # the PREVIOUS year so the test year never chooses it.
        prev = s.index.year == year - 1
        lag = fc.best_lag(s[prev], sf[prev])
        sf = sf.shift(lag)
        print(f"{ba}: operator forecast shift chosen on {year - 1}: {lag:+d} h", flush=True)
        M, MF = fc.day_matrix(s), fc.day_matrix(sf)
        sar, hw = fc.SarimaDayAhead(), fc.HoltWintersDayAhead()
        for d in [d for d in M.index if d.year == year]:
            if d.day == 1:
                print(f"{ba} {d:%Y-%m} ({time.perf_counter() - t:.0f} s)", flush=True)
            actual = M.loc[d].to_numpy()
            if np.isnan(actual).any():
                continue
            hist = s[s.index < d.tz_localize(s.index.tz)]
            preds = {
                "naive_24": M.reindex([d - pd.Timedelta(days=1)]).to_numpy()[0],
                "naive_168": M.reindex([d - pd.Timedelta(days=7)]).to_numpy()[0],
                "arx": fc.arx_forecast(M, d),
                "arx_2day": fc.arx_forecast(M, d, gap=2),
                "sarima": sar.forecast(hist),
                "holt_winters": hw.forecast(hist),
                "operator": MF.reindex([d]).to_numpy()[0],
            }
            for model, p in preds.items():
                if p is None:
                    continue
                for h in range(24):
                    rows.append((ba, d, h + 1, model, actual[h], p[h]))
        print(f"{ba}: {time.perf_counter() - t:.0f} s; SARIMA failed on {sar.failures} days", flush=True)
        out = pd.DataFrame([r for r in rows if r[0] == ba], columns=["ba", "date", "hour", "model", "actual", "forecast"])
        out["scale"] = fc.mase_scale(M, year - 1)
        out["operator_shift_h"] = lag
        out.to_parquet(ROOT / "results" / f"forecasts_{year}_{ba}.parquet", index=False)


def combine(year=2025):
    parts = sorted((ROOT / "results").glob(f"forecasts_{year}_*.parquet"))
    out = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    out.to_parquet(ROOT / "results" / f"forecasts_{year}.parquet", index=False)
    for p in parts:
        p.unlink()
    print(f"{len(out):,} rows from {len(parts)} operators")


if __name__ == "__main__":
    if sys.argv[1:] == ["--combine"]:
        combine()
    else:
        main(sys.argv[1:] or BAS)
