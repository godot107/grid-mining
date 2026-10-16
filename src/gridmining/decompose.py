"""4. Decomposition: series = trend + seasonality + residual. Outliers are big RESIDUALS, not big values.

classical(): the textbook method, from scratch. Trend = centred moving average over one period; seasonal
= average detrended value at each phase (hour of day...), centred to sum to zero; residual = the rest.
mstl(): statsmodels MSTL (Bandara et al. 2021): STL applied for several periods in turn (daily 24 h and
weekly 168 h for grid demand); the annual cycle is slow enough to live in the trend.
Anomaly score: robust z of the residual, (r - median) / (1.4826 * MAD), so the outliers themselves
don't inflate the yardstick.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = {"ERCO": "America/Chicago", "PJM": "America/New_York", "CISO": "America/Los_Angeles",
      "MISO": "America/Chicago", "SWPP": "America/Chicago", "NYIS": "America/New_York",
      "ISNE": "America/New_York", "SOCO": "America/Chicago", "TVA": "America/Chicago", "BPAT": "America/Los_Angeles",
      "DUK": "America/New_York", "FPL": "America/New_York"}


def hourly(df: pd.DataFrame, ba: str, column: str = "demand", max_gap: int = 6) -> pd.Series:
    """One BA's hourly series on a complete UTC grid, gaps up to max_gap hours interpolated, in local time.

    Physically impossible values are reporting errors, not anomalies to find, so they become gaps:
    zero/negative demand, and anything outside 0.25x-3x the surrounding 2-week median (e.g. PJM
    reported ~70 million MW in Oct 2021, ~500x its real demand).
    """
    s = df.loc[df.ba == ba].set_index("utc")[column].astype(float)
    s = s.where(s > 0)
    med = s.rolling("14D", center=True, min_periods=24).median()
    s = s.where((s > 0.25 * med) & (s < 3 * med))
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(full).interpolate(limit=max_gap, limit_area="inside")
    return s.tz_convert(TZ.get(ba, "UTC"))


def classical(y: np.ndarray, period: int) -> dict:
    y = np.asarray(y, float)
    if period % 2 == 0:  # 2 x m moving average keeps an even-period trend centred
        w = np.r_[0.5, np.ones(period - 1), 0.5] / period
    else:
        w = np.ones(period) / period
    trend = np.convolve(y, w, mode="same")
    half = len(w) // 2
    trend[:half], trend[-half:] = np.nan, np.nan
    detr = y - trend
    phase = np.arange(len(y)) % period
    means = np.array([np.nanmean(detr[phase == p]) for p in range(period)])
    seasonal = (means - means.mean())[phase]
    return {"trend": trend, "seasonal": seasonal, "resid": y - trend - seasonal}


def mstl(s: pd.Series, periods=(24, 168)) -> pd.DataFrame:
    from statsmodels.tsa.seasonal import MSTL

    filled = s.interpolate(limit_direction="both")  # MSTL can't take gaps; long gaps are masked after
    res = MSTL(filled.to_numpy(), periods=list(periods)).fit()
    out = pd.DataFrame({"observed": s.to_numpy(), "trend": res.trend}, index=s.index)
    for i, p in enumerate(periods):
        out[f"seasonal_{p}"] = res.seasonal[:, i]
    out["resid"] = np.where(s.notna(), res.resid, np.nan)
    return out


def robust_z(x) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    return (x - med) / mad
