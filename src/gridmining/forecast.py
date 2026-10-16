"""6. Day-ahead forecasting, evaluated the honest way (rolling origin).

The task: at local midnight before day D, forecast its 24 hourly demands using only data up to then;
step forward one day and repeat. Everything is scored on days the models never trained on.

Models
- seasonal naive: same hour yesterday (lag 24) / same hour last week (lag 168).
- AR from scratch: fit_ar() is ordinary least squares on lagged values (y_t = c + sum phi_k y_{t-k} + e).
  For day-ahead use it becomes a direct ARX per hour of day: demand at hour h of day D from hour h of
  D-1 and D-7, the last observed hour (23:00 of D-1), D-1's mean, and weekday indicators. Refit daily
  on the trailing 365 days.
- SARIMA (statsmodels SARIMAX): (2,0,0)x(1,1,0,24) on the trailing 8 weeks; parameters re-estimated
  weekly, re-filtered daily with the latest data (apply), then forecast 24 steps.
- Holt-Winters (exponential smoothing, additive weekly season): smoothing parameters optimised weekly,
  then re-run daily with those parameters fixed.
- The operator's own day-ahead forecast (EIA-930 "Demand Forecast").

Metrics: MAPE, and MASE = MAE / MAE of the weekly seasonal naive in the training year (below 1 beats
"same hour last week" on its home turf).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def fit_ar(y: np.ndarray, p: int) -> np.ndarray:
    """OLS AR(p): returns [c, phi_1..phi_p]."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y) - p)] + [y[p - k:len(y) - k] for k in range(1, p + 1)])
    return np.linalg.lstsq(X, y[p:], rcond=None)[0]


def day_matrix(s: pd.Series) -> pd.DataFrame:
    """Local-time hourly series -> one row per complete 24-hour local day (DST change days dropped)."""
    g = s.groupby(s.index.date)
    rows = {d: x.to_numpy() for d, x in g if len(x) == 24}
    m = pd.DataFrame.from_dict(rows, orient="index")
    m.index = pd.to_datetime(m.index)
    return m


def arx_features(M: pd.DataFrame, day: pd.Timestamp, gap: int = 1) -> np.ndarray | None:
    """Per-hour feature matrix (24 x k) for forecasting `day` from earlier rows only.

    gap=1: data through the end of the previous day (midnight). gap=2: only through the end of the day
    before that, i.e. LESS information than an operator publishing on the morning before.
    """
    d1, d7 = day - pd.Timedelta(days=gap), day - pd.Timedelta(days=7)
    if d1 not in M.index or d7 not in M.index:
        return None
    y1, y7 = M.loc[d1].to_numpy(), M.loc[d7].to_numpy()
    if np.isnan(y1).any() or np.isnan(y7).any():
        return None
    wd = np.zeros(6)
    if day.dayofweek < 6:
        wd[day.dayofweek] = 1
    return np.column_stack([np.ones(24), y1, y7, np.full(24, y1[-1]), np.full(24, y1.mean()), np.tile(wd, (24, 1))])


def arx_forecast(M: pd.DataFrame, day: pd.Timestamp, window: int = 365, gap: int = 1) -> np.ndarray | None:
    x_day = arx_features(M, day, gap)
    if x_day is None:
        return None
    hist = M.loc[day - pd.Timedelta(days=window):day - pd.Timedelta(days=gap)]
    feats, targets = [], []
    for d in hist.index:
        f = arx_features(M, d, gap)
        y = M.loc[d].to_numpy()
        if f is not None and not np.isnan(y).any():
            feats.append(f); targets.append(y)
    if len(feats) < 60:
        return None
    F, Y = np.stack(feats), np.stack(targets)  # days x 24 x k, days x 24
    out = np.empty(24)
    for h in range(24):  # one regression per hour of day: each hour has its own dynamics
        beta = np.linalg.lstsq(F[:, h], Y[:, h], rcond=None)[0]
        out[h] = x_day[h] @ beta
    return out


class SarimaDayAhead:
    def __init__(self, order=(2, 0, 0), seasonal=(1, 1, 0, 24), window_hours=24 * 56, refit_days=7):
        self.order, self.seasonal, self.window, self.refit_days = order, seasonal, window_hours, refit_days
        self.res, self.age = None, 0

    failures = 0

    def forecast(self, history: pd.Series) -> np.ndarray | None:
        """None when the model can't be estimated on this window (counted in .failures): rolling SARIMA
        fits occasionally land on unstable parameters and the Kalman filter can't initialise."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = history.iloc[-self.window:].interpolate(limit_direction="both").to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for attempt in ("reuse", "refit"):
                try:
                    if attempt == "refit" or self.res is None or self.age >= self.refit_days:
                        self.res = SARIMAX(y, order=self.order, seasonal_order=self.seasonal).fit(disp=False)
                        self.age = 0
                    else:
                        self.res = self.res.apply(y)
                    self.age += 1
                    out = self.res.forecast(24)
                    recent = y[-168:]
                    # an exploding fit can be finite yet absurd: reject anything far outside last week's range
                    if np.isfinite(out).all() and out.min() > 0.5 * recent.min() and out.max() < 1.5 * recent.max():
                        return out
                except (np.linalg.LinAlgError, ValueError):
                    pass
            self.res, self.failures = None, self.failures + 1
            return None


class HoltWintersDayAhead:
    def __init__(self, season=168, window_hours=24 * 56, refit_days=7):
        self.season, self.window, self.refit_days = season, window_hours, refit_days
        self.params, self.age = None, 0

    def forecast(self, history: pd.Series) -> np.ndarray:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y = history.iloc[-self.window:].interpolate(limit_direction="both").to_numpy()
        model = ExponentialSmoothing(y, trend=None, seasonal="add", seasonal_periods=self.season)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.params is None or self.age >= self.refit_days:
                fit = model.fit()
                self.params = {k: fit.params[k] for k in ("smoothing_level", "smoothing_seasonal")}
                self.age = 0
            else:
                fit = model.fit(optimized=False, **self.params)
            self.age += 1
            return fit.forecast(24)


def best_lag(actual: pd.Series, fcst: pd.Series, lags=range(-2, 3)) -> int:
    """Hour shift that best aligns a published forecast with actuals (chosen on a PAST year only)."""
    err = {k: ((actual - fcst.shift(k)).abs() / actual).mean() for k in lags}
    return min(err, key=err.get)


def mase_scale(M: pd.DataFrame, year: int) -> float:
    """MAE of the weekly seasonal naive within `year` (the yardstick MASE divides by)."""
    a = M[M.index.year == year]
    prev = M.reindex(a.index - pd.Timedelta(days=7))
    return float(np.nanmean(np.abs(a.to_numpy() - prev.to_numpy())))
