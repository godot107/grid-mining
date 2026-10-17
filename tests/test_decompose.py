"""Decomposition recovers a planted trend, daily shape and outliers."""
import numpy as np

from gridmining.decompose import classical, robust_z


def test_classical_recovers_season_and_planted_outliers():
    rng = np.random.default_rng(0)
    n, period = 24 * 120, 24
    t = np.arange(n)
    shape = 10 * np.sin(2 * np.pi * t / period) + 4 * np.cos(4 * np.pi * t / period)
    y = 100 + 0.01 * t + shape + rng.normal(0, 1, n)
    spikes = [500, 1500, 2300]
    y[spikes] += [25, -30, 20]
    d = classical(y, period)
    ok = ~np.isnan(d["resid"])
    assert np.corrcoef(d["seasonal"][ok], shape[ok])[0, 1] > 0.99
    z = np.abs(robust_z(d["resid"]))
    assert set(np.argsort(np.nan_to_num(z))[-3:]) == set(spikes)


def test_robust_z_ignores_the_outliers_it_finds():
    x = np.r_[np.random.default_rng(1).normal(0, 1, 1000), 50.0]
    assert robust_z(x)[-1] > 30  # a plain z-score would be shrunk by the outlier's own variance


def test_hourly_starts_hours_and_leaves_long_gaps_missing():
    import pandas as pd

    from gridmining.decompose import hourly

    utc = pd.date_range("2025-01-01 01:00", periods=24 * 30, freq="h", tz="UTC")  # EIA: end of hour
    v = 1000.0 + (utc.hour.to_numpy() == 5) * 100
    df = pd.DataFrame({"ba": "X", "utc": utc, "demand": v})
    df = df.drop(index=list(range(100, 103)) + list(range(200, 210)))  # a 3-hour and a 10-hour gap
    s = hourly(df, "X")
    assert s.index[0] == pd.Timestamp("2025-01-01 00:00", tz="UTC")  # value ending 01:00 starts 00:00
    head = s.iloc[:96]  # before the gaps
    assert head[head.index.hour == 4].eq(1100).all()  # hour ending 05:00 is the hour starting 04:00
    assert s.iloc[100:103].notna().all()  # short gap filled
    assert s.iloc[200:210].isna().all()  # long gap untouched, not half-filled


def test_hourly_cleaning_never_looks_ahead():
    import pandas as pd

    from gridmining.decompose import hourly

    utc = pd.date_range("2025-01-01 01:00", periods=24 * 30, freq="h", tz="UTC")
    df = pd.DataFrame({"ba": "X", "utc": utc, "demand": 1000.0})
    later = df.copy()
    later.loc[later.index >= 24 * 20, "demand"] = 5000.0  # a jump in the future
    a, b = hourly(df, "X"), hourly(later, "X")
    cut = 24 * 20 - 1
    pd.testing.assert_series_equal(a.iloc[:cut], b.iloc[:cut])
