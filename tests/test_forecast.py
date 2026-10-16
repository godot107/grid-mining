"""AR fitting recovers known coefficients; ARX uses only the past."""
import numpy as np
import pandas as pd

from gridmining.forecast import arx_forecast, day_matrix, fit_ar


def test_fit_ar_recovers_simulated_coefficients():
    rng = np.random.default_rng(0)
    y = np.zeros(20_000)
    for t in range(2, len(y)):
        y[t] = 5 + 0.6 * y[t - 1] - 0.2 * y[t - 2] + rng.normal()
    c, p1, p2 = fit_ar(y, 2)
    assert abs(p1 - 0.6) < 0.02 and abs(p2 + 0.2) < 0.02 and abs(c - 5) < 0.3


def test_arx_never_looks_at_the_target_day():
    idx = pd.date_range("2024-01-01", periods=24 * 400, freq="h", tz="America/Chicago")
    rng = np.random.default_rng(1)
    s = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(len(idx)) / 24) + rng.normal(0, 1, len(idx)), idx)
    M = day_matrix(s)
    day = M.index[380]
    a = arx_forecast(M, day)
    M2 = M.copy()
    M2.loc[day] = 1e9  # poison the target day: the forecast must not change
    np.testing.assert_allclose(a, arx_forecast(M2, day))
