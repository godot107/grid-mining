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
