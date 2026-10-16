"""DTW checked against a brute-force recursion and its defining properties."""
from functools import lru_cache

import numpy as np

from gridmining.similarity import dtw, dtw_one_to_many, kmedoids, pairwise


def brute_dtw(a, b):
    @lru_cache(None)
    def d(i, j):
        if i == 0 and j == 0:
            return 0.0
        if i == 0 or j == 0:
            return np.inf
        return (a[i - 1] - b[j - 1]) ** 2 + min(d(i - 1, j), d(i, j - 1), d(i - 1, j - 1))
    return float(np.sqrt(d(len(a), len(b))))


def test_matches_brute_force_and_is_symmetric():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=7), rng.normal(size=7)
        assert abs(dtw(a, b) - brute_dtw(tuple(a), tuple(b))) < 1e-9
        assert abs(dtw(a, b) - dtw(b, a)) < 1e-9


def test_shift_is_cheap_for_dtw_expensive_for_euclid():
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    a, b = np.sin(t), np.sin(t - 2 * np.pi / 24)  # same shape, one hour later
    assert dtw(a, b, band=2) < 0.5 * np.linalg.norm(a - b)


def test_band_zero_is_euclidean_and_vectorised_matches_single():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5, 24))
    np.testing.assert_allclose(pairwise(X, band=0)[0], [np.linalg.norm(X[0] - x) for x in X], atol=1e-9)
    np.testing.assert_allclose(dtw_one_to_many(X[0], X, band=3), [dtw(X[0], x, band=3) for x in X])


def test_kmedoids_separates_obvious_groups():
    X = np.r_[np.zeros((10, 2)), np.full((10, 2), 10.0)] + np.random.default_rng(2).normal(0, 0.1, (20, 2))
    _, lab = kmedoids(pairwise(X, band=0), 2)
    assert len(set(lab[:10])) == 1 and len(set(lab[10:])) == 1 and lab[0] != lab[10]
