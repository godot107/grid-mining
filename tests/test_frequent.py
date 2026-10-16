"""Lossy counting and Count-Min guarantees, on a skewed (Zipf) stream with known true counts."""
from collections import Counter

import numpy as np

from gridmining.frequent import CountMinSketch, LossyCounting


def zipf_stream(n=60_000, seed=0):
    rng = np.random.default_rng(seed)
    return [f"x{v}" for v in rng.zipf(1.3, n) % 5_000]


def test_lossy_counting_guarantees():
    stream, eps, s = zipf_stream(), 0.001, 0.01
    lc = LossyCounting(eps)
    for x in stream:
        lc.add(x)
    true, n = Counter(stream), len(stream)
    out = lc.frequent(s)
    assert {k for k, c in true.items() if c >= s * n} <= set(out)          # no false negatives
    assert all(true[k] >= (s - eps) * n for k in out)                      # no badly wrong positives
    assert all(true[k] - eps * n <= c <= true[k] for k, c in out.items())  # undercount <= eps*N
    assert lc.max_entries <= lc.bound_entries()


def test_count_min_never_undercounts_and_rarely_overshoots():
    stream, eps, delta = zipf_stream(seed=1), 0.001, 0.01
    cms = CountMinSketch(eps, delta)
    for x in stream:
        cms.add(x)
    true, n = Counter(stream), len(stream)
    err = np.array([cms.estimate(k) - c for k, c in true.items()])
    assert err.min() >= 0
    assert (err > eps * n).mean() <= delta + 0.01
