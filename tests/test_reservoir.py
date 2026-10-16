"""Reservoir guarantees checked against the known answer (no grid data needed)."""
import numpy as np
from scipy.stats import chisquare

from gridmining.reservoir import BiasedReservoir, Reservoir


def test_every_item_kept_with_probability_k_over_n():
    n, k, trials = 50, 5, 20_000
    counts = np.zeros(n)
    for t in range(trials):
        r = Reservoir(k, seed=t)
        for i in range(n):
            r.add(i)
        counts[r.items] += 1
    np.testing.assert_allclose(counts / trials, k / n, atol=0.01)
    assert chisquare(counts).pvalue > 0.001  # no item favoured


def test_sample_size_never_exceeds_k():
    r = Reservoir(10, seed=1)
    for i in range(5):
        r.add(i)
    assert len(r.items) == 5
    for i in range(5, 1000):
        r.add(i)
    assert len(r.items) == 10


def test_biased_reservoir_forgets_exponentially():
    lam, n, trials = 0.01, 2_000, 300
    ages = np.zeros(n)
    for t in range(trials):
        r = BiasedReservoir(lam, seed=t)
        for i in range(n):
            r.add(i)
        ages[n - 1 - np.array(r.items)] += 1
    p = ages / trials  # P(item of age d still present)
    d = np.arange(50, 400)
    slope = np.polyfit(d, np.log(np.maximum(p[d], 1e-9)), 1)[0]
    assert abs(slope + lam) < 0.003  # log-retention falls at rate ~lambda
    assert len(r.items) <= r.capacity


def test_space_constrained_biased_reservoir_keeps_the_decay_rate():
    lam, cap, n, trials = 0.002, 100, 6_000, 300
    ages = np.zeros(n)
    for t in range(trials):
        r = BiasedReservoir(lam, capacity=cap, seed=t)
        for i in range(n):
            r.add(i)
        ages[n - 1 - np.array(r.items)] += 1
    assert len(r.items) <= cap
    d = np.arange(100, 1500)
    p = ages / trials
    slope = np.polyfit(d, np.log(np.maximum(p[d], 1e-9)), 1)[0]
    assert abs(slope + lam) < 0.0006
