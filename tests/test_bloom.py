"""Bloom filter guarantees against the known answer."""
from gridmining.bloom import BloomFilter, fp_theory, optimal


def test_never_a_false_negative():
    f = BloomFilter.for_capacity(5_000, 0.01)
    keys = [f"k{i}" for i in range(5_000)]
    for k in keys:
        f.add(k)
    assert all(k in f for k in keys)


def test_false_positive_rate_matches_theory():
    n = 20_000
    m, w = optimal(n, 0.01)
    f = BloomFilter(m, w)
    for i in range(n):
        f.add(f"in{i}")
    probes = 50_000
    fp = sum(f"out{i}" in f for i in range(probes)) / probes
    assert abs(fp - fp_theory(n, m, w)) < 0.003 and abs(fp - 0.01) < 0.004


def test_sizing_rule():
    m, w = optimal(1_000_000, 0.01)
    assert 9.5 < m / 1_000_000 < 9.7 and w == 7


def test_check_and_add():
    f = BloomFilter(1024, 3)
    assert f.check_and_add("a") is False and f.check_and_add("a") is True and f.n == 1
