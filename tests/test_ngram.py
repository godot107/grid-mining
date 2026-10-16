"""N-grams on a sequence from a known Markov chain; SAX basics."""
import math

import numpy as np

from gridmining.ngram import NGram
from gridmining.sax import breakpoints, words

P = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]])
V = ["a", "b", "c"]


def chain(n, seed):
    rng = np.random.default_rng(seed)
    s = [0]
    for _ in range(n - 1):
        s.append(rng.choice(3, p=P[s[-1]]))
    return [V[i] for i in s]


def entropy_rate():
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(abs(w - 1))]); pi /= pi.sum()
    return -sum(pi[i] * P[i, j] * math.log(P[i, j]) for i in range(3) for j in range(3))


def test_bigram_recovers_transitions_and_optimal_perplexity():
    train, test = chain(50_000, 0), chain(20_000, 1)
    for smoothing in ("addk", "kn"):
        m = NGram(2, V, smoothing=smoothing).fit(train)
        assert abs(m.prob(("a",), "a") - 0.7) < 0.02 and abs(m.prob(("c",), "c") - 0.4) < 0.02
        assert abs(m.perplexity(test) - math.exp(entropy_rate())) < 0.03


def test_probabilities_sum_to_one():
    m = NGram(3, V, smoothing="kn").fit(chain(2_000, 2))
    for ctx in [("a", "b"), ("c", "c"), ("b",)]:
        assert abs(sum(m.prob(ctx, w) for w in V) - 1) < 1e-9


def test_bigram_beats_unigram_on_markov_data():
    train, test = chain(20_000, 3), chain(5_000, 4)
    assert NGram(2, V).fit(train).perplexity(test) < NGram(1, V).fit(train).perplexity(test)


def test_sax_equiprobable_breakpoints_and_shape():
    assert np.allclose(breakpoints(3), [-0.4307, 0.4307], atol=1e-3)
    day = np.r_[np.zeros(6), np.ones(6), 2 * np.ones(6), np.ones(6)]  # low, mid, high, mid
    assert words(day[None], w=4, a=3) == ["abcb"]


def test_segments_never_count_across_a_gap():
    m = NGram(2, V, smoothing="addk").fit([["a", "a"], ["b", "b"]])
    assert m.counts[2][("a", "b")] == 0 and m.counts[2][("a", "a")] == 1
