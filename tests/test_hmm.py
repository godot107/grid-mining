"""HMM recovers known parameters and states from simulated data."""
from itertools import permutations

import numpy as np
import pytest

from gridmining.hmm import GaussianHMM, sample

PI = np.array([0.6, 0.3, 0.1])
A = np.array([[0.95, 0.04, 0.01], [0.10, 0.85, 0.05], [0.20, 0.10, 0.70]])
MU = np.array([[0.0, 0.0], [3.0, 1.0], [-2.0, 4.0]])
SD = np.array([[1.0, 1.0], [0.8, 0.8], [1.2, 1.0]])


@pytest.fixture(scope="module")
def known():
    """One fit shared by all tests (EM in pure Python is the slow part)."""
    s, X = sample(PI, A, MU, SD, 2_000, seed=0)
    return s, X, GaussianHMM(3, seed=1).fit(X, restarts=3)


def best_perm(true_mu, est_mu):
    return min(permutations(range(len(true_mu))), key=lambda p: np.abs(est_mu[list(p)] - true_mu).sum())


def test_recovers_means_transitions_and_states(known):
    s, X, m = known
    p = list(best_perm(MU, m.mu))  # EM's state labels are arbitrary: match them first
    assert np.abs(m.mu[p] - MU).max() < 0.25
    assert np.abs(m.A[np.ix_(p, p)] - A).max() < 0.08
    inv = np.argsort(p)
    assert (inv[m.viterbi(X)] == s).mean() > 0.9


def test_em_likelihood_never_decreases(known):
    _, _, m = known
    assert np.all(np.diff(m.history_) > -1e-6)


def test_posteriors_are_probabilities(known):
    _, X, m = known
    g = m.posterior(X[:200])
    assert np.allclose(g.sum(1), 1) and (g >= 0).all()
