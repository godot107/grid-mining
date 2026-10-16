"""8. Hidden Markov models with Gaussian emissions, from scratch, in log space.

A hidden state s_t (e.g. normal / stressed / holiday) evolves by a transition matrix A; each state
emits an observation x_t from its own Gaussian (mean mu_k, diagonal variance var_k); pi = start probs.
- forward:  log alpha_t(j) = log b_j(x_t) + logsumexp_i( log alpha_{t-1}(i) + log a_ij )  -> likelihood
- backward: log beta_t(i)  = logsumexp_j( log a_ij + log b_j(x_{t+1}) + log beta_{t+1}(j) )
- Viterbi:  forward with max instead of sum, plus back-pointers -> most likely state path
- Baum-Welch (EM): state posteriors from forward-backward, then weighted re-estimates of pi, A, mu, var.
  The likelihood never decreases, but EM finds LOCAL optima, hence several random restarts.
Log space because a product of thousands of probabilities underflows to 0.0 in floating point.
Jurafsky & Martin (2008) ch. 6 (forward p. 12, Viterbi p. 15 of the chapter).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class GaussianHMM:
    def __init__(self, k: int, seed: int = 0, var_floor: float = 1e-3):
        self.k, self.seed, self.var_floor = k, seed, var_floor

    def _log_b(self, X):
        X = X[:, None, :]
        return -0.5 * (np.log(2 * np.pi * self.var) + (X - self.mu) ** 2 / self.var).sum(-1)  # T x K

    def _forward(self, lb):
        T = len(lb)
        la = np.empty((T, self.k))
        la[0] = np.log(self.pi) + lb[0]
        logA = np.log(self.A)
        for t in range(1, T):
            la[t] = lb[t] + logsumexp(la[t - 1][:, None] + logA, axis=0)
        return la, logsumexp(la[-1])

    def _backward(self, lb):
        T = len(lb)
        lbeta = np.zeros((T, self.k))
        logA = np.log(self.A)
        for t in range(T - 2, -1, -1):
            lbeta[t] = logsumexp(logA + lb[t + 1] + lbeta[t + 1], axis=1)
        return lbeta

    def _init(self, X, rng):
        self.pi = np.full(self.k, 1 / self.k)
        self.A = np.full((self.k, self.k), 0.1 / (self.k - 1)) + np.eye(self.k) * (0.9 - 0.1 / (self.k - 1))
        self.mu = X[rng.choice(len(X), self.k, replace=False)].astype(float)
        self.var = np.tile(X.var(0), (self.k, 1))

    def _em(self, X, iters, tol):
        history = []
        for _ in range(iters):
            lb = self._log_b(X)
            la, ll = self._forward(lb)
            lbeta = self._backward(lb)
            gamma = np.exp(la + lbeta - ll)  # T x K posteriors
            logA = np.log(self.A)
            xi = np.exp(logsumexp(la[:-1, :, None] + logA + (lb[1:] + lbeta[1:])[:, None, :] - ll, axis=0))
            self.pi = gamma[0] + 1e-12
            self.pi /= self.pi.sum()
            self.A = xi / xi.sum(1, keepdims=True)
            w = gamma.sum(0)[:, None]
            self.mu = gamma.T @ X / w
            self.var = np.maximum(gamma.T @ X ** 2 / w - self.mu ** 2, self.var_floor)
            history.append(ll)
            if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
                break
        self.loglik_ = self._forward(self._log_b(X))[1]
        return history

    def fit(self, X, iters: int = 200, tol: float = 1e-5, restarts: int = 8) -> "GaussianHMM":
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(restarts):
            self._init(X, rng)
            hist = self._em(X, iters, tol)
            if best is None or self.loglik_ > best[0]:
                best = (self.loglik_, self.pi.copy(), self.A.copy(), self.mu.copy(), self.var.copy(), hist)
        self.loglik_, self.pi, self.A, self.mu, self.var, self.history_ = best
        return self

    def viterbi(self, X) -> np.ndarray:
        lb = self._log_b(np.asarray(X, float))
        T, logA = len(lb), np.log(self.A)
        delta = np.log(self.pi) + lb[0]
        back = np.zeros((T, self.k), dtype=int)
        for t in range(1, T):
            scores = delta[:, None] + logA
            back[t] = scores.argmax(0)
            delta = scores.max(0) + lb[t]
        path = np.empty(T, dtype=int)
        path[-1] = delta.argmax()
        for t in range(T - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    def posterior(self, X) -> np.ndarray:
        lb = self._log_b(np.asarray(X, float))
        la, ll = self._forward(lb)
        return np.exp(la + self._backward(lb) - ll)


def sample(pi, A, mu, sd, T, seed=0):
    """Draw (states, observations) from a Gaussian HMM: the known answer for tests and the notebook."""
    rng = np.random.default_rng(seed)
    s = np.empty(T, dtype=int)
    s[0] = rng.choice(len(pi), p=pi)
    for t in range(1, T):
        s[t] = rng.choice(len(pi), p=A[s[t - 1]])
    return s, rng.normal(np.asarray(mu)[s], np.asarray(sd)[s])
