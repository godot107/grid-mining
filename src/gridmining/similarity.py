"""5. How alike are two curves? Euclidean distance vs dynamic time warping (DTW).

Euclidean compares hour 7 with hour 7. If one day's morning ramp comes an hour later, the curves look
far apart even though the shape is the same. DTW lets one series stretch in time to line up with the
other, by dynamic programming:
    D(i, j) = |a_i - b_j|^2 + min(D(i-1, j), D(i, j-1), D(i-1, j-1)),   distance = sqrt(D(n, n))
A Sakoe-Chiba band (|i - j| <= band) limits how far it may stretch: faster, and it stops absurd
alignments (e.g. matching a morning to an evening). band=0 is exactly Euclidean distance.
DTW is not a true metric (the triangle inequality can fail), which matters for some indexes/clusterers.
Aggarwal s.3.4.1.3 (p. 79).
"""
from __future__ import annotations

import numpy as np


def znorm(X: np.ndarray) -> np.ndarray:
    """Per-row z-normalisation: compare SHAPE, not level (a small utility vs a big one)."""
    X = np.asarray(X, float)
    return (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-12)


def dtw(a: np.ndarray, b: np.ndarray, band: int | None = None) -> float:
    return float(dtw_one_to_many(np.asarray(a, float), np.asarray(b, float)[None], band)[0])


def dtw_one_to_many(q: np.ndarray, X: np.ndarray, band: int | None = None) -> np.ndarray:
    """DTW from one series q (length n) to every row of X (m x n), vectorised over the rows."""
    n = len(q)
    band = n if band is None else band
    D = np.full((n + 1, n + 1, len(X)), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            cost = (q[i - 1] - X[:, j - 1]) ** 2
            D[i, j] = cost + np.minimum(np.minimum(D[i - 1, j], D[i, j - 1]), D[i - 1, j - 1])
    return np.sqrt(D[n, n])


def pairwise(X: np.ndarray, band: int | None = None) -> np.ndarray:
    """Full distance matrix (band=0 -> Euclidean)."""
    if band == 0:
        sq = (X ** 2).sum(1)
        return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
    return np.stack([dtw_one_to_many(x, X, band) for x in X])


def kmedoids(D: np.ndarray, k: int, seed: int = 0, restarts: int = 10, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """(medoid indexes, labels) minimising total distance to the medoid; works with ANY distance,
    including non-metric DTW (k-means would need averages, which DTW doesn't define)."""
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)
    for _ in range(restarts):
        med = rng.choice(len(D), k, replace=False)
        for _ in range(iters):
            lab = D[:, med].argmin(1)
            new = np.array([np.flatnonzero(lab == c)[D[np.ix_(lab == c, lab == c)].sum(1).argmin()] for c in range(k)])
            if set(new) == set(med):
                break
            med = new
        lab = D[:, med].argmin(1)
        cost = D[np.arange(len(D)), med[lab]].sum()
        if cost < best[0]:
            best = (cost, med, lab)
    return best[1], best[2]


def loo_1nn_accuracy(D: np.ndarray, y: np.ndarray) -> float:
    """Leave-one-out 1-nearest-neighbour accuracy: the standard way to compare time-series distances."""
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    return float((y[D.argmin(1)] == y).mean())
