"""SAX (Symbolic Aggregate approXimation; Lin, Keogh et al. 2003; Aggarwal ch. 14): turn a curve into a word.

1. z-normalise the curve (shape only); 2. PAA: average it over w equal chunks; 3. map each chunk average
to a letter using breakpoints that cut the standard normal into `a` equally likely bands. A 24-hour day
with w=4, a=3 becomes e.g. "acbc": night low, morning middle, afternoon high...
Equally likely bands mean each letter is used about equally often, which keeps symbol statistics balanced.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

LETTERS = "abcdefghij"


def breakpoints(a: int) -> np.ndarray:
    return norm.ppf(np.arange(1, a) / a)


def paa(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, float)
    return x.reshape(*x.shape[:-1], w, -1).mean(-1)


def words(X: np.ndarray, w: int = 4, a: int = 3) -> list[str]:
    """One SAX word per row of X (rows must divide evenly into w chunks)."""
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
    idx = np.searchsorted(breakpoints(a), paa(Z, w))
    return ["".join(LETTERS[i] for i in row) for row in idx]


def daily_word_segments(M, w: int = 4, a: int = 3):
    """Day matrix (rows = complete days) -> (pd.Series of words by date, list of gap-free segments)."""
    import pandas as pd

    M = M.dropna()
    seq = pd.Series(words(M.to_numpy(), w, a), index=M.index)
    breaks = (seq.index.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    return seq, [g.tolist() for _, g in seq.groupby(breaks)]
