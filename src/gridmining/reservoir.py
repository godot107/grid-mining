"""1. Reservoir sampling: a fair fixed-size sample from a stream of unknown length.

Reservoir (Vitter's Algorithm R): keep the first k items; item n (n > k) replaces a uniformly chosen
slot with probability k/n. After any n items, each one is in the sample with probability exactly k/n.

BiasedReservoir (Aggarwal 2006, "Data Mining: The Textbook" s.12.2.1.1): recent items should count
more. Natural capacity 1/lambda; every arrival is inserted; with probability F (the fraction of the
reservoir already full) it overwrites a random slot, otherwise it is appended. Once full, an item that
arrived d steps ago is still present with probability ~ exp(-lambda * d).
Space-constrained variant (same section): with a smaller `capacity` n < 1/lambda, each arrival is first
admitted with probability p_in = n * lambda, then placed by the same rule; the decay rate is unchanged.
"""
from __future__ import annotations

import numpy as np


class Reservoir:
    def __init__(self, k: int, seed: int = 0):
        self.k, self.n, self.items = k, 0, []
        self.rng = np.random.default_rng(seed)

    def add(self, item) -> None:
        self.n += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.integers(self.n)  # uniform over 0..n-1; j < k happens with probability k/n
            if j < self.k:
                self.items[j] = item


class BiasedReservoir:
    def __init__(self, lam: float, capacity: int | None = None, seed: int = 0):
        natural = int(round(1 / lam))
        self.capacity = min(capacity or natural, natural)
        self.p_in = self.capacity * lam  # 1.0 at natural capacity
        self.lam, self.n, self.items = lam, 0, []
        self.rng = np.random.default_rng(seed)

    def add(self, item) -> None:
        self.n += 1
        if self.p_in < 1 and self.rng.random() >= self.p_in:
            return
        if self.rng.random() < len(self.items) / self.capacity:
            self.items[self.rng.integers(len(self.items))] = item
        else:
            self.items.append(item)


def sample(stream, k: int, seed: int = 0) -> list:
    r = Reservoir(k, seed)
    for x in stream:
        r.add(x)
    return r.items
