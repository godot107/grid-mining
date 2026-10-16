"""3. Frequent items in a stream without counting everything.

LossyCounting (Manku & Motwani 2002; Han & Kamber ch. 8, pp. 480-481): error eps. The stream is cut
into buckets of width 1/eps. Each tracked item stores (count f, max undercount delta). At each bucket
boundary, items with f + delta <= current bucket id are dropped: they can't be frequent.
Guarantees after N items: each reported count undercounts by at most eps*N; asking for support s
returns EVERY item with true count >= s*N (no false negatives), and anything returned has true count
>= (s - eps)*N. Memory: at most (1/eps) * log(eps*N) entries.

CountMinSketch (Cormode & Muthukrishnan 2005; Aggarwal s.12.2.4): depth d rows x width w counters,
one hash per row. add increments one counter per row; estimate = min over rows. Never undercounts;
overcounts by at most eps*N with probability >= 1 - delta when w = ceil(e/eps), d = ceil(ln(1/delta)).
Fixed memory whatever the number of distinct items, but it answers "how often is X?", not "which X
are frequent?" (pair it with a candidate list or a heap for that).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np


class LossyCounting:
    def __init__(self, eps: float):
        self.eps, self.width, self.n = eps, math.ceil(1 / eps), 0
        self.d: dict = {}
        self.max_entries = 0

    def add(self, item) -> None:
        self.n += 1
        bucket = math.ceil(self.n / self.width)
        e = self.d.get(item)
        if e is None:
            self.d[item] = [1, bucket - 1]
        else:
            e[0] += 1
        if self.n % self.width == 0:
            self.d = {k: v for k, v in self.d.items() if v[0] + v[1] > bucket}
        self.max_entries = max(self.max_entries, len(self.d))

    def frequent(self, s: float) -> dict:
        """Items whose count may be >= s*N (contains every truly frequent item)."""
        return {k: v[0] for k, v in self.d.items() if v[0] >= (s - self.eps) * self.n}

    def bound_entries(self) -> float:
        return (1 / self.eps) * math.log(max(self.eps * self.n, math.e))


class CountMinSketch:
    def __init__(self, eps: float, delta: float, seed: int = 0):
        self.eps, self.delta = eps, delta
        self.w, self.depth = math.ceil(math.e / eps), math.ceil(math.log(1 / delta))
        self.table = np.zeros((self.depth, self.w), dtype=np.int64)
        self.salts = [f"{seed}-{r}".encode().ljust(16, b"_")[:16] for r in range(self.depth)]
        self.n = 0

    def _cols(self, key: str):
        b = key.encode()
        return [int.from_bytes(hashlib.blake2b(b, digest_size=8, salt=s).digest(), "little") % self.w
                for s in self.salts]

    def add(self, key: str, count: int = 1) -> None:
        for r, c in enumerate(self._cols(key)):
            self.table[r, c] += count
        self.n += count

    def estimate(self, key: str) -> int:
        return int(min(self.table[r, c] for r, c in enumerate(self._cols(key))))

    @property
    def nbytes(self) -> int:
        return self.table.nbytes
