"""2. Bloom filter: "have I seen this before?" in a few bits per item, never a false "no".

m bits, w hash functions. add(x): set the w bits x hashes to. x in f: True only if all w bits are set:
"definitely not seen" is always right; "seen" is wrong with probability ~ (1 - e^(-w n / m))^w after n
inserts. For a target false-positive rate p, the best size is m = -n ln p / (ln 2)^2 bits with
w = (m / n) ln 2 hashes (~9.6 bits per item for 1%).

Hashing: one 128-bit blake2b digest split into h1, h2 and the w indices h1 + i*h2 (mod m)
(Kirsch & Mitzenmacher 2006): as good as w independent hashes for this purpose, and one hash call.
"""
from __future__ import annotations

import hashlib
import math


def optimal(n: int, p: float) -> tuple[int, int]:
    """(m bits, w hashes) for n items at false-positive rate p."""
    m = math.ceil(-n * math.log(p) / math.log(2) ** 2)
    return m, max(1, round(m / n * math.log(2)))


def fp_theory(n: int, m: int, w: int) -> float:
    return (1 - math.exp(-w * n / m)) ** w


class BloomFilter:
    def __init__(self, m: int, w: int):
        self.m, self.w, self.n = m, w, 0
        self.bits = bytearray((m + 7) // 8)

    @classmethod
    def for_capacity(cls, n: int, p: float) -> "BloomFilter":
        return cls(*optimal(n, p))

    def _indexes(self, key: str):
        d = hashlib.blake2b(key.encode(), digest_size=16).digest()
        h1, h2 = int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1
        return [(h1 + i * h2) % self.m for i in range(self.w)]

    def add(self, key: str) -> None:
        for i in self._indexes(key):
            self.bits[i >> 3] |= 1 << (i & 7)
        self.n += 1

    def __contains__(self, key: str) -> bool:
        return all(self.bits[i >> 3] >> (i & 7) & 1 for i in self._indexes(key))

    def check_and_add(self, key: str) -> bool:
        """True if (probably) seen before; otherwise records it and returns False."""
        idx = self._indexes(key)
        if all(self.bits[i >> 3] >> (i & 7) & 1 for i in idx):
            return True
        for i in idx:
            self.bits[i >> 3] |= 1 << (i & 7)
        self.n += 1
        return False

    @property
    def nbytes(self) -> int:
        return len(self.bits)
