"""7. N-gram models: predict the next symbol from the previous n-1.

P(w | context) is estimated from counts. Unseen combinations would get probability 0 (and an infinite
perplexity), so the counts are smoothed:
- add-k (Laplace when k=1): pretend every (context, symbol) pair was seen k extra times. Simple; with many
  possible symbols it hands too much probability to things that never happen.
- interpolated Kneser-Ney (Chen & Goodman 1998): subtract a discount d from every seen count and give the
  freed mass to a lower-order model; the lower orders count how many DIFFERENT contexts a symbol follows
  ("continuation counts") rather than raw frequency.
Perplexity = exp(-mean log P(next symbol)) on held-out data: the model's effective number of equally
likely choices per step (lower is better; the vocabulary size V is the know-nothing ceiling).
Jurafsky & Martin (2008) ch. 4.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


class NGram:
    def __init__(self, n: int, vocab: list[str], smoothing: str = "kn", k: float = 1.0, d: float = 0.75):
        self.n, self.vocab, self.V = n, list(vocab), len(vocab)
        self.smoothing, self.k, self.d = smoothing, k, d

    def fit(self, seq) -> "NGram":
        """seq: one list of symbols, or a list of segments (lists) split at gaps, so no n-gram spans a gap."""
        segments = seq if seq and isinstance(seq[0], list) else [seq]
        self.counts = [Counter() for _ in range(self.n + 1)]        # counts[m][(ctx..., w)], m = order
        self.ctx_counts = [Counter() for _ in range(self.n + 1)]
        self.followers = [defaultdict(set) for _ in range(self.n + 1)]  # distinct w after ctx
        self.left = [defaultdict(set) for _ in range(self.n + 1)]       # distinct left-extensions of (ctx, w)
        for seq in segments:
            for m in range(1, self.n + 1):
                for i in range(m - 1, len(seq)):
                    g = tuple(seq[i - m + 1:i + 1])
                    self.counts[m][g] += 1
                    self.ctx_counts[m][g[:-1]] += 1
                    self.followers[m][g[:-1]].add(g[-1])
                    if i - m >= 0:
                        self.left[m][g].add(seq[i - m])
        # continuation counts for lower orders: number of distinct symbols seen before the n-gram
        self.cont = [Counter({g: len(s) for g, s in self.left[m].items()}) for m in range(self.n + 1)]
        self.cont_ctx = [Counter() for _ in range(self.n + 1)]
        self.cont_followers = [defaultdict(set) for _ in range(self.n + 1)]
        for m in range(1, self.n):
            for g, c in self.cont[m].items():
                self.cont_ctx[m][g[:-1]] += c
                self.cont_followers[m][g[:-1]].add(g[-1])
        return self

    def prob(self, context: tuple, w: str) -> float:
        context = tuple(context)[-(self.n - 1):] if self.n > 1 else ()
        if self.smoothing == "addk":
            m = len(context) + 1
            return (self.counts[m][context + (w,)] + self.k) / (self.ctx_counts[m][context] + self.k * self.V)
        return self._kn(context, w, top=True)

    def _kn(self, context: tuple, w: str, top: bool) -> float:
        m = len(context) + 1
        if m == 1:  # base: discounted continuation unigram, interpolated with uniform
            counts = self.counts[1] if self.n == 1 else self.cont[1]
            total = sum(counts.values())
            if total == 0:
                return 1 / self.V
            seen = len(counts)
            return max(counts[(w,)] - self.d, 0) / total + self.d * seen / total / self.V
        counts, ctx_total, followers = ((self.counts[m], self.ctx_counts[m][context], self.followers[m][context]) if top
                                        else (self.cont[m], self.cont_ctx[m][context], self.cont_followers[m][context]))
        lower = self._kn(context[1:], w, top=False)
        if ctx_total == 0:
            return lower
        return max(counts[context + (w,)] - self.d, 0) / ctx_total + self.d * len(followers) / ctx_total * lower

    def log_probs(self, seq: list[str], history: list[str] = ()) -> list[float]:
        full = list(history) + list(seq)
        start = len(history)
        return [math.log(self.prob(tuple(full[max(0, i - self.n + 1):i]), full[i])) for i in range(start, len(full))]

    def perplexity(self, seq, history: list[str] = ()) -> float:
        """Perplexity of seq (or of a list of segments), the first predictions may use `history`."""
        if seq and isinstance(seq[0], list):
            logp = [lp for k, seg in enumerate(seq) for lp in self.log_probs(seg, history if k == 0 else ())]
        else:
            logp = self.log_probs(seq, history)
        return math.exp(-sum(logp) / len(logp))

    def predict(self, context) -> str:
        return max(self.vocab, key=lambda w: self.prob(tuple(context), w))
