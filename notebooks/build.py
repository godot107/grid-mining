"""Build the lesson notebooks, then execute them so outputs are embedded:

    .venv/bin/python notebooks/build.py 01
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_reservoir.ipynb

Each lesson: refresher -> from scratch, checked against a known answer -> grid mini-project -> industry uses.
Written for a general reader: short code cells that import src/, each preceded by plain-language text.
"""
import sys
from pathlib import Path

import nbformat as nbf


def lesson_01():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 1 · Reservoir sampling: a fair sample from a stream that never ends

**The situation:** reports keep arriving, from every US grid operator, every hour, for years. You want a
small sample (say 1,000 reports) for a dashboard or a quality check. You can't store everything first,
and you don't know how many reports there will be in total.

**The trick (Vitter's Algorithm R):** keep the first k reports. When report number *n* arrives
(n > k), keep it with probability **k / n**, overwriting a random slot. That's all.

**Why it's fair:** at any moment, *every* report seen so far is in the sample with the same probability,
k / n: early reports had an easy start but survived many later chances to be replaced; late ones
had a hard start but few threats left. The two effects cancel exactly.

**Common mistake:** "fair" treats a report from 2019 the same as one from an hour ago. A live
monitor usually wants recent data to count more: that is the *biased* reservoir in part 4.

📖 Aggarwal, *Data Mining: The Textbook*, §12.2.1.1 (p. 392); Han & Kamber, ch. 8 (p. 470).
""")
    code("""
%matplotlib inline
import numpy as np, pandas as pd, time
from matplotlib.figure import Figure
from gridmining import eia, plot, reservoir, stream
plot.style()
""")
    md("""
## 2 · Check it against a known answer

Stream the numbers 0–99 through a reservoir of size 10, and repeat 20,000 times. If the method is fair,
each number should end up in the sample in **10 / 100 = 10%** of the repeats, early or late.
""")
    code("""
n, k, trials = 100, 10, 20_000
counts = np.zeros(n)
for t in range(trials):
    r = reservoir.Reservoir(k, seed=t)
    for i in range(n):
        r.add(i)
    counts[r.items] += 1
share = counts / trials
print(f"inclusion rate: min {share.min():.3f}, max {share.max():.3f}, expected {k/n:.3f}")

f = Figure(figsize=(8, 2.6)); ax = f.subplots()
ax.bar(range(n), share, width=0.8, color=plot.SERIES[0], label="measured")
ax.axhline(k / n, color=plot.TEXT, lw=1, ls="--", label="k / n = 0.10")
ax.set(title="Every position in the stream is equally likely to be kept", xlabel="arrival position", ylabel="share of runs kept")
ax.set_ylim(0, 0.14); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
f
""")
    md("""
## 3 · Mini-project: a fair 1,000-report sample of seven years of the grid

The EIA-930 data: every US balancing authority (the operator that keeps supply equal to demand in its
area) reports demand, generation and a day-ahead forecast every hour. 2019–2025 is ~3.8 million
reports. We **replay** them in time order, as a live monitor would receive them, and keep 1,000.

The full table is the known answer: if the sample is fair, it should look like the full data in
*who* reported (which operators), *when* (which years) and *what* (the demand values).
""")
    code("""
df = eia.load(["ba", "utc", "demand", "imputed"])
t = time.perf_counter()
sample = pd.DataFrame(reservoir.sample(stream.replay(df), k=1000, seed=0))
print(f"{len(df):,} reports streamed in {time.perf_counter() - t:.1f} s; kept {len(sample):,} "
      f"({len(sample) / len(df):.3%}) in memory")
""")
    code("""
year = lambda t: t.dt.year.clip(upper=2025)  # the last hours of 31 Dec (local) fall on 1 Jan 2026 in UTC
by_year = pd.DataFrame({"full data": year(df.utc).value_counts(normalize=True),
                        "sample of 1,000": year(sample.utc).value_counts(normalize=True)}).sort_index()
f = Figure(figsize=(8, 2.8)); ax = f.subplots()
x = np.arange(len(by_year))
ax.bar(x - 0.2, by_year["full data"], 0.38, color=plot.SERIES[0], label="full data")
ax.bar(x + 0.2, by_year["sample of 1,000"], 0.38, color=plot.SERIES[1], label="sample of 1,000")
ax.set_xticks(x, by_year.index); ax.set(title="When: share of reports per year", ylabel="share")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
f
""")
    code("""
from scipy.stats import ks_2samp
full_d, samp_d = df.demand.dropna(), sample.demand.dropna()
q = [0.1, 0.25, 0.5, 0.75, 0.9]
print(pd.DataFrame({"full data": full_d.quantile(q), "sample": samp_d.quantile(q)}).round(0).rename_axis("demand quantile (MW)"))
print(f"\\nKolmogorov-Smirnov test, sample vs full demand: p = {ks_2samp(samp_d, full_d).pvalue:.2f} "
      "(a large p means no detectable difference)")

# (not ops.sample: that's the DataFrame.sample() method)
ops = pd.DataFrame({"share_full": df.ba.value_counts(normalize=True), "share_sample": sample.ba.value_counts(normalize=True)}).fillna(0)
tv = 0.5 * (ops.share_full - ops.share_sample).abs().sum()
# what does a perfectly fair 1,000-draw sample typically score? simulate it instead of guessing
rng = np.random.default_rng(0)
noise = [0.5 * np.abs(rng.multinomial(1000, ops.share_full) / 1000 - ops.share_full).sum() for _ in range(2000)]
lo, hi = np.percentile(noise, [2.5, 97.5])
print(f"who reported: total variation distance between operator mixes = {tv:.3f} "
      f"(0 = identical; fair 1,000-draw samples land between {lo:.3f} and {hi:.3f} 95% of the time)")
""")
    md("""
## 4 · When fair isn't what you want: the biased reservoir

A live dashboard cares about *now*. Aggarwal's biased reservoir keeps each report with a probability
that decays exponentially with its age: here tuned so a report's chance of still being kept halves
roughly every three weeks, in the same 1,000 slots.
""")
    code("""
per_hour = df.groupby("utc").size().mean()
lam = 1 / (per_hour * 24 * 30)          # decay rate per report: memory of roughly a month
biased = reservoir.BiasedReservoir(lam, capacity=1000, seed=0)
for r in stream.replay(df):
    biased.add(r)
recent = pd.DataFrame(biased.items)
end = df.utc.max()
age_fair = (end - sample.utc).dt.days
age_biased = (end - recent.utc).dt.days
print(f"median age: fair sample {age_fair.median():,.0f} days, biased sample {age_biased.median():,.0f} days "
      f"(theory: ln 2 / lambda = {np.log(2) / lam / per_hour / 24:,.0f} days)")

f = Figure(figsize=(8, 2.8)); ax = f.subplots()
bins = np.linspace(0, 2600, 53)
ax.hist(age_fair, bins, histtype="step", lw=2, color=plot.SERIES[0], label="fair reservoir")
ax.hist(age_biased, bins, histtype="step", lw=2, color=plot.SERIES[1], label="biased reservoir")
ax.set(title="How old are the reports each sample keeps?", xlabel="age at end of stream (days)", ylabel="reports kept")
ax.set_yscale("log"); ax.legend()
f
""")
    md("""
## 5 · Where industry uses it

- **Logs and clickstreams:** a fixed-size, fair sample of events for QA, labelling queues and dashboards,
  when the full stream is too big to keep (the classic database and analytics-engine use).
- **ML in production:** a sample of live model inputs to compare against training data (drift checks).
- **Biased version:** monitoring that should reflect *recent* behaviour (fraud patterns, sensor fleets).
- **Distributed systems:** each machine keeps its own reservoir and they merge with weighted sampling.

**Takeaways:** ~3.8 million reports went through, 1,000 stayed in memory, and the sample matched the full
data on who, when and what. A fair sample is the right default; when "recent matters more", the
biased reservoir changes the guarantee from "everyone equal" to "decays at a rate you choose".
""")
    return c


def lesson_02():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 2 · Bloom filter: "have I seen this before?" in a few bits

**The situation:** a pipeline pulls grid reports every hour. EIA re-publishes recent hours (late
reports, revisions), so each pull overlaps the last ones and the same (operator, hour) arrives
again and again. Before loading a report, the pipeline must ask: *already loaded?*

A Python `set` of every key answers exactly but grows without limit: tens of MB per year of keys.
A **Bloom filter** answers in a fixed, tiny amount of memory, with one kind of mistake allowed.

**How it works:** an array of *m* bits, all 0, and *w* hash functions.
- *Add* a key: hash it *w* ways and set those *w* bits to 1.
- *Query* a key: if any of its *w* bits is 0 → **definitely never added**. If all are 1 →
  **probably added** (other keys may have set those bits).

**The formula:** after *n* adds, the false-positive rate is ≈ **(1 − e^(−wn/m))^w**. For a target
rate *p*, use m = −n·ln p / (ln 2)² bits and w = (m/n)·ln 2 hashes: about **9.6 bits per key for 1%**.

**Common mistakes:** you can't delete (clearing a bit could erase other keys). And check *which*
mistake you're buying: here a false positive means a **new report wrongly skipped**.

📖 Aggarwal §12.2.2 (pp. 400–401); Leskovec et al., *Mining of Massive Datasets* §4.3.2.
""")
    code("""
%matplotlib inline
import sys, time, numpy as np, pandas as pd
from matplotlib.figure import Figure
from gridmining import bloom, eia, plot
plot.style()
""")
    md("""
## 2 · Check it against a known answer

Fill filters of different sizes with 20,000 keys, then probe 50,000 keys that were never added.
Every "yes" is a false positive. The measured rate should sit on the formula's curve.
""")
    code("""
n = 20_000
rows = []
for bits_per_key in [2, 4, 6, 8, 10, 12, 16]:
    m = bits_per_key * n
    w = max(1, round(bits_per_key * np.log(2)))
    f = bloom.BloomFilter(m, w)
    for i in range(n):
        f.add(f"in{i}")
    measured = np.mean([f"out{i}" in f for i in range(50_000)])
    rows.append({"bits per key": bits_per_key, "hashes w": w, "measured": measured, "formula": bloom.fp_theory(n, m, w)})
known = pd.DataFrame(rows)
print(known.round(4).to_string(index=False))
assert all(f"in{i}" in f for i in range(n)), "a false negative would break the guarantee"

f = Figure(figsize=(7, 2.8)); ax = f.subplots()
ax.plot(known["bits per key"], known["formula"], color=plot.SERIES[0], label="formula (1 − e^(−wn/m))^w")
ax.plot(known["bits per key"], known["measured"], "o", ms=8, color=plot.SERIES[1], label="measured")
ax.set_yscale("log"); ax.set(title="False-positive rate falls fast with memory", xlabel="bits per key", ylabel="false-positive rate")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
f
""")
    md("""
## 3 · Mini-project: de-duplicating a year of grid ingestion

Replay 2025 as an hourly pipeline: each pull delivers the reports for the **last 6 hours**, so every
report arrives 6 times. A Bloom filter sized for 1% false positives at the year's ~532,000 reports
decides what to load. The exact `set` gives the known answer.
""")
    code("""
df = eia.load(["ba", "utc"])
df = df[df.utc.dt.year == 2025]
keys = (df.ba + "|" + df.utc.astype("int64").astype(str)).to_numpy()
_, start = np.unique(df.utc.to_numpy(), return_index=True)
start = np.r_[start, len(df)]
WINDOW = 6

filt = bloom.BloomFilter.for_capacity(len(df), 0.01)
exact = set()
checks = loaded = wrongly_skipped = 0
expected_skips = 0.0  # formula, evaluated at the filter's fill level each time a NEW report arrives
t = time.perf_counter()
for h in range(len(start) - 1):
    for j in range(max(0, h - WINDOW + 1), h + 1):
        for k in keys[start[j]:start[j + 1]]:
            checks += 1
            is_new = k not in exact
            if is_new:
                expected_skips += bloom.fp_theory(filt.n, filt.m, filt.w)
                exact.add(k)
            if filt.check_and_add(k):
                wrongly_skipped += is_new
            else:
                loaded += 1
print(f"{checks:,} arrivals for {len(exact):,} distinct reports, {time.perf_counter() - t:.0f} s")
print(f"loaded {loaded:,}; new reports wrongly skipped: {wrongly_skipped:,} ({wrongly_skipped / len(exact):.2%}); "
      f"formula expected {expected_skips:,.0f}")
print(f"duplicates loaded twice: {loaded - (len(exact) - wrongly_skipped)} (a Bloom filter never lets one through)")
""")
    code("""
set_bytes = sys.getsizeof(exact) + sum(sys.getsizeof(k) for k in exact)
print(f"exact set: {set_bytes / 1e6:,.1f} MB   Bloom filter: {filt.nbytes / 1e6:,.2f} MB "
      f"({filt.m / filt.n:.1f} bits per report, {filt.w} hashes) -> {set_bytes / filt.nbytes:,.0f}x smaller")
""")
    md("""
Why 0.16% and not 1%? The filter was *sized* for 1% when full. Early in the year it is nearly empty
and almost never wrong; the error rate climbs toward 1% only as December fills it. Adding the formula
up at each arrival predicts the skips we measured.

**Is a skipped report acceptable?** That's a business decision, not a maths one. For a dashboard,
losing 0.16% of hours is fine. For billing it isn't; there, a Bloom filter is a *pre-check* that sends
"probably seen" keys on to an exact lookup in the database, which is how databases like Cassandra and
RocksDB use them: skip the disk read when the answer is "definitely not there".

## 4 · Where industry uses it

- **Databases** (Cassandra, HBase, RocksDB, Postgres BRIN-style indexes): skip disk reads for keys that
  aren't in a file.
- **Web crawlers:** "have I fetched this URL?" across billions of URLs.
- **Ingestion pipelines:** dedup at the edge, exactly this lesson.
- **Security:** checking passwords against breached-password lists, known-bad URLs.
- **CDNs:** cache an object only on its *second* request ("one-hit wonders" never get cached).

**Takeaways:** 3.2 million arrivals, 532,000 distinct reports. 0.64 MB of bits did the job of a
49.6 MB set (78× smaller): zero duplicates, 830 reports (0.16%) wrongly skipped where the formula
expected 882. Size the filter for the error you can afford *at its fullest*.
""")
    return c


LESSONS = {"01": ("01_reservoir.ipynb", lesson_01), "02": ("02_bloom.ipynb", lesson_02)}

if __name__ == "__main__":
    for key in sys.argv[1:] or LESSONS:
        name, fn = LESSONS[key]
        nb = nbf.v4.new_notebook(cells=fn(), metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
        nbf.write(nb, Path(__file__).with_name(name))
        print("wrote", name)
