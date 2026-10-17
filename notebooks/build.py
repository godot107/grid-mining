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


def lesson_03():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 3 · Lossy counting and Count-Min: what's frequent, without counting everything

**The situation:** a stream of *events* (here, grid data-quality problems), each tagged with a key,
and one question: **which keys are frequent?** Counting every key exactly needs one counter per
distinct key; on the internet (IP addresses, search queries) that's billions.

**Lossy counting** (Manku & Motwani): pick an error ε. Cut the stream into buckets of 1/ε events. Keep
a counter only for keys that *might* still turn out frequent; at each bucket boundary, drop keys whose
count is too small to ever catch up.
- **Guarantee:** every count is short by at most **εN**, and asking for keys above a share *s* returns
  **every** key that truly is (no misses), plus possibly a few just below (between (s − ε)N and sN).

**Count-Min sketch** (Cormode & Muthukrishnan): a small grid of counters, *d* rows × *w* columns, one
hash per row. Each event adds 1 to one counter per row; a key's estimate is the **minimum** over its
rows (the row least polluted by other keys).
- **Guarantee:** never too low, and too high by at most **εN** with probability 1 − δ, using
  w = ⌈e/ε⌉ and d = ⌈ln 1/δ⌉. Fixed memory, however many keys show up.

**Common mistake:** both errors are relative to **N**, the whole stream. A key seen 12 times in a
stream of 500,000 is pure noise to these methods. They're for the *heavy hitters*, not the long tail.

📖 Han & Kamber ch. 8 (pp. 480–481); Aggarwal §12.2.4 (Count-Min).
""")
    code("""
%matplotlib inline
import sys, numpy as np, pandas as pd
from collections import Counter
from matplotlib.figure import Figure
from gridmining import eia, frequent, plot
plot.style()
""")
    md("""
## 2 · Check it against a known answer

A skewed stream (Zipf: a few keys are very common, most are rare, like real traffic) of 60,000 events
over 5,000 keys. The exact counts are known, so we can measure each method's error against its promise.
""")
    code("""
rng = np.random.default_rng(0)
toy = [f"x{v}" for v in rng.zipf(1.3, 60_000) % 5_000]
true, n = Counter(toy), len(toy)
eps, s = 0.001, 0.01
lc, cms = frequent.LossyCounting(eps), frequent.CountMinSketch(eps, delta=0.01)
for x in toy:
    lc.add(x); cms.add(x)
found = lc.frequent(s)
truly = {k for k, c in true.items() if c >= s * n}
print(f"lossy counting: {len(truly)} keys truly above {s:.0%}; all found: {truly <= set(found)}; "
      f"{len(found) - len(truly)} extra just below; worst undercount {max(true[k] - c for k, c in found.items())} "
      f"(promise <= {eps * n:.0f}); peak memory {lc.max_entries} counters for {len(true)} distinct keys")
over = np.array([cms.estimate(k) - c for k, c in true.items()])
print(f"count-min: never under (min error {over.min()}); over by more than eps*N={eps * n:.0f} for "
      f"{(over > eps * n).mean():.2%} of keys (promise <= 1%); {cms.depth} x {cms.w} counters")

f = Figure(figsize=(7, 2.8)); ax = f.subplots()
vals, cnts = np.unique(over, return_counts=True)
ax.bar(vals, cnts, width=0.9, color=plot.SERIES[0], label="keys per overcount")
ax.axvline(eps * n, color=plot.TEXT, ls="--", lw=1, label="promise εN")
ax.set(title="Count-Min overcounts, never undercounts", xlabel="estimate − true count", ylabel="keys")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
f
""")
    md("""
## 3 · Mini-project: where do the grid's data-quality problems come from?

Every hourly report can raise a problem event:
- **forecast miss:** the operator's own day-ahead forecast was off by more than 10%;
- **imputed:** EIA had to fill in a missing or implausible value;
- **negative demand:** physically meaningless for a demand figure;
- **missing demand:** from an operator that normally reports it.

Each event's key is *problem | operator | year*. We stream them in time order and ask for every key
holding at least **0.5%** of all events, with ε = 0.05%. The exact `Counter` is the known answer.
(A first try keyed by *month* found nothing: a month has only 744 hours, below the ~2,900-event
threshold. Heavy hitters are relative to the whole stream, the "common mistake" above in action.)
""")
    code("""
df = eia.load(["ba", "utc", "demand", "demand_forecast", "imputed"])
reports_demand = set(df.loc[df.demand.notna(), "ba"])
err = (df.demand - df.demand_forecast).abs() / df.demand.where(df.demand > 0)
kinds = {"forecast miss": err > 0.10, "imputed": df.imputed, "negative demand": df.demand < 0,
         "missing demand": df.demand.isna() & df.ba.isin(reports_demand)}
year = df.utc.dt.year.clip(upper=2025).astype(str)  # last UTC hours of 2025 fall in 2026
events = pd.concat([pd.DataFrame({"utc": df.utc[m], "key": kind + " | " + df.ba[m] + " | " + year[m]})
                    for kind, m in kinds.items()]).sort_values("utc", kind="stable")
keys = events.key.to_list()
print(f"{len(keys):,} problem events from {len(df):,} reports; {events.key.nunique():,} distinct keys")
print(pd.Series({k: int(m.sum()) for k, m in kinds.items()}).to_string())
""")
    code("""
EPS, S = 0.0005, 0.005
lc = frequent.LossyCounting(EPS)
cms = frequent.CountMinSketch(EPS, delta=0.01)
for k in keys:
    lc.add(k); cms.add(k)
exact, N = Counter(keys), len(keys)
found = lc.frequent(S)
truly = {k for k, c in exact.items() if c >= S * N}
print(f"threshold {S:.1%} of events = {S * N:,.0f}; truly frequent keys: {len(truly)}; found all: {truly <= set(found)}; "
      f"extra near-misses: {len(set(found) - truly)}")
print(f"worst lossy undercount {max(exact[k] - c for k, c in found.items())} (promise <= {EPS * N:.0f}); "
      f"count-min worst overcount on these keys {max(cms.estimate(k) - exact[k] for k in found)} (promise <= {EPS * N:.0f} w.p. 99%)")
top = pd.DataFrame([{"problem | operator | year": k, "exact": exact[k], "lossy counting": found[k], "count-min": cms.estimate(k)}
                    for k in sorted(found, key=lambda k: -exact[k])])
top.head(12)
""")
    code("""
dict_bytes = sys.getsizeof(exact) + sum(sys.getsizeof(k) + 28 for k in exact)  # keys + int counters
lossy_bytes = lc.max_entries * (dict_bytes / len(exact))
print(f"exact counter: {len(exact):,} keys ≈ {dict_bytes / 1e6:.2f} MB")
print(f"lossy counting: at most {lc.max_entries:,} keys held ≈ {lossy_bytes / 1e6:.2f} MB (bound {lc.bound_entries():,.0f} keys)")
print(f"count-min: {cms.depth} x {cms.w} counters = {cms.nbytes / 1e6:.2f} MB, fixed no matter how many keys")

parts = top["problem | operator | year"].str.split(" | ", regex=False)  # literal "|", not a regex OR
by_ba = top.assign(problem=parts.str[0], operator=parts.str[1])
summary = by_ba.groupby(["problem", "operator"]).exact.agg(["count", "sum"]).rename(
    columns={"count": "frequent years", "sum": "events"}).sort_values("events", ascending=False)
summary.head(10)
""")
    code("""
# Operators whose day-ahead forecast misses by >10% in most hours look like a broken or differently
# defined forecast field, not bad forecasting: lesson 6 excludes them from "beat the operator".
miss_rate = kinds["forecast miss"].groupby(df.ba).sum() / df.demand.notna().groupby(df.ba).sum().replace(0, np.nan)
suspect = miss_rate[miss_rate > 0.5].sort_values(ascending=False)
print("forecast field suspect (missed by >10% in over half of all hours):", suspect.round(2).to_dict())
import json; from pathlib import Path
Path("../results").mkdir(exist_ok=True)
Path("../results/suspect_forecast_bas.json").write_text(json.dumps(suspect.round(4).to_dict(), indent=2))

share = summary.events.head(8)[::-1]
f = Figure(figsize=(7, 3.2)); ax = f.subplots()
ax.barh([f"{p} · {o}" for p, o in share.index], share.values, color=plot.SERIES[0], height=0.7)
ax.set(title="Data-quality hot spots: events in heavy-hitter years", xlabel="events")
f
""")
    md("""
## 4 · Where industry uses it

- **Networks:** the top talkers in packet streams (DDoS sources, bandwidth hogs), in router memory.
- **Search and social:** trending queries and hashtags in real time.
- **Retail and ads:** top products, top publishers, frequency capping (how often has this user seen
  this ad?) with Count-Min.
- **ML features:** counts of high-cardinality categories (user, item, IP) for real-time models.
- **Databases:** Count-Min style sketches power approximate `GROUP BY` / top-k in streaming SQL engines.

**Takeaways:**
- **The guarantees held on real data.** 577,731 problem events over 815 keys. Lossy counting found all
  62 keys above 0.5%, plus 7 near-misses (allowed by its promise), with a worst undercount of 1 against
  a promise of ≤ 289. Count-Min's worst overcount on those keys was 0.
- **At this scale exact counting is cheaper.** The exact counter (815 keys, ~0.1 MB) is smaller than the
  Count-Min grid (0.22 MB). Sketches pay off at millions of distinct keys (IP addresses, queries), not
  hundreds. Knowing when *not* to use them is part of the skill.
- **The hot spots are forecast fields, not grid physics.** Almost every heavy hitter is "forecast miss"
  at the same few operators, year after year (FPC misses its own day-ahead forecast by >10% in ~99% of
  hours). That points to a broken or differently defined forecast field, so lesson 6 excludes these
  operators (`results/suspect_forecast_bas.json`) rather than "beating" a broken baseline.
""")
    return c


def lesson_04():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 4 · Decomposition: what's normal, and what isn't

**The idea:** split a series into parts you can explain, and look at what's left over.

&nbsp;&nbsp;&nbsp;&nbsp;**demand = trend + daily cycle + weekly cycle + residual**

- **Trend:** the slow drift: growth, and here also the summer/winter swing (too slow to be a "cycle"
  over a few weeks).
- **Seasonal parts:** shapes that repeat: the 24-hour day (morning ramp, evening peak) and the
  168-hour week (weekends are lower).
- **Residual:** what the regular patterns don't explain: weather extremes, outages, holidays, data errors.

The classical method: trend = moving average over one period; seasonal = the average detrended value at
each hour of the cycle. **MSTL** does this robustly for several periods at once (daily and weekly).

**Common mistake:** an outlier is a big *residual*, not a big *value*. A record August afternoon is
expected (it's August, it's 5 pm). 60 GW on a mild Sunday night would be the anomaly. We score residuals
with a **robust z** (median and MAD), so the outliers don't distort their own yardstick.

📖 Brownlee, *Intro to Time Series Forecasting with Python* ch. 12; Vishwas & Patel ch. 1 (p. 15);
Aggarwal ch. 14.
""")
    code("""
%matplotlib inline
import numpy as np, pandas as pd
from matplotlib.figure import Figure
from gridmining import decompose, eia, plot
plot.style()
""")
    md("""
## 2 · Check it against a known answer

120 days of synthetic hourly data: a slow trend, a known daily shape, noise, and **three planted
outliers**. The classical decomposition, written from scratch, should give back the shape and find
exactly those three hours.
""")
    code("""
rng = np.random.default_rng(0)
n, period = 24 * 120, 24
t = np.arange(n)
shape = 10 * np.sin(2 * np.pi * t / period) + 4 * np.cos(4 * np.pi * t / period)
y = 100 + 0.01 * t + shape + rng.normal(0, 1, n)
planted = [500, 1500, 2300]
y[planted] += [25, -30, 20]
d = decompose.classical(y, period)
z = decompose.robust_z(d["resid"])
found = sorted(np.argsort(np.nan_to_num(np.abs(z)))[-3:])
ok = ~np.isnan(d["resid"])
print(f"daily shape recovered: correlation {np.corrcoef(d['seasonal'][ok], shape[ok])[0, 1]:.4f}; "
      f"planted outliers at {planted}, top-3 |z| at {found}")

f = Figure(figsize=(8, 2.6)); ax = f.subplots()
ax.plot(t[:24 * 3], shape[:24 * 3], color=plot.SERIES[0], label="true daily shape")
ax.plot(t[:24 * 3], d["seasonal"][:24 * 3], color=plot.SERIES[1], ls="--", label="recovered")
ax.set(title="The seasonal part comes back", xlabel="hour", ylabel="MW (synthetic)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
f
""")
    md("""
## 3 · Mini-project: the anatomy of ERCOT (Texas) demand, 2019–2025

Hourly demand in local time. One cleaning step first: **impossible values** are reporting errors,
not anomalies. Zero or negative demand, and anything outside 0.25×–3× the surrounding two weeks'
median, become gaps. (The extreme case is in PJM, below.)
""")
    code("""
df = eia.load(["ba", "utc", "demand"])
s = decompose.hourly(df, "ERCO")
d = decompose.mstl(s)
d["z"] = decompose.robust_z(d.resid)
print(f"{len(s):,} hours, {int(s.isna().sum())} unusable; residual sd {d.resid.std():,.0f} MW "
      f"vs demand sd {s.std():,.0f} MW: the patterns explain {1 - d.resid.var() / s.var():.0%} of the variation")

wk = d.loc["2023-07-10":"2023-07-23"]
f = Figure(figsize=(8, 5)); axs = f.subplots(3, 1, sharex=True)
axs[0].plot(wk.index, wk.observed, color=plot.SERIES[0]); axs[0].set_title("Observed demand (MW), two weeks of July 2023")
axs[1].plot(wk.index, wk.seasonal_24, color=plot.SERIES[0]); axs[1].set_title("Daily cycle")
axs[2].plot(wk.index, wk.seasonal_168, color=plot.SERIES[0]); axs[2].set_title("Weekly cycle (weekends lower)")
f.tight_layout()
f
""")
    md("""
### Do the biggest residuals land on known events?

Pre-specified before looking: **Winter Storm Uri** (13–19 Feb 2021, ERCOT) and **Winter Storm Elliott**
(23–25 Dec 2022, eastern US). Other top days are listed as found, not pre-specified.
""")
    code("""
KNOWN = {"Winter Storm Uri": ("2021-02-13", "2021-02-19"), "Winter Storm Elliott": ("2022-12-23", "2022-12-25")}
def label(day):
    for name, (a, b) in KNOWN.items():
        if pd.Timestamp(a).date() <= day <= pd.Timestamp(b).date():
            return name
    return "found, not pre-specified"
day = d.groupby(d.index.date).agg(z=("z", "mean"), demand=("observed", "mean"))
top = day.reindex(day.z.abs().sort_values(ascending=False).index).head(10)
top.assign(event=[label(x) for x in top.index]).round({"z": 1, "demand": 0})
""")
    code("""
uri = day.loc[pd.Timestamp("2021-02-10").date():pd.Timestamp("2021-02-22").date()]
f = Figure(figsize=(8, 2.8)); ax = f.subplots()
ax.bar([str(x)[5:] for x in uri.index], uri.z, color=[plot.SERIES[0] if v >= 0 else plot.SERIES[1] for v in uri.z], width=0.8)
ax.axhline(0, color=plot.MUTED, lw=1)
ax.set(title="Uri in the residual: a surge, then demand that couldn't be served", ylabel="mean daily residual (robust z)")
f
""")
    md("""
**Reading Uri:** demand surged as the cold arrived (13–14 Feb, z ≈ +3 to +5), then dropped *below*
normal on 15–17 Feb while it was still freezing. Demand can't fall in a deep freeze; what fell was
**served** demand, because the grid ran rotating outages. The decomposition knows nothing about
temperature, so it can't say how much demand went unserved. It does show *when* the grid stopped
behaving like itself.

### The common mistake, shown: the same value can be normal or an anomaly
""")
    code("""
month = pd.to_datetime(pd.Series(day.index, index=day.index)).dt.month
summer = day[month.isin([6, 7, 8, 9])].sort_values("demand", ascending=False).head(5)
winter = day[month.isin([12, 1, 2])].sort_values("demand", ascending=False).head(5)
print("ERCOT's five highest-demand SUMMER days:"); print(summer.round({"z": 1, "demand": 0}).to_string())
print("\\nERCOT's five highest-demand WINTER days:"); print(winter.round({"z": 1, "demand": 0}).to_string())
""")
    md("""
Both lists sit around 70 GW. In August that's what the trend and cycles predict, so the residuals are
ordinary. In January the same level is far outside the pattern, so the winter days are anomalies. Judge
a value against what was *expected then*, not against the overall range.
""")
    md("""
## 4 · PJM (13 states + DC): a data error, then Elliott
""")
    code("""
raw = df[df.ba == "PJM"].set_index("utc").demand
print(f"largest raw PJM value: {raw.max():,.0f} MW (≈ 2^31 − 1 = 2,147,483,647, likely a 32-bit integer overflow placeholder), "
      f"typical {raw.median():,.0f} MW")
sp = decompose.hourly(df, "PJM")
dp = decompose.mstl(sp)
dp["z"] = decompose.robust_z(dp.resid)
dayp = dp.groupby(dp.index.date).agg(z=("z", "mean"), demand=("observed", "mean"))
topp = dayp.reindex(dayp.z.abs().sort_values(ascending=False).index).head(8)
topp.assign(event=[label(x) for x in topp.index]).round({"z": 1, "demand": 0})
""")
    md("""
## 5 · Where industry uses it

- **Utilities and grid operators:** load studies, weather normalisation, spotting meter and telemetry errors.
- **Retail and supply chain:** separate promotion effects from weekly and holiday seasonality.
- **Web and IT operations:** alert on residuals, so a Monday-morning traffic peak doesn't page anyone.
- **Finance and economics:** seasonally adjusted series (unemployment, retail sales) are exactly this.

**Takeaways:**
- **Three regular patterns explain 96% of ERCOT's hourly variation:** trend, the daily cycle and the
  weekly cycle. The other 4% is where the stories are.
- **Both pre-specified storms surface.** Elliott is ERCOT's top residual day and PJM's (z 6.5 and 4.8).
  Uri shows as a surge then a collapse in served demand, the signature of rotating outages.
  Other top days (e.g. PJM 31 Jan 2019, the timing of that winter's polar vortex) weren't pre-specified,
  so they're leads, not results.
- **Clean before you detect.** One raw PJM value was ~2.1 billion MW (24,000× normal), almost
  certainly an integer-overflow placeholder. Left in, it was every "anomaly" PJM had. Impossible values
  are a data-quality job; residuals are for surprises that are physically possible.
""")
    return c


def lesson_05():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 5 · How alike are two days? Euclidean distance vs dynamic time warping

**Euclidean distance** compares hour 7 with hour 7, hour 8 with hour 8, and adds up the gaps. Simple
and fast, but if one day's morning ramp comes an hour later, the two look far apart even though the
*shape* is the same.

**Dynamic time warping (DTW)** lets one series stretch or compress in time to line up with the other.
It finds the cheapest alignment by dynamic programming:

&nbsp;&nbsp;&nbsp;&nbsp;D(i, j) = (aᵢ − bⱼ)² + min( D(i−1, j), D(i, j−1), D(i−1, j−1) )

A **band** limits how far it may stretch (here ±1–3 hours). A band of 0 is plain Euclidean distance.

**Common mistakes:**
- **Z-normalise first** if you care about *shape* (each day rescaled to mean 0, spread 1). Otherwise a big
  operator is never "similar" to a small one.
- **DTW isn't a true distance** (the triangle inequality can fail). Use clusterers that only need
  pairwise distances, like k-medoids, not k-means.
- **Warping isn't free.** If *when* something happens is the signal, warping erases it. This lesson
  measures that.

📖 Aggarwal §3.4.1.3 (p. 79) and ch. 14; Nielsen, *Practical Time Series Analysis* (distance metrics).
""")
    code("""
%matplotlib inline
import numpy as np, pandas as pd
from matplotlib.figure import Figure
from gridmining import decompose, eia, plot, similarity as sim
plot.style()
""")
    md("""
## 2 · Check it against a known answer

A daily-cycle curve and the *same* curve one hour later. Their shapes are identical, so a good
shape distance should call them close. DTW is also checked in the tests against a brute-force recursion.
""")
    code("""
t = np.arange(24)
a = np.sin(2 * np.pi * t / 24)
b = np.sin(2 * np.pi * (t - 1) / 24)
print(f"Euclidean {np.linalg.norm(a - b):.3f}   DTW (band 2) {sim.dtw(a, b, band=2):.3f}   "
      f"DTW (band 0) {sim.dtw(a, b, band=0):.3f}  <- band 0 is Euclidean")
f = Figure(figsize=(7, 2.6)); ax = f.subplots()
ax.plot(t, a, color=plot.SERIES[0], label="a day")
ax.plot(t, b, color=plot.SERIES[1], label="same day, one hour later")
ax.set(title="Same shape, shifted: DTW says close, Euclidean says far", xlabel="hour")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
f
""")
    md("""
## 3 · Mini-project: CAISO (California) day shapes, 2019–2025

Each complete local-time day becomes a 24-hour demand curve, z-normalised so only the *shape* counts.
First test: **leave-one-out 1-nearest-neighbour**. For every day, find its most similar other day and
check whether it shares the label: *weekday vs weekend*, and *season*. Whichever distance gets more
neighbours right captures more of what makes days different.
""")
    code("""
df = eia.load(["ba", "utc", "demand"])
s = decompose.hourly(df, "CISO")
days = s.groupby(s.index.date).apply(lambda x: x.to_numpy() if len(x) == 24 and x.notna().all() else None).dropna()
X = np.stack(days.to_list()); idx = pd.to_datetime(days.index); Z = sim.znorm(X)
weekend = np.asarray(idx.dayofweek >= 5, dtype=int)
season = np.asarray((idx.month % 12) // 3)
print(f"{len(Z):,} complete days (daylight-saving change days have 23 or 25 hours and are skipped)")
D = {0: sim.pairwise(Z, 0)}
for band in (1, 2, 3):
    D[band] = sim.pairwise(Z, band)
acc = pd.DataFrame([{"distance": "Euclidean" if b == 0 else f"DTW, band ±{b} h",
                     "weekday vs weekend": sim.loo_1nn_accuracy(D[b], weekend),
                     "season (4)": sim.loo_1nn_accuracy(D[b], season)} for b in D]).set_index("distance")
acc.round(3)
""")
    md("""
**DTW loses, a little, and loses more the more it's allowed to warp.** Grid days run on the clock:
people wake, commute and cook at set hours, and the sun rises when it rises. The *timing* of the peaks
is part of what separates a Saturday from a Tuesday, or August from January. Warping treats that timing
as noise and throws it away.

### Where warping does win: finding the same shape at a different time

Take 300 days, shift each by one hour (as a timestamp bug or a daylight-saving mix-up would), and ask
each distance to find the original among all 2,500+ days.
""")
    code("""
rng = np.random.default_rng(0)
q = rng.choice(len(Z), 300, replace=False)
shifted = sim.znorm(np.roll(X[q], 1, axis=1))  # wraps the last hour to the front: close enough for a test
hit_e = np.mean([np.linalg.norm(Z - shifted[i], axis=1).argmin() == q[i] for i in range(300)])
hit_d = np.mean([sim.dtw_one_to_many(shifted[i], Z, 2).argmin() == q[i] for i in range(300)])
print(f"found the original day: Euclidean {hit_e:.1%}   DTW (band 2) {hit_d:.1%}")
""")
    md("""
## 4 · Day archetypes with k-medoids

Cluster the day shapes into four **archetypes**. k-medoids picks real days as cluster centres, so each
archetype is an actual day you can look at, and it works with any distance. Euclidean won the test
above, so we use it. Each archetype is named by its measured shape, not by guesswork.
""")
    code("""
med, lab = sim.kmedoids(D[0], 4)
def describe(m):
    # m[k] is the hour ending k+1. Morning shoulder = 08:00-10:00; midday = 11:00-16:00.
    morning, midday = m[7:10].mean(), m[10:16]
    if midday.min() < morning - 0.3:
        mid = "midday dip"
    elif midday.max() > morning + 0.5 and midday.argmax() < 4:
        mid = "midday bump"
    else:
        mid = "steady climb"
    return f"peak {m.argmax() + 1}:00, {mid}"
names = [describe(Z[m]) for m in med]
f = Figure(figsize=(8, 3.2)); ax = f.subplots()
for k, m in enumerate(med):
    ax.plot(np.arange(1, 25), Z[m], color=plot.SERIES[k], label=f"{k + 1}: {names[k]}")
ax.set(title="Four CAISO day archetypes (medoid days)", xlabel="hour ending (local)", ylabel="z-normalised demand")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
f.tight_layout()
f
""")
    code("""
mix = pd.crosstab(idx.year, lab, normalize="index") * 100
mix.columns = [f"{k + 1}" for k in mix.columns]
f = Figure(figsize=(8, 3)); ax = f.subplots()
bottom = np.zeros(len(mix))
for k, col in enumerate(mix.columns):
    ax.bar(mix.index, mix[col], bottom=bottom, color=plot.SERIES[k], width=0.7, edgecolor=plot.SURFACE, linewidth=1.5,
           label=f"{col}: {names[k]}")
    bottom += mix[col].to_numpy()
ax.set(title="Which archetypes each year's days belong to", ylabel="% of days")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
f.tight_layout()
print(mix.round(0).to_string())
f
""")
    code("""
noon = s[s.index.hour.isin([12, 13])]
print("CAISO average demand at 12:00-14:00 local, by year (MW):")
print(noon.groupby(noon.index.year).mean().round(0).to_string())
""")
    md("""
**An observed shift, not yet explained.** Two changes stand out (read the names off the legend,
since cluster numbers are arbitrary):
- The **deep midday dip with a late (21:00) evening peak**, the classic solar "duck", grows to the most
  common shape in 2023 (58% of days).
- Then a **midday bump** shape goes from rare (1–9% of days in 2019–2022) to the most common in 2025
  (67%), while average demand at 12:00–14:00 rises from about 23.6 GW (2023) to 26.4 GW (2025) after
  four flat years at about 24.4 GW.

The duck is what rooftop solar predicts: it lowers *metered* midday demand. The bump runs the other way.
Possible causes, **none verified here**:
- California's fast-growing battery fleet charging on midday solar, counted as load;
- a change in how demand is reported;
- genuine new daytime load.

EIA-930's battery column is empty for CAISO in these files, so the data in hand can't settle it. A
follow-up would compare CAISO's own load reports with storage dispatch data.

## 5 · Where industry uses it

- **Utilities:** segment customers by load profile (residential vs commercial shapes) for tariffs and programmes.
- **Healthcare:** match ECG beats and gait patterns that vary in speed.
- **Speech and gestures:** DTW's original home: the same word spoken faster or slower.
- **Manufacturing:** compare batch runs whose phases take different times.
- **Retail:** find products whose sales curves rhyme, even if their peaks fall in different weeks.

**Takeaways:**
- **Euclidean beat DTW at telling days apart**: 0.955 vs 0.939–0.949 for weekday vs weekend, 0.802
  vs 0.772–0.782 for season. More warping did worse. On grid data, *when* things happen is the signal.
- **DTW won where it should**: finding a day shifted by one hour, 24% vs 0.3%. Use it for alignment
  and retrieval, when the same pattern can arrive early or late.
- **Archetypes made a trend visible** that daily averages hide: the duck's spread through 2023, then a
  rise in midday demand that the data here can't yet explain. It's flagged as a lead, not a finding.
""")
    return c


def lesson_07():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 7 · N-grams: the "grammar" of grid days

**The idea:** predict the next symbol from the previous *n − 1*. A bigram (n = 2) remembers one step
back, a trigram two. Probabilities come from counts:

&nbsp;&nbsp;&nbsp;&nbsp;P(tomorrow = w | today = v) = count(v → w) / count(v)

That's the **Markov assumption**: only the recent past matters. It's how phone keyboards suggested the
next word before neural networks.

**Smoothing:** a combination never seen in training would get probability 0, and one zero makes the
whole test score infinitely bad.
- **Add-k** (Laplace when k = 1): pretend everything was seen k extra times. Simple, but with many
  possible symbols it hands too much probability to things that never happen.
- **Kneser–Ney:** take a small discount off every seen count and give it to a shorter-context model.
  The shorter model asks "how many *different* contexts does this symbol follow?" rather than "how often
  is it seen?".

**Perplexity** = exp(−average log-probability of what actually came next) on held-out data: the
model's *effective number of equally likely choices* per step. Lower is better; the number of
possible symbols is the know-nothing ceiling.

**From curves to symbols: SAX.** Z-normalise a day's 24-hour curve, average it over 4 six-hour chunks,
and give each chunk a letter (a = low, b = middle, c = high), with cut-offs chosen so each letter is
equally likely. A day becomes a 4-letter word like `aacc` (low night and morning, high afternoon and
evening). There are 3⁴ = 81 possible words.

📖 Jurafsky & Martin (2008) ch. 4 (smoothing, perplexity); Aggarwal ch. 14 (SAX).
""")
    code("""
%matplotlib inline
import itertools, math, numpy as np, pandas as pd
from collections import Counter
from matplotlib.figure import Figure
from gridmining import decompose, eia, forecast as fc, ngram, plot, sax
plot.style()
VOCAB = ["".join(p) for p in itertools.product("abc", repeat=4)]
""")
    md("""
## 2 · Check it against a known answer

Generate 50,000 symbols from a Markov chain whose transition probabilities we chose. A bigram model
should recover them, and its perplexity on fresh data should match the chain's theoretical best,
exp(entropy rate), with either smoothing method.
""")
    code("""
P = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]]); V = ["a", "b", "c"]
def chain(n, seed):
    rng = np.random.default_rng(seed); x = [0]
    for _ in range(n - 1):
        x.append(rng.choice(3, p=P[x[-1]]))
    return [V[i] for i in x]
w_, v_ = np.linalg.eig(P.T); pi = np.real(v_[:, np.argmin(abs(w_ - 1))]); pi /= pi.sum()
best = math.exp(-sum(pi[i] * P[i, j] * math.log(P[i, j]) for i in range(3) for j in range(3)))
train, test = chain(50_000, 0), chain(20_000, 1)
for sm in ("addk", "kn"):
    m = ngram.NGram(2, V, smoothing=sm).fit(train)
    print(f"{sm:5s} P(a→a) = {m.prob(('a',), 'a'):.3f} (true 0.7)   test perplexity {m.perplexity(test):.3f} (theory {best:.3f})")
""")
    md("""
## 3 · Mini-project: how predictable is tomorrow's demand shape?

Each complete day becomes a SAX word. The sequence is split wherever a day is missing (daylight-saving
days, data gaps), so no n-gram spans a gap. Train on 2019–2024 and test on 2025, comparing context
length (1–4 days) and smoothing for ERCOT (Texas) and CAISO (California).
""")
    code("""
df = eia.load(["ba", "utc", "demand"])
seqs = {}
for ba in ("ERCO", "CISO"):
    words, segs = sax.daily_word_segments(fc.day_matrix(decompose.hourly(df, ba)))
    seqs[ba] = words
    print(f"{ba}: {len(words):,} days, {words.nunique()} of 81 possible words used; most common: "
          + ", ".join(f"{w} ({c})" for w, c in Counter(words).most_common(4)))
""")
    code("""
def split(words, years):
    w = words[words.index.year.isin(years)]
    breaks = (w.index.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    return [g.tolist() for _, g in w.groupby(breaks)]
rows = []
for ba, words in seqs.items():
    tr, te = split(words, range(2019, 2025)), split(words, [2025])
    for n in (1, 2, 3, 4):
        for sm in ("addk", "kn"):
            m = ngram.NGram(n, VOCAB, smoothing=sm, k=1).fit(tr)
            rows.append({"operator": ba, "context (days)": n - 1, "smoothing": "add-1" if sm == "addk" else "Kneser–Ney",
                         "test perplexity": m.perplexity(te)})
ppl = pd.DataFrame(rows).pivot_table(index=["operator", "context (days)"], columns="smoothing", values="test perplexity")
ppl.round(2)
""")
    code("""
f = Figure(figsize=(8, 3)); axs = f.subplots(1, 2, sharey=False)
for ax, ba in zip(axs, seqs):
    t = ppl.loc[ba]
    ax.plot(t.index, t["add-1"], "o-", color=plot.SERIES[0], ms=8, label="add-1")
    ax.plot(t.index, t["Kneser–Ney"], "o-", color=plot.SERIES[1], ms=8, label="Kneser–Ney")
    ax.set(title=ba, xlabel="days of context", ylabel="2025 perplexity")
    ax.set_xticks(t.index)
axs[0].legend(loc="lower center", bbox_to_anchor=(1.1, 1.12), ncol=2)
f.tight_layout()
f
""")
    md("""
### Is the model actually useful? Compare with the obvious guess

"Tomorrow looks like today" (persistence) is the baseline any day-type model must beat.
""")
    code("""
for ba, words in seqs.items():
    tr, te = split(words, range(2019, 2025)), split(words, [2025])
    m = ngram.NGram(3, VOCAB, smoothing="kn").fit(tr)
    hit_model = hit_persist = total = 0
    for seg in te:
        for i in range(2, len(seg)):
            total += 1
            hit_model += m.predict(seg[i - 2:i]) == seg[i]
            hit_persist += seg[i - 1] == seg[i]
    print(f"{ba}: next-day word right {hit_model / total:.1%} (trigram, Kneser–Ney) vs {hit_persist / total:.1%} (same as yesterday)")
""")
    md("""
## 4 · Where industry uses it

- **Keyboards and search:** next-word and query autocomplete (n-grams were the standard before neural models).
- **Clickstreams:** next page or next action, for prefetching and recommendations.
- **Operations and security:** a sequence of system-log events that's very *improbable* under the
  model is an anomaly (high surprise = alert).
- **Biology:** k-mer (n-gram) counts of DNA and protein sequences.
- **Manufacturing and maintenance:** typical orders of machine states and alarms.

**Takeaways:**
- **Smoothing is the whole game at longer contexts.** With add-1, perplexity gets *worse* once the model
  remembers more than a day (ERCOT 5.7 → 12.5, CAISO 10.8 → 31.5): it spreads probability over all 81
  words, most of which never occur. Kneser–Ney holds steady (ERCOT ≈ 4.5, CAISO ≈ 8.5–9.1). With no
  context at all (unigram) the two are about equal; smoothing only matters once counts get thin.
- **One day of memory captures nearly everything.** Bigram ≈ trigram ≈ 4-gram under Kneser–Ney.
- **ERCOT's days are more regular than CAISO's** (≈ 4.5 vs ≈ 9 effective choices per day).
  California's day shapes kept changing (lesson 5), so a model trained on 2019–2024 is often surprised by 2025.
- **Beating "same as yesterday" depends on the grid.** On ERCOT the trigram wins clearly (55.5% vs 46.7%):
  Texas days follow each other in learnable patterns. On CAISO it **loses** (38.9% vs 42.0%): the model
  learned 2019–2024 habits, and 2025's day shapes had moved on (lesson 5). What changes a day's shape
  (weather, holidays) isn't in the symbols, which is the honest ceiling of a symbols-only model.
""")
    return c


def lesson_06():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 6 · Forecasting tomorrow's demand: can classic models beat the grid operator?

**Autoregression (AR):** tomorrow is a weighted sum of recent values plus noise,

&nbsp;&nbsp;&nbsp;&nbsp;yₜ = c + φ₁yₜ₋₁ + φ₂yₜ₋₂ + … + φₚyₜ₋ₚ + εₜ,

with the weights φ found by least squares. The family grows from there:
- **ARIMA** differences the series first, to remove trends.
- **SARIMA** adds seasonal terms, here a 24-hour season.
- **Exponential smoothing (Holt-Winters)** is the other classic family: recent observations weigh more,
  with a repeating seasonal pattern (here weekly).

**Honest evaluation: rolling origin.** Pretend it's midnight before day D, forecast its 24 hours using
only data up to then, score, move to D+1, repeat for every day of 2025. Nothing from the future leaks in.
Random cross-validation would let a model "see" next week while predicting yesterday: the time-series
version of leakage.

**Compare against baselines, always:**
- **Seasonal naive:** "same hour yesterday" and "same hour last week".
- **MASE** = our error ÷ the error of "same hour last week". Below 1 means we beat it.
- **The operators' own forecasts**, published in EIA-930. They use **weather forecasts**; our models
  don't. Expect to lose on weather-driven days. The question is by how much, and where.

The models (rolling, data before midnight only):

| model | what it knows |
|---|---|
| naive 24 / naive 168 | yesterday / last week, same hour |
| **ARX** (from scratch) | per hour of day: yesterday and last week at that hour, last night's final hour, yesterday's mean, the weekday; refit daily on the past year |
| ARX, 2-day | the same, but only data through the end of the day *before* yesterday: less than the operator has |
| SARIMA (2,0,0)×(1,1,0)₂₄ | the last 8 weeks, hourly; refit weekly |
| Holt-Winters, weekly season | the last 8 weeks, hourly; refit weekly |
| operator | the grid operator's published day-ahead forecast (with weather) |

The headline comparison was fixed before scoring: **ARX vs the operator**. Operators whose forecast
field looked broken in lesson 3 (FPC, PSEI, AEC, SPA, WACM) are excluded.

**Fairness:** our models see data up to midnight; operators typically publish the morning before, hours
earlier. So we also score **ARX, 2-day**, which sees *less* than the operator. A win that survives
that is a real win.

📖 Dixon et al., *Machine Learning in Finance* §2 (AR stability, p. 195); Jansen, *ML for Algorithmic
Trading* ch. 9 (ARIMA); Brownlee, *Time Series Forecasting with Python*.
""")
    code("""
%matplotlib inline
import json, numpy as np, pandas as pd
from pathlib import Path
from matplotlib.figure import Figure
from gridmining import forecast as fc, plot
plot.style()
""")
    md("""
## 2 · Check it against a known answer

Simulate 20,000 steps of an AR(2) process with known weights, c = 5, φ₁ = 0.6, φ₂ = −0.2, and fit it
back by least squares.
""")
    code("""
rng = np.random.default_rng(0)
y = np.zeros(20_000)
for t in range(2, len(y)):
    y[t] = 5 + 0.6 * y[t - 1] - 0.2 * y[t - 2] + rng.normal()
c_, p1, p2 = fc.fit_ar(y, 2)
print(f"fitted c = {c_:.2f} (5), φ1 = {p1:.3f} (0.6), φ2 = {p2:.3f} (−0.2)")
""")
    md("""
## 3 · Mini-project: day-ahead demand for four big operators, every day of 2025

Forecasts come from `scripts/run_forecasts.py` (about 5 minutes per operator on one CPU core); this
notebook scores them. Every model is scored on the **same** days: those where all models produced a
forecast. A day drops out when any model has none: ARX needs yesterday and last week as complete days
(daylight-saving days have 23 or 25 hours and don't count), and rolling SARIMA occasionally fails to fit or
explodes to absurd values. Those days are dropped for everyone, and counted per model.

### First, check the yardstick: is the operator's forecast lined up with the actuals?

A first scoring pass made ARX look far better than two operators. Before believing that, we checked
the baseline. Shifting each operator's published forecast by −2…+2 hours showed:
- **PJM's is stamped one hour early in EIA-930:** shifting it by one hour cuts its error by a third.
- **CAISO's doesn't measure the same thing as its reported demand at midday** (below).

The shift is now chosen per operator on **2024** data and applied to 2025, so the test year never picks it.
""")
    code("""
F = pd.read_parquet("../results/forecasts_2025.parquet")
print("operator forecast shift chosen on 2024 (hours):", F.groupby("ba").operator_shift_h.first().to_dict())
op = F[(F.model == "operator") & (F.ba == "CISO")]
bias = ((op.actual - op.forecast) / op.forecast * 100).groupby(op.hour).mean()
f = Figure(figsize=(8, 2.6)); ax = f.subplots()
ax.bar(bias.index, bias.values, color=plot.SERIES[0], width=0.8)
ax.axhline(0, color=plot.MUTED, lw=1)
ax.set(title="CAISO 2025: reported demand vs the operator's forecast, by hour", xlabel="hour ending (local)", ylabel="actual above forecast (%)")
f
""")
    md("""
At night the two agree within a few percent; from 11:00 to 15:00 reported demand runs **~23–28% above**
CAISO's own forecast, every day, all year. That's too systematic to be forecasting error. The two numbers
almost certainly count different things at midday, which fits lesson 5's unexplained midday rise
(something counted in reported demand but not forecast, such as storage charging; **not verified**).
CAISO is therefore shown but **left out of the "beat the operator" headline**.
""")
    code("""
F["abs_err"] = (F.actual - F.forecast).abs()
F["ape"] = F.abs_err / F.actual
n_models = F.model.nunique()
complete = F.groupby(["ba", "date"]).model.nunique().eq(n_models)
keep = complete[complete].index
G = F.set_index(["ba", "date"]).loc[keep].reset_index()
print("days scored per operator (all models present):", G.groupby("ba").date.nunique().to_dict())
print("days dropped because some model had no forecast:", (~complete).groupby("ba").sum().to_dict())
days = F.groupby(["ba", "date"]).model.unique().explode().to_frame().assign(one=1).pivot_table(
    index=["ba", "date"], columns="model", values="one", fill_value=0)
print("days missing, by model:"); print((days == 0).groupby("ba").sum().to_string())
score = G.groupby(["ba", "model"]).agg(MAPE=("ape", "mean"), MAE=("abs_err", "mean"), scale=("scale", "first"))
score["MASE"] = score.MAE / score.scale
ORDER = ["naive_24", "naive_168", "holt_winters", "sarima", "arx", "arx_2day", "operator"]
table = score.MAPE.unstack("model")[ORDER]
(table * 100).round(2).rename_axis(columns="MAPE %")
""")
    code("""
mase = score.MASE.unstack("model")[ORDER]
f = Figure(figsize=(8.5, 3.2)); ax = f.subplots()
models = list(mase.columns); x = np.arange(len(mase.index)); wbar = 0.12
for k, m in enumerate(models):
    ax.bar(x + (k - 3) * wbar, mase[m], wbar * 0.9, color=plot.SERIES[k], label=m)
ax.axhline(1, color=plot.TEXT, lw=1, ls="--")
ax.set_xticks(x, mase.index)
ax.set(title="MASE by operator (below 1 beats 'same hour last week')", ylabel="MASE")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
f.tight_layout()
f
""")
    md("""
### The pre-registered comparison: ARX vs the operator, with error bars

Daily MAE difference (ARX − operator), resampled 2,000 times. Neighbouring days are alike (a cold week is
hard for every model), so resampling single days would make the intervals too narrow. We resample
**whole weeks** instead (a moving-block bootstrap with 7-day blocks). A 95% interval entirely above 0
means the operator is reliably better; entirely below 0 means ARX is.
""")
    code("""
daily = G.groupby(["ba", "date", "model"]).abs_err.mean().unstack("model")
rng = np.random.default_rng(0)
rows = []
for ba, d in daily.groupby(level="ba"):
    for ours, other in (("arx", "operator"), ("arx_2day", "operator"), ("arx", "naive_168")):
        diff = (d[ours] - d[other]).to_numpy()
        n, L = len(diff), 7
        starts = rng.integers(0, n - L + 1, (2000, -(-n // L)))
        idx = (starts[:, :, None] + np.arange(L)).reshape(2000, -1)[:, :n]
        boot = diff[idx].mean(1)
        rows.append({"operator": ba + (" (definition mismatch)" if ba == "CISO" else ""), "comparison": f"{ours} − {other}",
                     "mean MAE diff (MW)": diff.mean(),
                     "95% CI low": np.percentile(boot, 2.5), "95% CI high": np.percentile(boot, 97.5),
                     "days ARX better": f"{(diff < 0).mean():.0%}"})
pd.DataFrame(rows).round(0)  # negative = ours better
""")
    md("""
### Where do we lose? Holidays and the hardest days
""")
    code("""
from pandas.tseries.holiday import USFederalHolidayCalendar
hol = set(USFederalHolidayCalendar().holidays("2025-01-01", "2025-12-31"))
G["holiday"] = G.date.isin(hol)
H = G[G.ba != "CISO"]
by_hol = H.groupby(["holiday", "model"]).ape.mean().unstack("model")[["naive_168", "arx", "arx_2day", "operator"]] * 100
print("MAPE % on federal holidays vs other days (ERCOT, MISO, PJM):")
print(by_hol.rename(index={False: "normal day", True: "holiday"}).round(2).to_string())

worst = daily.reset_index().query("ba != 'CISO'").assign(gap=lambda d: d.arx - d.operator)
worst = worst.sort_values("gap", ascending=False).head(8)
print("days where ARX trails the operator most (daily MAE, MW):")
print(worst[["ba", "date", "arx", "operator", "gap"]].round({"arx": 0, "operator": 0, "gap": 0}).to_string(index=False))
""")
    md("""
## 4 · Where industry uses it

Everywhere a plan depends on tomorrow: grid operators commit generators a day ahead; utilities buy
energy; retailers stock shelves; call centres staff shifts; cloud teams provision servers. Classic
models (seasonal naive, ARIMA, exponential smoothing) remain the **baselines every forecasting team
must beat**. They're fast and explainable, and often surprisingly hard to beat without new information
such as weather.

**Takeaways:**
- **ARX, a from-scratch autoregression with a weekday effect, was the best classical model everywhere:**
  2.3–3.2% MAPE, against 4.0–5.0% for SARIMA and Holt-Winters and 4.2–8.7% for the naive baselines.
  Per-hour structure plus last week beat the heavier machinery.
- **The operators still win, fairly.** With the same information timing, ERCOT's and PJM's forecasts beat
  ARX (by 466 and 326 MW per day on average; 95% intervals clear of zero even when whole weeks are
  resampled), and MISO is a tie. Given
  *less* information than the operators (ARX 2-day), we lose everywhere. The gap concentrates on holidays
  and weather swings (cold snaps, heat): **weather is the missing input**, not a better time-series trick.
- **Check the yardstick before celebrating.** A first pass "beat" two operators. One forecast was stamped
  an hour early in EIA-930 (PJM), and one measured something different from reported demand at midday
  (CAISO, up to +28% around midday). Both were data problems, not wins. The shift is now chosen on the previous
  year, and CAISO is excluded from the headline.
- **Like-for-like costs a few days.** 40 of 1,446 operator-days are dropped for every model: mostly
  days where ARX lacked a complete yesterday or last week (daylight-saving days have 23 or 25 hours),
  plus 7 where rolling SARIMA failed to fit or exploded.
""")
    return c


def lesson_08():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

    md("""
# 8 · Hidden Markov models: regimes you can't see directly

**The idea:** the grid is in some hidden *regime* (calm, normal, stressed) that you never observe
directly. You only see its symptoms, each day: how unusual demand was, how far off the forecast was.
An HMM has two parts:
- **Transitions (A):** how regimes follow each other. Stressed days tend to cluster, so "stay stressed"
  should be likely.
- **Emissions:** what each regime's days look like. Here, each regime has its own bell curve over the
  daily symptoms.

**The three classic problems:**
1. **How likely is this sequence?** The *forward* algorithm sums over every possible regime path
   efficiently: αₜ(j) = bⱼ(xₜ) · Σᵢ αₜ₋₁(i)·aᵢⱼ.
2. **Which regimes most likely produced it?** *Viterbi*: the same recursion with **max** instead of
   sum, plus back-pointers to read off the best path.
3. **What are A and the bell curves?** *Baum–Welch* (EM): guess, compute regime probabilities with
   forward–backward, re-estimate, repeat. The likelihood never goes down, but it can stop at a
   local optimum, so restart from several random guesses.

**Common mistakes:**
- Multiplying thousands of probabilities underflows to 0.0, so everything here runs on log-probabilities.
- Regime "2" in one run can be regime "0" in another (label switching). Name regimes by what their days
  look like, never by their number.

📖 Jurafsky & Martin (2008) ch. 6: the forward trellis (p. 12 of the chapter), Viterbi (p. 15).
""")
    code("""
%matplotlib inline
import numpy as np, pandas as pd
from itertools import permutations
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from gridmining import decompose, eia, forecast as fc, hmm, plot
plot.style()
REGIME_COLORS = ["#86b6ef", "#2a78d6", "#104281"]  # one hue, light -> dark = calm -> stressed (ordered)
""")
    md("""
## 2 · Check it against a known answer

Simulate 2,000 steps from a 3-regime HMM with chosen transitions and bell curves, fit an HMM to the
observations alone, then compare. Labels are matched first: the fitted model may call regime 0 "2".
""")
    code("""
PI = np.array([0.6, 0.3, 0.1])
A = np.array([[0.95, 0.04, 0.01], [0.10, 0.85, 0.05], [0.20, 0.10, 0.70]])
MU = np.array([[0.0, 0.0], [3.0, 1.0], [-2.0, 4.0]]); SD = np.array([[1.0, 1.0], [0.8, 0.8], [1.2, 1.0]])
states, X = hmm.sample(PI, A, MU, SD, 2_000, seed=0)
m = hmm.GaussianHMM(3, seed=1).fit(X, restarts=3)
perm = list(min(permutations(range(3)), key=lambda p: np.abs(m.mu[list(p)] - MU).sum()))
decoded = np.argsort(perm)[m.viterbi(X)]
print("true means:", MU.tolist()); print("fitted    :", np.round(m.mu[perm], 2).tolist())
print("stay-probabilities true", np.diag(A), "fitted", np.round(np.diag(m.A[np.ix_(perm, perm)]), 3))
print(f"Viterbi path matches the true hidden regimes on {(decoded == states).mean():.1%} of steps; "
      f"EM log-likelihood never decreased: {bool(np.all(np.diff(m.history_) > -1e-6))}")

f = Figure(figsize=(8, 2.2)); ax = f.subplots()
ax.step(range(300), states[:300], where="post", color=plot.SERIES[0], label="true regime")
ax.step(range(300), decoded[:300] + 0.08, where="post", color=plot.SERIES[1], label="Viterbi (offset for visibility)")
ax.set(title="Recovering hidden regimes from observations alone", xlabel="step", yticks=[0, 1, 2])
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2)
f
""")
    md("""
## 3 · Mini-project: hidden regimes of the ERCOT (Texas) grid, 2019–2025

Two daily symptoms, both about **surprise**, whatever its direction:
- **|residual z|:** how far demand strayed from its usual daily and weekly pattern (lesson 4);
- **forecast miss:** the operator's own day-ahead forecast error, in % (aligned as in lesson 6).

Both are log-scaled and standardised, then a 3-regime HMM is fitted with several restarts. Regimes are
named by their average surprise. Pre-specified checks: **Uri** (13–19 Feb 2021) and **Elliott**
(22–26 Dec 2022) should land in the most stressed regime.
""")
    code("""
df = eia.load(["ba", "utc", "demand", "demand_forecast"])
def daily_symptoms(ba):
    s = decompose.hourly(df, ba)
    f = decompose.hourly(df, ba, column="demand_forecast")
    f = f.shift(fc.best_lag(s, f))  # e.g. PJM's forecast is stamped an hour early (lesson 6)
    z = pd.Series(decompose.robust_z(decompose.mstl(s).resid), index=s.index).abs()
    ape = (s - f).abs() / f * 100
    day = pd.DataFrame({"|residual z|": z.groupby(z.index.date).mean(), "forecast miss %": ape.groupby(ape.index.date).mean()}).dropna()
    day.index = pd.to_datetime(day.index)
    return day[day.index.year <= 2025]  # the last UTC hours of 2025 make a stray "2026" day
def fit_regimes(day, seed=0):
    X = np.log1p(day.to_numpy()); X = (X - X.mean(0)) / X.std(0)
    m = hmm.GaussianHMM(3, seed=seed).fit(X, restarts=4, iters=100)
    order = np.argsort(m.mu.sum(1))  # name by average surprise, not by EM's arbitrary label
    rank = np.empty(3, int); rank[order] = np.arange(3)
    out = day.assign(regime=rank[m.viterbi(X)])
    return out, m.A[np.ix_(order, order)]
NAMES = {0: "calm", 1: "normal", 2: "stressed"}
ercot, A_e = fit_regimes(daily_symptoms("ERCO"))
summary = ercot.groupby("regime").agg(days=("forecast miss %", "size"), **{"mean |residual z|": ("|residual z|", "mean"),
                                       "mean forecast miss %": ("forecast miss %", "mean")}).rename(index=NAMES)
print(summary.round(2).to_string())
print("\\nchance of staying in the same regime tomorrow:", dict(zip(NAMES.values(), np.round(np.diag(A_e), 2))))
""")
    code("""
def check(day, events):
    for name, (a, b) in events.items():
        print(f"{name}: " + ", ".join(f"{d:%d %b} {NAMES[r]}" for d, r in day.loc[a:b, "regime"].items()))
    top = day.assign(score=day["|residual z|"].rank() + day["forecast miss %"].rank()).nlargest(30, "score")
    print(f"30 most surprising days: {(top.regime == 2).mean():.0%} in the stressed regime")
EVENTS = {"Winter Storm Uri": ("2021-02-13", "2021-02-19"), "Winter Storm Elliott": ("2022-12-22", "2022-12-26")}
check(ercot, EVENTS)
""")
    code("""
cal = ercot.regime.copy()
years = sorted(cal.index.year.unique())
grid = np.full((len(years), 366), np.nan)
for d, r in cal.items():
    grid[years.index(d.year), d.dayofyear - 1] = r
f = Figure(figsize=(9, 2.8)); ax = f.subplots()
ax.imshow(grid, aspect="auto", cmap=ListedColormap(REGIME_COLORS), interpolation="nearest", vmin=0, vmax=2)
ax.set_yticks(range(len(years)), years); ax.grid(False)
months = pd.date_range("2021-01-01", periods=12, freq="MS")
ax.set_xticks(months.dayofyear - 1, months.strftime("%b"))
ax.set_title("ERCOT regime by day (light = calm, dark = stressed)")
f
""")
    md("""
## 4 · The same model on PJM (mid-Atlantic)

Uri was a Texas and central-US storm; Elliott hit the eastern US hard. If the regimes mean "stress",
PJM should flag Elliott and not Uri. We also check *when* PJM's stressed days happen, by year, to see
whether the regime marks events or a long stretch of something else.
""")
    code("""
pjm, A_p = fit_regimes(daily_symptoms("PJM"))
print(pjm.groupby("regime").agg(days=("forecast miss %", "size"), **{"mean |residual z|": ("|residual z|", "mean"),
      "mean forecast miss %": ("forecast miss %", "mean")}).rename(index=NAMES).round(2).to_string())
print("chance of staying in the same regime tomorrow:", dict(zip(NAMES.values(), np.round(np.diag(A_p), 3))))
check(pjm, EVENTS)
print("\\nshare of each year's days in the stressed regime:")
print((pjm.groupby(pjm.index.year).regime.apply(lambda r: (r == 2).mean()) * 100).round(0).to_string())
""")
    md("""
## 5 · Where industry uses it

- **Speech recognition:** HMMs were the backbone for decades (sounds as hidden states).
- **Language:** part-of-speech tagging, named entities (the classic Viterbi use).
- **Finance:** market regimes (calm vs volatile), switching strategies by regime.
- **Predictive maintenance:** hidden machine health states from vibration or temperature symptoms.
- **Biology:** gene finding, protein families. **Wearables:** activity recognition from motion sensors.

**Takeaways:**
- **On known data the method works:** means and stay-probabilities recovered, the hidden path matched on
  99.2% of steps, and the EM likelihood never decreased.
- **ERCOT has a clean "stressed" regime:** about 14% of days, averaging twice the surprise of normal days.
  It contains **every day of Uri and Elliott and all 30 most surprising days**, and the calendar shows it
  is mostly a **winter** phenomenon. Regimes are sticky (about 80% chance of staying put the next day),
  as stress should be.
- **On PJM it's a broader state, not an event detector.** "Stressed" covers 40–56% of days each year,
  so it separates the harder half of the year from the easier half. It still gets the geography right:
  Elliott (east) is stressed, Uri (Texas) isn't. Same model, different grids, different meaning: name
  regimes by what their days look like, per grid.
- **Choose the symptoms carefully.** A first try with *signed* features found regimes of forecast
  *bias* (long stretches when the operator ran high or low), not stress. Measuring the *size* of the
  surprise, in either direction, is what made "stressed" appear.
""")
    return c


LESSONS = {"01": ("01_reservoir.ipynb", lesson_01), "02": ("02_bloom.ipynb", lesson_02), "03": ("03_frequent.ipynb", lesson_03), "04": ("04_decompose.ipynb", lesson_04), "05": ("05_similarity.ipynb", lesson_05), "06": ("06_forecast.ipynb", lesson_06), "07": ("07_ngram.ipynb", lesson_07), "08": ("08_hmm.ipynb", lesson_08)}

if __name__ == "__main__":
    for key in sys.argv[1:] or LESSONS:
        name, fn = LESSONS[key]
        nb = nbf.v4.new_notebook(cells=fn(), metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
        nbf.write(nb, Path(__file__).with_name(name))
        print("wrote", name)
