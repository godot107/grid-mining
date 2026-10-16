# Roadmap: eight techniques, one grid

Every technique follows the same four steps, each in its own notebook (`notebooks/0N_*.ipynb`) and module
(`src/gridmining/*.py`):

1. **Refresher:** the idea in plain words, the one formula, the common mistake, where it is in the textbooks.
2. **From scratch, checked against a known answer:** a simulation where the right result is known
   (tests in `tests/`).
3. **Mini-project on the grid:** EIA-930 hourly data for ~65 US balancing authorities (BAs),
   2019–2025.
4. **Where industry uses it.**

| # | technique | SIADS 632 theme | status |
|---|---|---|---|
| 1 | Reservoir sampling | streams | built |
| 2 | Bloom filter | streams | planned |
| 3 | Lossy counting / Count-Min sketch | streams | planned |
| 4 | Decomposition: trend, seasonality, outliers | time series | planned |
| 5 | Similarity: Euclidean vs dynamic time warping | time series | planned |
| 6 | Forecasting: AR → (S)ARIMA / ETS vs baselines | time series (+ "Classical Time Series Forecasting" backlog item) | planned |
| 7 | N-gram models over SAX symbols | sequences | planned |
| 8 | Hidden Markov models | sequences | planned |

---

## 1. Reservoir sampling

**Industry uses:** keep a fair sample of logs, clicks or transactions for QA, labelling queues and
dashboards when the full stream is too big to store. Sample model inputs in production for drift checks.
The time-biased version keeps monitoring weighted toward recent behaviour.

**Mini-project: a fair sample for a grid dashboard.** Replay 2019–2025 hour by hour (~4 million reports).
Keep 1,000 in a reservoir and show that its demand distribution and per-BA mix match the full data (the
full table is the known answer). Then contrast a biased reservoir that "remembers" mostly the last weeks:
what a live monitor wants.

## 2. Bloom filter

**Industry uses:** web crawlers ("have I fetched this URL?"), databases skipping disk reads (Cassandra,
HBase, RocksDB), deduplication in ingestion pipelines, known-bad URL and password lists, CDN caches
("only cache on the second request").

**Mini-project: de-duplicating an ingestion pipeline.** EIA re-publishes and revises reports, so a
pipeline that pulls them hourly sees the same (BA, hour) many times. Use a Bloom filter as the "already
loaded?" check. Measure its false-positive rate against the formula (1 − e^(−wn/m))^w and its memory
against a Python set. Decide which mistakes are acceptable: a false positive here means a report is wrongly skipped.

## 3. Lossy counting / Count-Min sketch

**Industry uses:** heavy hitters in network traffic (DDoS sources), trending search queries and hashtags,
top-selling products in real time, frequency features for ML on high-cardinality streams.

**Mini-project: where do the data-quality problems come from?** Stream every report and count
"imputed" flags (EIA had to fill in the value) per BA and per BA × hour-of-day, in fixed memory. Find the
heavy hitters and compare with exact counts, checking the εN error guarantee. Output: the grid's data-quality
hot spots, which feed into choosing BAs for later lessons.

## 4. Decomposition: trend + seasonality + residual

**Industry uses:** retail demand planning, web-traffic capacity planning, energy load studies, KPI
monitoring that alerts on residuals, not raw values.

**Mini-project: the anatomy of demand.** Large BAs (ERCOT, PJM, CAISO, MISO): daily, weekly and annual
cycles (MSTL, multiple seasonalities). Outliers are big *residuals*. Check: do the biggest residuals land
on known events (Winter Storm Uri, Feb 2021; Winter Storm Elliott, Dec 2022; holidays; heat domes)?

## 5. Similarity: Euclidean vs dynamic time warping (DTW)

**Industry uses:** customer load-profile segmentation (utilities), ECG and sensor pattern matching, speech
and gesture matching, finding similar products' sales curves, manufacturing batch comparison.

**Mini-project: day archetypes.** Cluster each day's 24-hour demand shape (z-normalised) into archetypes
(winter double peak, summer afternoon peak, holiday) with Euclidean distance vs DTW. Find out when warping
matters, e.g. daylight-saving shifts and solar pushing the evening peak later, and what it costs.

## 6. Forecasting: AR → (S)ARIMA / exponential smoothing

**Industry uses:** everywhere: demand planning, staffing, inventory, energy trading, capacity.

**Mini-project: beat the grid operator?** Day-ahead hourly demand per BA, evaluated by rolling origin.
Baselines: seasonal naive (same hour last week) **and each BA's own published day-ahead forecast**
(in EIA-930). Report MASE plus where we win and lose (holidays, storms). This merges the "Classical Time
Series Forecasting" backlog item.

## 7. N-gram models over SAX symbols

**Industry uses:** autocomplete and keyboards, next-page / next-action prediction in clickstreams,
anomaly detection in system-log event sequences, DNA k-mers.

**Mini-project: the grammar of grid days.** SAX turns each day's demand curve into a short word (e.g.
"abdca"). N-gram models over the sequence of day-words predict tomorrow's type. Perplexity ranks BAs by
how predictable they are. Smoothing matters because rare day-types (storms) have tiny counts.

## 8. Hidden Markov models

**Industry uses:** speech recognition (historically), part-of-speech tagging, market regime detection,
machine-health states in predictive maintenance, activity recognition from wearables, genomics.

**Mini-project: hidden grid regimes.** First recover known regimes from simulated data (the known answer).
Then fit an HMM to a BA's daily features (peak, load factor, forecast error) to find "normal / stressed /
holiday" regimes with Viterbi. Check that the stress regime lights up on Uri and Elliott.

---

## Capstone (optional, after 1–8): a small-memory grid monitor

One streaming pipeline: dedupe (2) → sample for the dashboard (1) → count quality heavy hitters (3)
→ residual alerts (4) → day-ahead forecast vs the BA's (6) → regime flag (8).
