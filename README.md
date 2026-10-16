# grid-mining: data mining on the US power grid

Eight classic data-mining techniques, refreshed from first principles and each tried on the same real
data: **EIA-930**, the hourly report every US grid operator (balancing authority) files with the
Energy Information Administration. That's demand, generation by fuel, and the operator's own
day-ahead forecast, for 67 operators, 2019–2025: 3.8 million reports.

It revisits University of Michigan SIADS 632 (*Data Mining II*): **streams** (data that never stops),
**time series** (order matters) and **sequences** (what comes next, and what's hidden underneath).

| # | technique | question on the grid | notebook |
|---|---|---|---|
| 1 | Reservoir sampling | a fair 1,000-report sample of 3.8 M, in one pass | [01](notebooks/01_reservoir.ipynb) ✅ |
| 2 | Bloom filter | "already loaded this report?" in a few bits each | [02](notebooks/02_bloom.ipynb) ✅ |
| 3 | Lossy counting / Count-Min | where do the data-quality problems come from? | [03](notebooks/03_frequent.ipynb) ✅ |
| 4 | Decomposition | daily, weekly, yearly cycles, and what breaks them | [04](notebooks/04_decompose.ipynb) ✅ |
| 5 | Dynamic time warping | day archetypes from demand-curve shapes | [05](notebooks/05_similarity.ipynb) ✅ |
| 6 | Forecasting | can classic models beat the operators' own forecasts? | planned |
| 7 | N-grams over SAX | the "grammar" of grid days | [07](notebooks/07_ngram.ipynb) ✅ |
| 8 | Hidden Markov models | hidden normal / stressed / holiday regimes | planned |

Each notebook: a plain-language refresher, the method built from scratch and **checked against a case
with a known answer**, a mini-project on the grid, and where industry uses it. Use cases and projects for
all eight: [docs/ROADMAP.md](docs/ROADMAP.md).

## First result (technique 1)

3,848,038 reports streamed in 16 s while only 1,000 were held in memory. The sample matches the full
data on who reported, when, and what demand they reported (KS test p = 0.36). A time-biased reservoir
keeps a sample whose median age is 21 days, exactly the theory's ln 2 / λ.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
python -c "from gridmining import eia; eia.build()"     # ~670 MB of EIA-930 CSVs -> one parquet
pytest -q
python notebooks/build.py 01 && jupyter nbconvert --to notebook --execute --inplace notebooks/01_reservoir.ipynb
```

Data: U.S. Energy Information Administration, Form EIA-930 (public domain), downloaded at run time.
Code: MIT license.
