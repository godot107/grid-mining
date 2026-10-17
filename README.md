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
| 6 | Forecasting | can classic models beat the operators' own forecasts? | [06](notebooks/06_forecast.ipynb) ✅ |
| 7 | N-grams over SAX | the "grammar" of grid days | [07](notebooks/07_ngram.ipynb) ✅ |
| 8 | Hidden Markov models | hidden calm / normal / stressed regimes | [08](notebooks/08_hmm.ipynb) ✅ |

Each notebook: a plain-language refresher, the method built from scratch and **checked against a case
with a known answer**, a mini-project on the grid, and where industry uses it. Use cases and projects for
all eight: [docs/ROADMAP.md](docs/ROADMAP.md).

## What the eight lessons found

| # | headline |
|---|---|
| 1 | 3.85 M reports streamed in 16 s with 1,000 held: the sample matches the full data on who, when and what. |
| 2 | 0.64 MB of bits replaced a 49.6 MB set (78× smaller); 0.16% of new reports wrongly skipped, as the formula predicted. |
| 3 | The data-quality hot spots are a few operators' **forecast fields** (FPC misses its own forecast by >10% in ~99% of hours): broken baselines, flagged for lesson 6. At 815 keys, exact counting beat the sketches on memory, an honest "when not to use it". |
| 4 | Trend + daily + weekly cycles explain 96% of ERCOT's variation. Winter Storms Elliott and Uri surface as residuals; PJM had one value of ~2.1 billion MW (likely a 2³¹ overflow placeholder) that had to be cleaned first. |
| 5 | Plain Euclidean distance beat dynamic time warping at telling grid days apart (timing *is* the signal); DTW won at finding shifted copies (24% vs 0.3%). CAISO's day archetypes reveal a 2024–25 rise in midday demand that the data can't yet explain. |
| 6 | A from-scratch autoregression beat SARIMA and Holt-Winters everywhere (2.3–3.2% MAPE), but **the operators' own forecasts win fairly** where comparable. Weather is the missing input. Two "wins" turned out to be data problems: a forecast stamped an hour early (PJM) and one measuring something different at midday (CAISO). |
| 7 | Kneser–Ney smoothing stays stable where add-1 collapses once the model remembers more than a day. Predicting tomorrow's day shape beats "same as yesterday" on ERCOT (56% vs 47%) but loses on CAISO (39% vs 42%), whose day shapes changed after the training years. |
| 8 | A from-scratch HMM finds an ERCOT "stressed" regime (~14% of days, mostly winter) containing all of Uri, all of Elliott and the 30 most surprising days. |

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
