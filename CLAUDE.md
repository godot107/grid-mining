# grid-mining

SIADS 632 (UMich *Data Mining II*: streams, time series, sequences) revisited as one portfolio repo,
merged with the "Classical Time Series Forecasting" backlog item (Project Checklist #4 items 3 + 4).
Started 2026-10-16. Audience: general readers / recruiters (energy pivot); docs stay plain-language.

## Run

```bash
source .venv/bin/activate                       # own venv, CPU only (no torch)
python -c "from gridmining import eia; eia.build()"   # EIA-930 2019-2025 -> data/processed/balance.parquet
pytest -q                                       # known-answer tests, ~6 s
python notebooks/build.py 01 && jupyter nbconvert --to notebook --execute --inplace notebooks/01_reservoir.ipynb
```

## Layout and conventions

- One module per technique in `src/gridmining/`, one notebook per technique built by `notebooks/build.py`
  (lesson_NN functions). Lesson format: refresher → from scratch + known-answer check → grid mini-project
  → industry uses. Roadmap with use cases/projects for all 8: docs/ROADMAP.md.
- Stream algorithms consume `stream.replay(df)` (time order, then BA) and are checked against the exact
  answer from the full table. Charts: `plot.style()` + `plot.SERIES` (fixed categorical order).
- Grounding: Aggarwal ch. 12 (streams) & 14 (time series), Han & Kamber ch. 8, MMDS ch. 4,
  Jurafsky & Martin (2008) ch. 4 & 6: all in textbook-kb.

## Data notes (EIA-930 BALANCE half-year CSVs, no API key)

- 3,848,038 rows, 67 BAs, 2019-01-01 → 2026-01-01 UTC; no duplicate (BA, hour).
- 12 BAs are generation-only (demand always empty: AVRN, DEAA, EEI, GLHB, GRID, GRIF, GWA, HGMA, SEPA,
  SIKE, WWA, YAD). 7,639 rows have negative demand. 0.44% of rows imputed by EIA.
- Contains each BA's day-ahead **demand forecast**: the external baseline for lesson 6.
- Newer files add storage fuel categories; "(Imputed)" fuel columns become `gen_<fuel>_imputed`.
- Known-event checks for lessons 4/8: Winter Storm Uri (Feb 2021), Winter Storm Elliott (Dec 2022).

## Gotchas

- pandas: never name a column `sample`, `head`, `clip` etc. (`df.sample` is a method).
