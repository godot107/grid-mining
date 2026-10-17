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
# lesson 6 needs its forecasts first (one single-threaded process per BA, ~4-9 min each):
for ba in ERCO PJM CISO MISO; do OMP_NUM_THREADS=1 python scripts/run_forecasts.py $ba & done; wait
python scripts/run_forecasts.py --combine         # -> results/forecasts_2025.parquet
```

All 8 lessons built and executed 2026-10-16 (headlines in README).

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

- Impossible values: PJM 2021-10-19 reports ~2.147e9 MW (≈2^31-1 overflow placeholder).
  `decompose.hourly` turns <=0 and anything outside 0.25x-3x the TRAILING 14-day median into gaps,
  interpolates gaps of <=6 h and leaves longer gaps fully missing.
- Timestamps: EIA-930 stamps the END of each hour. `decompose.hourly` re-indexes to the hour START, so a
  local day is 00:00-24:00 and `day_matrix` column k is the hour ending k+1 (fixed 2026-10-17; before
  that every lesson 4-8 day started one hour early). Known residue: a <=6 h gap straddling a forecast
  origin is interpolated with values after it (a few hours a year).
- Operator forecast alignment: PJM and CISO forecasts are stamped 1 h early in EIA-930; `forecast.best_lag`
  picks the shift on the PREVIOUS year. CISO's forecast also measures something different at midday
  (actual ~+23-28% above forecast from 11:00 to 15:00, every day): excluded from "beat the operator".
- Suspect forecast fields (lesson 3 output, results/suspect_forecast_bas.json): AEC, FPC, PSEI, SPA, WACM.

## Gotchas

- pandas: never name a column `sample`, `head`, `clip` etc. (`df.sample` is a method); `str.split(" | ")`
  is a regex unless `regex=False`; `DatetimeIndex >= x` already returns a numpy array.
- statsmodels/numpy in parallel: set OMP_NUM_THREADS=1 per process, or BLAS threads oversubscribe and
  a 4-minute job runs for 25+ minutes.
- Rolling SARIMA occasionally fails (Lyapunov LinAlgError) or explodes while finite: `SarimaDayAhead`
  refits once, rejects forecasts outside 0.5x-1.5x last week's range, else returns None (7 of 1,446 operator-days; 40 days are dropped in all, mostly ARX lacking a complete
  yesterday/last week around DST).
- HMM EM is a pure-Python loop (~minutes for 2,500 days x restarts); keep restarts <= 4 in notebooks.
- Never `pkill -f`/`pgrep -f` a pattern that appears in your own command line: it kills the shell.
