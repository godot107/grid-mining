"""Replay the grid as a stream: hourly reports arrive in time order, one (BA, hour) record at a time.

This is how a grid monitor would see EIA-930: it cannot load "all of 2019-2025" into memory first; it
gets the next hour's reports and must decide on the spot what to keep. Every stream algorithm in this
repo consumes `replay()` and is checked against the exact answer computed from the full table.
"""
from __future__ import annotations

from collections.abc import Iterator

import pandas as pd


def replay(df: pd.DataFrame, columns=("ba", "utc", "demand", "imputed")) -> Iterator[tuple]:
    """Yield records (named tuples) in arrival order: by UTC hour, then BA."""
    yield from df[list(columns)].itertuples(index=False, name="Report")


def record_key(r) -> str:
    """Identity of a report: which BA, which hour."""
    return f"{r.ba}|{r.utc.isoformat()}"
