"""Calendar flags, reproducing the conventions baked into the training data.

``is_peak_hours``, ``is_weekend`` and ``is_holiday`` arrived as columns in the shipped readings
and are defined by no code anywhere in v1 or the v2 builder. The rules below were recovered by
inspecting the training dataset directly, so serving reproduces training rather than guessing:

* ``is_peak_hours`` -- hours {6,7,8,18,19,20,21}, the morning and evening residential peaks
* ``is_weekend``    -- Saturday and Sunday (pandas weekday 5 and 6)
* ``is_holiday``    -- 29 distinct dates across 2023-2024; national holidays plus the
  Maharashtra set, mixing fixed dates with movable lunar/religious ones

**Known limitation.** Movable holidays (Holi, Eid, Diwali, Ganesh Chaturthi ...) cannot be
computed from a rule. Dates through 2024 are listed exactly as the training data had them;
beyond that only the fixed-date holidays are known, and the rest must be supplied. Point
``ENERGY_HOLIDAY_FILE`` at a JSON list of ``YYYY-MM-DD`` strings to extend the table.

A missed holiday flips one binary feature for 24 hours, which nudges a consumption forecast
rather than breaking it -- but it is worth supplying the real calendar before quoting festival
week numbers to anyone.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date

import pandas as pd

logger = logging.getLogger(__name__)

PEAK_HOURS = frozenset({6, 7, 8, 18, 19, 20, 21})
WEEKEND_DAYS = frozenset({5, 6})

# Recovered verbatim from the training dataset (2023-01-01 .. 2024-12-31).
OBSERVED_HOLIDAYS = (
    "2023-01-26", "2023-03-07", "2023-03-30", "2023-04-07", "2023-04-14", "2023-04-22",
    "2023-05-05", "2023-06-29", "2023-08-15", "2023-09-19", "2023-09-28", "2023-10-02",
    "2023-10-24", "2023-11-01", "2023-11-14", "2023-11-27", "2023-12-25",
    "2024-01-26", "2024-03-25", "2024-04-14", "2024-04-17", "2024-05-23", "2024-06-17",
    "2024-08-15", "2024-10-02", "2024-10-12", "2024-11-01", "2024-11-15", "2024-12-25",
)

# The subset that recurs on a fixed calendar date, used for any year past the observed range.
FIXED_HOLIDAYS_MONTH_DAY = ((1, 26), (8, 15), (10, 2), (11, 1), (12, 25))

_OBSERVED_YEARS = frozenset(int(d[:4]) for d in OBSERVED_HOLIDAYS)


def _extra_holidays() -> set[date]:
    """Operator-supplied dates from ``ENERGY_HOLIDAY_FILE`` (a JSON array of YYYY-MM-DD)."""
    path = os.environ.get("ENERGY_HOLIDAY_FILE", "")
    if not path:
        return set()
    try:
        entries = json.loads(open(path, encoding="utf-8").read())
        return {pd.Timestamp(entry).date() for entry in entries}
    except Exception as exc:                                        # noqa: BLE001
        logger.warning(f"ignoring ENERGY_HOLIDAY_FILE {path}: {exc}")
        return set()


def holiday_dates(years: set[int]) -> set[date]:
    """Every known holiday date covering the requested years."""
    dates = {pd.Timestamp(entry).date() for entry in OBSERVED_HOLIDAYS}
    dates |= _extra_holidays()

    unobserved = {y for y in years if y not in _OBSERVED_YEARS}
    for year in unobserved:
        dates |= {date(year, month, day) for month, day in FIXED_HOLIDAYS_MONTH_DAY}
    if unobserved:
        logger.warning(
            f"years {sorted(unobserved)} have no movable-holiday table; using fixed dates only. "
            "Set ENERGY_HOLIDAY_FILE to supply Holi/Eid/Diwali and the rest.")
    return dates


def add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, day_of_week, month and the three binary flags from ``timestamp``."""
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["month"] = ts.dt.month

    known = holiday_dates(set(ts.dt.year.unique().tolist()))
    df["is_weekend"] = ts.dt.dayofweek.isin(WEEKEND_DAYS).astype(int)
    df["is_holiday"] = ts.dt.date.isin(known).astype(int)
    df["is_peak_hours"] = ts.dt.hour.isin(PEAK_HOURS).astype(int)
    return df
