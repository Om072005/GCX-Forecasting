"""Rebuild ``data/raw/`` from the shipped training CSV.

The three files the dataset builder reads as input -- ``consumer_readings.csv``,
``prosumer_readings.csv`` and ``user_profiles.csv`` -- are absent from the working tree, which
made ``build_training_dataset.py`` unrunnable. Every column they carry is still present in
``data/training/greencashx_training_dataset.csv``, because the builder wrote them straight
through, so the inputs can be recovered from the output.

Four profile fields the builder draws internally are not written to the CSV
(``panel_orientation``, ``panel_efficiency_pct``, ``installation_year``, ``era5_zone``). They
were random draws to begin with, so they are re-drawn here under a fixed seed. ``era5_zone`` is
resolved from the user's coordinates instead of guessed.

Usage:

    python tools/reconstruct_raw.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from locations import ERA5_ZONES  # noqa: E402

TRAINING_CSV = ROOT / "data" / "training" / "greencashx_training_dataset.csv"
RAW_OUT = ROOT / "data" / "raw"

CALENDAR_COLUMNS = ["timestamp", "hour", "day_of_week", "month", "season",
                    "is_weekend", "is_holiday", "is_peak_hours"]
READING_COLUMNS = ["user_id", "timestamp", "energy_consumed_kwh"]
PROFILE_COLUMNS = ["user_id", "user_type", "city", "area", "pincode", "latitude", "longitude",
                   "discom", "household_size", "connection_type", "tariff_category",
                   "sanctioned_load_kw", "panel_capacity_kw", "panel_tilt_deg",
                   "inverter_capacity_kw", "battery_storage_kwh", "base_consumption_kwh",
                   "tariff_rate_inr"]

CHUNK_ROWS = 500_000


def nearest_zone(lat: float, lon: float) -> str:
    """Closest ERA5 fetch zone by plain euclidean degrees -- adequate at this scale."""
    return min(ERA5_ZONES, key=lambda z: (ERA5_ZONES[z][0] - lat) ** 2
               + (ERA5_ZONES[z][1] - lon) ** 2)


def main() -> int:
    if not TRAINING_CSV.exists():
        raise SystemExit(f"missing {TRAINING_CSV}; nothing to reconstruct from")
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    wanted = sorted(set(CALENDAR_COLUMNS + READING_COLUMNS + PROFILE_COLUMNS))
    print(f"[1/4] Streaming {TRAINING_CSV.name} "
          f"({TRAINING_CSV.stat().st_size / 1e6:,.0f} MB)...")

    readings, profiles = [], []
    for chunk in pd.read_csv(TRAINING_CSV, usecols=wanted, parse_dates=["timestamp"],
                             chunksize=CHUNK_ROWS, low_memory=False):
        readings.append(chunk[READING_COLUMNS + CALENDAR_COLUMNS[1:]])
        profiles.append(chunk[PROFILE_COLUMNS].drop_duplicates("user_id"))

    frame = pd.concat(readings, ignore_index=True).sort_values(["user_id", "timestamp"])
    profile = (pd.concat(profiles, ignore_index=True)
               .drop_duplicates("user_id").reset_index(drop=True))
    print(f"      {len(frame):,} readings | {len(profile)} users "
          f"| {frame.timestamp.min().date()} .. {frame.timestamp.max().date()}")

    print("[2/4] Re-drawing builder-internal profile fields (seed 42)...")
    is_prosumer = profile.user_type.eq("PROSUMER").to_numpy()
    n = len(profile)
    profile["era5_zone"] = [nearest_zone(a, b)
                            for a, b in zip(profile.latitude, profile.longitude)]
    # np.where cannot mix a string array with a float NaN, so build as object explicitly.
    orientation = rng.choice(["South", "South", "South-West", "South-East"], n).astype(object)
    orientation[~is_prosumer] = None
    profile["panel_orientation"] = orientation
    profile["panel_efficiency_pct"] = np.where(
        is_prosumer, rng.uniform(0.180, 0.220, n).round(3), np.nan)
    profile["installation_year"] = np.where(
        is_prosumer, rng.integers(2018, 2024, n).astype(float), np.nan)

    print("[3/4] Splitting consumers and prosumers...")
    consumer_ids = set(profile.loc[~is_prosumer, "user_id"])
    consumer = frame[frame.user_id.isin(consumer_ids)]
    prosumer = frame[~frame.user_id.isin(consumer_ids)][READING_COLUMNS]

    print("[4/4] Writing...")
    for name, data in [("consumer_readings.csv", consumer),
                       ("prosumer_readings.csv", prosumer),
                       ("user_profiles.csv", profile)]:
        path = RAW_OUT / name
        data.to_csv(path, index=False)
        print(f"      {path.relative_to(ROOT)}   {len(data):,} rows  "
              f"{path.stat().st_size / 1e6:,.0f} MB")

    print(f"\nDone. {len(profile)} users "
          f"({int(is_prosumer.sum())} prosumer / {int((~is_prosumer).sum())} consumer) "
          f"across {profile.city.nunique()} cities.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
