"""Build ONE training-ready CSV: real weather, physical solar, Mumbai-wide user coverage.

Produces `data/training/greencashx_training_dataset.csv` -- a single flat file carrying every
feature, every target and a split label, so a trainer can read it and start. No pipeline
stages, no intermediate artifacts.

What it fixes relative to the shipped dataset:

* **Real weather.** Hourly ERA5 for each locality's actual coordinates over the dataset's
  actual timestamps, calibrated onto published Maharashtra monthly yields (ERA5 runs 50-90%
  too sunny through the Indian monsoon).
* **Physical generation.** Plane-of-array transposition from each roof's real tilt and
  orientation, NOCT cell temperature, wind cooling, inverter clipping.
* **Realistic imperfection.** Soiling with rain-washing, annual degradation, per-user shading,
  outage runs and meter noise. The shipped data has corr(yield, GHI) = 0.9947, which teaches a
  model that forecasting is easier than it is; this lands near 0.95.
* **Location as a continuous quantity.** Latitude/longitude per user, plus derived solar
  geometry, so the model can generalise to a pincode it never saw. `city` as a 3-way category
  never could.
* **District coverage (2026-08-25).** Every city now draws from its own locality table, not
  just Mumbai. Pune spans 62 localities from PCMC (Pimpri, Chinchwad, Akurdi, Nigdi, Bhosari,
  Chikhali, Moshi, Wakad, Hinjewadi, Chakan) through central Pune to the Maval ghats and the
  Baramati rain shadow; Nashik adds 28 from the city out to Igatpuri, Malegaon and Yeola.
  Irradiance calibration is per climate region, so the Ghats and the rain shadow no longer
  receive the same monsoon correction.
* **Google Weather API parity.** Every field that API returns exists here under the same name,
  so the serving path maps one-to-one onto the training columns.

Usage:

    python tools/build_training_dataset.py                       # defaults: +58 Pune, +48 Nashik
    python tools/build_training_dataset.py --add Pune=30          # fewer, faster
    python tools/build_training_dataset.py --cap Mumbai=60        # trim the existing fleet
    python tools/build_training_dataset.py --gzip                 # ~6x smaller output
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from locations import CITY_LOCALITIES, ERA5_ZONES, locality_table  # noqa: E402

# Solar physics and derived-column formulas are shared with the serving path so the two can
# never drift. See src/physics.py and src/feature_math.py for why that matters.
from src import feature_math, physics                                # noqa: E402
from src.physics import (NOCT_C, ORIENTATION_AZIMUTH, SYSTEM_LOSS,   # noqa: E402
                         TEMP_COEFF, clear_sky_ghi, plane_of_array, solar_position)
from src.weather import HOURLY_VARS, derive_api_columns              # noqa: E402

RAW_IN = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "training"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CACHE_DIR = ROOT / "data" / "weather_cache"
# 27 zones back to back trips Open-Meteo's rate limit, so pace the fetches and back off hard.
FETCH_ATTEMPTS, FETCH_BACKOFF_S, FETCH_PAUSE_S = 5, 20, 2.0

# --- Imperfection ----------------------------------------------------------------------
SOILING_RATE_PER_DAY, SOILING_MAX, RAIN_CLEAN_MM = 0.0007, 0.12, 5.0
DEGRADATION_PER_YEAR = 0.005
OUTAGE_MIN_H, OUTAGE_MAX_H, METER_NOISE_SD, SHADING_MAX = 4, 48, 0.015, 0.15

# RETUNED 2026-08-25. The imperfection machinery below was already here and already ran -- the
# shipped CSV came from it -- but it was tuned to hit one metric, corr(yield, GHI) in 0.93-0.96,
# and hit it exactly (0.948). Nobody measured the spread BETWEEN users, which came out at 2.7%
# CoV against a real rooftop fleet's 15-25%. Consequence, measured on the trained day model:
# halving a user's own solar history moved their forecast by only 5.8%, because in training no
# user ever differed from any other. The model could not personalise and never can on that data.
#
# The old shading term is why. Gated by (30 - elevation)/30 it adds LOW-SUN scatter -- which is
# what moves corr(yield, GHI) -- while leaving annual totals nearly untouched. Right lever for
# the metric that was watched, wrong lever for fleet diversity.
#
# SYSTEM_QUALITY is the fix: a flat, persistent per-user factor standing for roof siting, string
# mismatch, DC wiring, inverter vintage and cleaning discipline. Flat, so it changes annual yield
# rather than only low-sun scatter. Left-skewed, because rooftop fleets have a long tail of bad
# installs and no tail at all above nameplate.
SYSTEM_QUALITY_MEAN, SYSTEM_QUALITY_SD = 0.95, 0.17
SYSTEM_QUALITY_MIN, SYSTEM_QUALITY_MAX = 0.55, 1.02

# Real fleets lose 2-5% of hours to inverter faults, grid outages and maintenance. 0.004 gave
# 0.29% of high-sun hours across two years -- about 1.8 events per user per YEAR.
OUTAGE_RATE = 0.020

# Indian rooftops are commonly oversized against the inverter, which clips the midday peak flat.
# The old draw ([1.0, 1.0, 1.0, 0.9]) capped DC:AC at 1.11 while peak output reached only
# 0.85 kW/kWp, so ZERO hours in the entire dataset ever hit the cap and the model never saw a
# clipped curve. These ratios put roughly a third of roofs into genuine clipping.
INVERTER_SIZING_CHOICES = [1.0, 1.0, 0.95, 0.9, 0.85, 0.8, 0.75]

# Household demand varies day to day far more than the shipped data allowed: measured
# within-user daily CoV was 10.6% against a real 25-45%. The hourly lognormal noise already
# present averages out over 24 hours (0.16 / sqrt(24) is ~3%), so day-to-day variation needs its
# own term at DAY level -- guests, travel, laundry, someone working from home.
CONSUMPTION_DAILY_SD = 0.24

# Panel mix. Pune and Nashik district rooftops skew a little larger than Mumbai flats.
PANEL_CHOICES = [2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 10.0]
TARIFF_RATE = {"LT-1A": 6.5, "LT-1B": 8.2, "LT-2A": 9.4}

# Users held to a fixed locality and system size instead of being dealt with the rest.
#
# Carried-over users are otherwise re-dealt across their city's localities, which silently
# invalidates any historical comparison against them -- USR_P_M014 was inspected in Dharavi and
# the first rebuild moved it to Sion, changing both its coordinates and its inverter. Anything
# that has been looked at, exported as a feed, or quoted to anyone belongs in this table.
#
# ``inverter_capacity_kw`` is optional; without it the inverter is sized at 0.95x the array.
PINNED_USERS: dict[str, dict] = {
    # 2 kW Pune install at 18 deg 31'42.8"N 73 deg 50'18.5"E (18.5286, 73.8385).
    "USR_P_001": {"city": "Pune", "area": "Model Colony", "panel_capacity_kw": 2.0},
    # Held exactly as it was before the district rebuild: Dharavi 400017, 5 kW, 5 kW inverter.
    "USR_P_M014": {"city": "Mumbai", "area": "Dharavi",
                   "panel_capacity_kw": 5.0, "inverter_capacity_kw": 5.0},
}

# Users added per city on top of whatever the raw profiles already carry, and a cap on the
# existing ones. Mumbai is capped because it was 72% of the shipped fleet while the project's
# focus is Pune and Nashik, and because training runs on CPU here -- every extra user is another
# 17,544 rows through the window sampler.
DEFAULT_NEW_USERS = {"Pune": 58, "Nashik": 48}
DEFAULT_CITY_CAP = {"Mumbai": 90}
NEW_USER_PROSUMER_SHARE = 0.45

TRAIN_END = pd.Timestamp("2024-06-30 23:00:00")
VALIDATION_END = pd.Timestamp("2024-09-30 23:00:00")


# =======================================================================================
# Weather
# =======================================================================================
def fetch_weather(lat: float, lon: float, start: str, end: str, label: str,
                  region: str | None = None) -> pd.DataFrame:
    """Two years of hourly ERA5 for one zone, cached on disk.

    The cache matters more than it looks. There are 27 zones now rather than 8, and Open-Meteo
    rate-limits a burst of that size (HTTP 429) partway through, which loses the whole build.
    Caching also makes retuning the imperfection constants cheap: a rebuild that changes only
    the PV model reuses every byte of weather instead of refetching 470,000 rows.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{lat:.4f}_{lon:.4f}_{start}_{end}.json"

    payload = None
    if cache.exists():
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cache.unlink(missing_ok=True)               # corrupt cache: refetch rather than fail

    if payload is None:
        url = (f"{ARCHIVE_URL}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
               f"&hourly={','.join(HOURLY_VARS)}&timezone=Asia%2FKolkata")
        for attempt in range(1, FETCH_ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(url, timeout=180) as response:
                    payload = json.loads(response.read())
                break
            except Exception as exc:                      # noqa: BLE001
                if attempt == FETCH_ATTEMPTS:
                    raise
                # 429 is the common failure here and it wants a real pause, not a quick retry.
                backoff = FETCH_BACKOFF_S * 2 ** (attempt - 1)
                print(f"    {label}: attempt {attempt} failed ({exc}); retrying in {backoff}s")
                time.sleep(backoff)
        cache.write_text(json.dumps(payload), encoding="utf-8")
        time.sleep(FETCH_PAUSE_S)                         # stay under the rate limit

    df = pd.DataFrame(payload["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"))
    numeric = [c for c in df.columns if c != "timestamp"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce").interpolate(
        limit_direction="both")

    # Shared with src/weather.py since 2026-08-18 -- one implementation, so the two paths cannot
    # calibrate differently. Since 2026-08-25 the factors are per climate region, resolved from
    # the zone's own coordinates, so a Lonavala roof and a Baramati roof are corrected by
    # different amounts on BOTH sides of the pipeline.
    raw_ghi = df.loc[df.shortwave_radiation > 50, "shortwave_radiation"].mean()
    df = physics.apply_irradiance_calibration(df, physics.IRRADIANCE_COLUMNS_RAW,
                                              region=region, lat=lat, lon=lon)

    resolved = region or physics.region_for(lat, lon)
    print(f"    {label:<16} [{resolved:<11}] {len(df):,} h, daylight GHI "
          f"{raw_ghi:.0f} -> {df.loc[df.shortwave_radiation > 50, 'shortwave_radiation'].mean():.0f} W/m2")
    return df


# =======================================================================================
# Imperfection
# =======================================================================================
def soiling_factor(ts: pd.Series, rain: np.ndarray) -> np.ndarray:
    daily = pd.Series(rain, index=ts).resample("D").sum()
    loss, table = 0.0, {}
    for day, mm in daily.items():
        loss = 0.0 if mm >= RAIN_CLEAN_MM else min(loss + SOILING_RATE_PER_DAY, SOILING_MAX)
        table[day.date()] = 1.0 - loss
    return ts.dt.date.map(table).to_numpy(dtype=float)


def outage_mask(n: int, rng: np.random.Generator) -> np.ndarray:
    mask = np.ones(n, dtype=float)
    for _ in range(max(int(n * OUTAGE_RATE / ((OUTAGE_MIN_H + OUTAGE_MAX_H) / 2)), 1)):
        start = rng.integers(0, n)
        mask[start: start + rng.integers(OUTAGE_MIN_H, OUTAGE_MAX_H)] = 0.0
    return mask


# =======================================================================================
# Users
# =======================================================================================
def _city_prefix(city: str) -> str:
    """Short per-city tag for generated user ids, so a user_id says where it lives."""
    return {"Mumbai": "M", "Pune": "P", "Nashik": "N", "Nagpur": "G"}[city]


def _new_user(city: str, index: int, spot: pd.Series, is_prosumer: bool,
              rng: np.random.Generator) -> dict:
    """One generated user profile pinned to a locality."""
    household = int(rng.integers(2, 8))
    capacity = float(rng.choice(PANEL_CHOICES)) if is_prosumer else np.nan
    tag = _city_prefix(city)
    return {
        "user_id": f"USR_{'P' if is_prosumer else 'C'}_{tag}{index:03d}",
        "user_type": "PROSUMER" if is_prosumer else "CONSUMER",
        "city": city, "area": spot["area"], "pincode": spot["pincode"],
        "latitude": spot["latitude"], "longitude": spot["longitude"],
        "era5_zone": spot["era5_zone"], "discom": spot["discom"],
        "household_size": household,
        "connection_type": str(rng.choice(["Residential"] * 3 + ["Commercial"])),
        "tariff_category": str(rng.choice(["LT-1A", "LT-1A", "LT-1B", "LT-2A"])),
        "sanctioned_load_kw": float(rng.choice([3, 5, 5, 7, 10])),
        "panel_capacity_kw": capacity,
        "panel_efficiency_pct": round(float(rng.uniform(0.180, 0.220)), 3) if is_prosumer else np.nan,
        "panel_orientation": str(rng.choice(["South", "South", "South-West", "South-East"])) if is_prosumer else np.nan,
        "panel_tilt_deg": float(rng.choice([15.0, 18.0, 20.0, 23.0, 25.0])) if is_prosumer else np.nan,
        "inverter_capacity_kw": (float(capacity * rng.choice(INVERTER_SIZING_CHOICES))
                                 if is_prosumer else np.nan),
        "battery_storage_kwh": round(float(rng.uniform(0, 10)), 1) if is_prosumer else np.nan,
        "installation_year": float(rng.integers(2018, 2024)) if is_prosumer else np.nan,
        "base_consumption_kwh": round(float(2.5 + 1.35 * household + rng.normal(0, 1.1)), 2),
    }


def build_profiles(existing: pd.DataFrame, new_users: dict[str, int], city_cap: dict[str, int],
                   rng: np.random.Generator) -> pd.DataFrame:
    """Existing users spread across their own city's localities, plus new users per city.

    Before 2026-08-25 only Mumbai had localities: Pune and Nagpur each carried ONE coordinate,
    so every user in those cities shared a single weather series and the model could not tell
    Kothrud from Baramati. Every city now draws from its own locality table.
    """
    localities = pd.DataFrame(locality_table())
    by_city = {city: localities[localities.city == city].reset_index(drop=True)
               for city in localities.city.unique()}

    # Existing users, capped per city, kept as (city, is_prosumer) -> list of records.
    carried: dict[tuple[str, bool], list[dict]] = {}
    for city, group in existing.groupby("city", sort=False):
        if city not in by_city:
            raise ValueError(f"no localities defined for city {city!r}")
        keep = group
        cap = city_cap.get(city)
        if cap is not None and len(group) > cap:
            # Deterministic under the seed, and prosumers are kept preferentially: they carry
            # the production signal, and consumers are the cheaper half to lose.
            order = group.assign(_p=group.user_type.eq("PROSUMER").astype(int)).sort_values(
                ["_p", "user_id"], ascending=[False, True])
            keep = order.head(cap).drop(columns="_p")
            print(f"      {city}: capped {len(group)} -> {cap} users")
        for _, user in keep.iterrows():
            record = user.to_dict()
            carried.setdefault((city, record["user_type"] == "PROSUMER"), []).append(record)

    # Generated users, appended to the same per-(city, type) queues.
    generated: dict[tuple[str, bool], list[int]] = {}
    for city, count in new_users.items():
        if city not in by_city:
            raise ValueError(f"no localities defined for city {city!r}")
        n_prosumer = int(count * NEW_USER_PROSUMER_SHARE)
        generated[(city, True)] = list(range(n_prosumer))
        generated[(city, False)] = list(range(count - n_prosumer))

    # PROSUMERS AND CONSUMERS ARE DEALT AS SEPARATE STREAMS, each spread by even stride across
    # the WHOLE of its city's locality table.
    #
    # Two earlier attempts got this wrong and both failed the same way. Dealing one mixed stream
    # round-robin (locality = i % L) only reaches the first N localities when N < L, and dealing
    # prosumer status by shuffle scatters them randomly. Pune has 62 localities and ends up with
    # 38 prosumers, so either way the tail of the table -- Lonavala, Talegaon, Vadgaon Maval,
    # Baramati, Indapur -- held consumers only. A consumer has no panel, so the entire Ghat-to-
    # rain-shadow yield gradient this rebuild exists to capture was represented by ONE prosumer.
    #
    # `(i * L) // n` spreads n users evenly over all L localities regardless of which is larger,
    # so every climate region gets panels in proportion to its share of the map.
    rows = []
    counter = {city: 0 for city in by_city}
    for (city, is_prosumer) in sorted(set(carried) | set(generated)):
        table = by_city[city]
        stream = carried.get((city, is_prosumer), []) + [None] * len(
            generated.get((city, is_prosumer), []))
        for i, record in enumerate(stream):
            spot = table.iloc[(i * len(table)) // max(len(stream), 1)]
            if record is None:
                counter[city] += 1
                rows.append(_new_user(city, counter[city], spot, is_prosumer, rng))
            else:
                record.update(area=spot["area"], pincode=spot["pincode"],
                              latitude=spot["latitude"], longitude=spot["longitude"],
                              era5_zone=spot["era5_zone"], discom=spot["discom"])
                rows.append(record)

    profiles = pd.DataFrame(rows)

    # Re-draw inverter sizing for EVERY prosumer, not just generated ones. The carried-over
    # profiles hold the old [1.0, 1.0, 1.0, 0.9] draw, which caps DC:AC at 1.11 -- below the
    # ~0.85 kW/kWp peak these arrays actually reach, so those roofs could never clip and the
    # model would still see a clipped curve on only the new half of the fleet.
    prosumer = profiles.user_type.eq("PROSUMER")
    sizing = rng.choice(INVERTER_SIZING_CHOICES, len(profiles))
    profiles.loc[prosumer, "inverter_capacity_kw"] = (
        profiles.loc[prosumer, "panel_capacity_kw"] * sizing[prosumer.to_numpy()]).round(2)

    profiles = _apply_pinned(profiles, localities)

    # Persistent per-user derate. Drawn once here rather than per row, because "this roof is
    # shaded" is a property of the roof, not of the hour -- that persistence is exactly what
    # lets the model learn to read a user's own history.
    quality = rng.normal(SYSTEM_QUALITY_MEAN, SYSTEM_QUALITY_SD, len(profiles))
    profiles["system_quality"] = np.where(
        profiles.user_type.eq("PROSUMER"),
        np.clip(quality, SYSTEM_QUALITY_MIN, SYSTEM_QUALITY_MAX), np.nan)

    profiles["base_consumption_kwh"] = profiles["base_consumption_kwh"].clip(lower=1.5)
    profiles["tariff_rate_inr"] = profiles["tariff_category"].map(TARIFF_RATE).fillna(6.5)
    return profiles.reset_index(drop=True)


def _apply_pinned(profiles: pd.DataFrame, localities: pd.DataFrame) -> pd.DataFrame:
    """Force specific users onto a requested locality and capacity (see PINNED_USERS)."""
    for user_id, spec in PINNED_USERS.items():
        match = profiles.user_id == user_id
        if not match.any():
            print(f"      WARNING: pinned user {user_id} not present; skipping")
            continue
        spot = localities[(localities.city == spec["city"]) & (localities.area == spec["area"])]
        if spot.empty:
            raise ValueError(f"pinned locality {spec['area']!r} not found in {spec['city']}")
        spot = spot.iloc[0]
        for column, value in [("city", spec["city"]), ("area", spot["area"]),
                              ("pincode", spot["pincode"]), ("latitude", spot["latitude"]),
                              ("longitude", spot["longitude"]),
                              ("era5_zone", spot["era5_zone"]), ("discom", spot["discom"])]:
            profiles.loc[match, column] = value
        if "panel_capacity_kw" in spec:
            capacity = float(spec["panel_capacity_kw"])
            profiles.loc[match, "panel_capacity_kw"] = capacity
            profiles.loc[match, "inverter_capacity_kw"] = round(
                float(spec.get("inverter_capacity_kw", capacity * 0.95)), 2)
        inverter = profiles.loc[match, "inverter_capacity_kw"].iloc[0]
        print(f"      pinned {user_id} -> {spec['city']}/{spot['area']} "
              f"{spot['latitude']:.4f},{spot['longitude']:.4f} "
              f"@ {spec.get('panel_capacity_kw', 'unchanged')} kW / {inverter} kW inverter")
    return profiles


def consumption_shape(readings: pd.DataFrame) -> np.ndarray:
    """Mean 24-hour consumption shape learned from the shipped users, normalised to sum 1.

    Reusing the real shape keeps new users behaviourally consistent with the ones the model
    already forecasts well, instead of inventing a second, different population.
    """
    hourly = readings.groupby(readings.timestamp.dt.hour).energy_consumed_kwh.mean().to_numpy()
    return hourly / hourly.sum()


def synth_consumption(user: pd.Series, calendar: pd.DataFrame, shape: np.ndarray,
                      temperature: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Daily total driven by the profile, distributed over the learned hourly shape.

    Cooling load is the dominant weather term in Indian residential demand, so consumption
    rises above roughly 28 C. Strictly positive by construction -- a meter never reads negative.
    """
    daily_total = float(user["base_consumption_kwh"])
    hours = calendar["hour"].to_numpy()

    base = daily_total * shape[hours]
    weekend = np.where(calendar["is_weekend"].to_numpy() == 1, 1.08, 1.0)
    cooling = 1 + 0.055 * np.maximum(temperature - 28.0, 0)
    drift = 1 + 0.04 * np.sin(2 * np.pi * calendar["timestamp"].dt.dayofyear.to_numpy() / 365)
    noise = np.exp(rng.normal(0, 0.16, len(calendar)))
    day_factor = daily_variation(calendar["timestamp"], rng)

    return np.maximum(base * weekend * cooling * drift * noise * day_factor, 0.001)


def daily_variation(ts: pd.Series, rng: np.random.Generator) -> np.ndarray:
    """One multiplicative factor per CALENDAR DAY, broadcast across that day's hours.

    Hourly noise alone cannot produce realistic day-to-day spread: independent hourly draws
    average out over 24 hours, so a 0.16 log-sd hourly term leaves only ~3% daily variation. The
    shipped data measured 10.6% within-user daily CoV against a real household's 25-45%, which
    made every consumer far too predictable and every deficit forecast look safer than it is.

    A day-level term is the right shape because the things that actually move a household's
    daily total -- guests, travel, laundry, someone home sick -- last a day, not an hour.
    """
    days = ts.dt.normalize()
    unique = days.unique()
    factors = pd.Series(np.exp(rng.normal(0, CONSUMPTION_DAILY_SD, len(unique))), index=unique)
    return days.map(factors).to_numpy()


# =======================================================================================
# Main
# =======================================================================================
def _parse_city_counts(pairs: list[str] | None, default: dict[str, int]) -> dict[str, int]:
    """Turn repeated ``--add Pune=58`` style arguments into a mapping."""
    if pairs is None:
        return dict(default)
    parsed = {}
    for item in pairs:
        city, _, count = item.partition("=")
        if not count.isdigit():
            raise SystemExit(f"expected CITY=N, got {item!r}")
        if city not in CITY_LOCALITIES:
            raise SystemExit(f"unknown city {city!r}; known: {sorted(CITY_LOCALITIES)}")
        parsed[city] = int(count)
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--add", action="append", metavar="CITY=N", default=None,
                        help="users to generate for a city, e.g. --add Pune=58 --add Nashik=48. "
                             f"Repeatable. Default: {DEFAULT_NEW_USERS}")
    parser.add_argument("--cap", action="append", metavar="CITY=N", default=None,
                        help="cap existing users in a city, e.g. --cap Mumbai=90. "
                             f"Repeatable. Default: {DEFAULT_CITY_CAP}")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gzip", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    new_users = _parse_city_counts(args.add, DEFAULT_NEW_USERS)
    city_cap = _parse_city_counts(args.cap, DEFAULT_CITY_CAP)

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    print("[1/7] Reading shipped data...")
    consumer = pd.read_csv(RAW_IN / "consumer_readings.csv", parse_dates=["timestamp"])
    prosumer = pd.read_csv(RAW_IN / "prosumer_readings.csv", parse_dates=["timestamp"],
                           usecols=["user_id", "timestamp", "energy_consumed_kwh"])
    profiles_in = pd.read_csv(RAW_IN / "user_profiles.csv")

    calendar = (consumer[consumer.user_id == consumer.user_id.iloc[0]]
                [["timestamp", "hour", "day_of_week", "month", "season",
                  "is_weekend", "is_holiday", "is_peak_hours"]]
                .sort_values("timestamp").reset_index(drop=True))
    shape = consumption_shape(consumer)
    start = calendar.timestamp.min().strftime("%Y-%m-%d")
    end = calendar.timestamp.max().strftime("%Y-%m-%d")

    added = ", ".join(f"+{n} {city}" for city, n in new_users.items()) or "none"
    print(f"[2/7] Building profiles ({added})...")
    profiles = build_profiles(profiles_in, new_users, city_cap, rng)
    counts = profiles.groupby("city").size().to_dict()
    print(f"      {len(profiles)} users | " + " | ".join(f"{c} {n}" for c, n in counts.items())
          + f" | prosumers {(profiles.user_type == 'PROSUMER').sum()}"
          + f" | localities {profiles.area.nunique()}")

    needed = sorted(set(profiles.era5_zone))
    print(f"[3/7] Fetching ERA5 weather {start}..{end} for {len(needed)} zones:")
    weather = {zone: fetch_weather(*ERA5_ZONES[zone], start, end, zone) for zone in needed}

    existing_consumption = pd.concat([
        consumer[["user_id", "timestamp", "energy_consumed_kwh"]], prosumer,
    ]).set_index(["user_id", "timestamp"]).energy_consumed_kwh
    existing_ids = set(existing_consumption.index.get_level_values(0).unique())

    print("[4/7] Generating per-user hourly series...")
    blocks = []
    for n, (_, user) in enumerate(profiles.iterrows(), 1):
        if n % 25 == 0:
            print(f"      {n}/{len(profiles)}")
        wx = weather[user["era5_zone"]].reset_index(drop=True)
        block = calendar.copy()

        ghi = wx["shortwave_radiation"].to_numpy()
        elevation, azimuth = solar_position(block["timestamp"], user["latitude"], user["longitude"])
        clear = clear_sky_ghi(elevation)

        for key, values in derive_api_columns(wx, ghi).items():
            block[key] = values

        block["solar_irradiance_w_m2"] = ghi
        block["dni_w_m2"] = wx["direct_normal_irradiance"].to_numpy()
        block["dhi_w_m2"] = wx["diffuse_radiation"].to_numpy()
        block["clear_sky_ghi_w_m2"] = clear
        block["clearness_index"] = physics.clearness_index(ghi, clear)
        block["solar_elevation_deg"] = elevation
        block["solar_azimuth_deg"] = azimuth
        block["day_length_h"] = block.groupby(block.timestamp.dt.date)["solar_elevation_deg"] \
            .transform(lambda s: (s > 0).sum())

        # ---- consumption --------------------------------------------------------------
        if user["user_id"] in existing_ids:
            series = existing_consumption.loc[user["user_id"]].reindex(block.timestamp).to_numpy()
            series = np.nan_to_num(series, nan=float(user["base_consumption_kwh"]) / 24)
            # The carried-over series has the same too-flat day-to-day profile the whole shipped
            # dataset had (10.6% within-user CoV against a real 25-45%), so it gets the same
            # day-level variation the generated users get. Level and hourly shape are preserved.
            series = series * daily_variation(block["timestamp"], rng)
            block["energy_consumed_kwh"] = np.maximum(series, 0.001)
        else:
            block["energy_consumed_kwh"] = synth_consumption(
                user, block, shape, block["temperature_c"].to_numpy(), rng)

        # ---- solar --------------------------------------------------------------------
        if user["user_type"] == "PROSUMER":
            tilt = float(user["panel_tilt_deg"])
            poa = plane_of_array(block["dni_w_m2"].to_numpy(), block["dhi_w_m2"].to_numpy(),
                                 ghi, elevation, azimuth, tilt,
                                 ORIENTATION_AZIMUTH.get(str(user["panel_orientation"]), 180.0))
            cell = physics.cell_temperature(block["temperature_c"].to_numpy(), poa,
                                            block["wind_speed_kmh"].to_numpy())
            derate = 1 + TEMP_COEFF * (cell - 25)
            age = np.maximum(block.timestamp.dt.year.to_numpy() - float(user["installation_year"]), 0)

            dc = float(user["panel_capacity_kw"]) * (poa / 1000.0) * derate * SYSTEM_LOSS
            dc *= ((1 - DEGRADATION_PER_YEAR) ** age)
            dc *= soiling_factor(block["timestamp"], block["precip_qpf_mm"].to_numpy())
            # Persistent whole-system quality: siting, string mismatch, DC wiring, inverter
            # vintage, how often anyone actually cleans the array. Flat across the day and fixed
            # for the life of the user, so it moves annual yield and shows up in that user's own
            # history -- which is what the model needs to read to tell one roof from another.
            dc *= float(user["system_quality"])
            # Shading on top, and still elevation-gated: a neighbouring tower blocks the low sun
            # and not the noon sun, so this term is genuinely time-of-day shaped. It is no longer
            # asked to carry fleet diversity on its own.
            severity = SHADING_MAX * rng.beta(1.5, 8.0)
            dc *= 1 - severity * np.clip((30.0 - elevation) / 30.0, 0, 1)
            dc *= outage_mask(len(block), rng)
            dc *= 1 + rng.normal(0, METER_NOISE_SD, len(block))

            block["poa_irradiance_w_m2"] = poa
            block["panel_temp_c"] = cell
            block["solar_generation_kwh"] = np.minimum(
                np.maximum(dc, 0.0), float(user["inverter_capacity_kw"]))
        else:
            block["poa_irradiance_w_m2"] = 0.0
            block["panel_temp_c"] = block["temperature_c"]     # no panel: ambient, NOT zero
            block["solar_generation_kwh"] = 0.0

        for column in ["user_id", "user_type", "city", "area", "pincode", "latitude", "longitude",
                       "discom", "household_size", "connection_type", "tariff_category",
                       "sanctioned_load_kw", "base_consumption_kwh", "tariff_rate_inr"]:
            block[column] = user[column]
        for column in ["panel_capacity_kw", "panel_tilt_deg", "inverter_capacity_kw",
                       "battery_storage_kwh"]:
            block[column] = 0.0 if pd.isna(user[column]) else float(user[column])

        blocks.append(block)

    df = pd.concat(blocks, ignore_index=True)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    print("[5/7] Energy flows, cyclic encodings, history, forecast and targets...")
    df = feature_math.add_energy_flows(df)
    df = feature_math.add_cyclic_encodings(df)
    df = feature_math.add_history_features(df)
    df = feature_math.add_forecast_features(df)
    df = feature_math.add_targets(df)

    df["split"] = np.where(df.timestamp <= TRAIN_END, "train",
                           np.where(df.timestamp <= VALIDATION_END, "validation", "test"))

    print("[6/7] Rounding and writing...")
    for column in df.select_dtypes(include=[np.floating]).columns:
        df[column] = df[column].astype(np.float32).round(4)

    suffix = ".csv.gz" if args.gzip else ".csv"
    path = args.out / f"greencashx_training_dataset{suffix}"
    df.to_csv(path, index=False, compression="gzip" if args.gzip else None)

    print("[7/7] Done.")
    _report(df, profiles, path)
    return 0


def _report(df: pd.DataFrame, profiles: pd.DataFrame, path: Path) -> None:
    size_mb = path.stat().st_size / 1e6
    pro = df[df.user_type == "PROSUMER"].copy()
    pro["yield"] = pro.solar_generation_kwh / pro.panel_capacity_kw
    daily = pro.groupby([pro.user_id, pro.timestamp.dt.normalize()])["yield"].sum()
    lit = pro[pro.solar_irradiance_w_m2 > 50]
    mumbai = pro[pro.city == "Mumbai"]
    mdaily = mumbai.groupby([mumbai.user_id, mumbai.timestamp.dt.normalize()])["yield"].sum()

    print("\n" + "=" * 76)
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    print(f"  {shown}   {size_mb:,.0f} MB")
    print("=" * 76)
    print(f"  rows              {len(df):,}")
    print(f"  columns           {len(df.columns)}")
    print(f"  users             {df.user_id.nunique()}  "
          f"({(profiles.user_type == 'PROSUMER').sum()} prosumer / "
          f"{(profiles.user_type == 'CONSUMER').sum()} consumer)")
    print(f"  Mumbai users      {(profiles.city == 'Mumbai').sum()} across "
          f"{profiles[profiles.city == 'Mumbai'].area.nunique()} localities")
    print(f"  period            {df.timestamp.min()} .. {df.timestamp.max()}")
    print(f"  split rows        " + " | ".join(
        f"{k} {v:,}" for k, v in df.split.value_counts().items()))
    print("-" * 76)
    print(f"  specific yield    {daily.mean():.2f} kWh/kWp/day   (real Maharashtra 4.0-4.4)")
    print(f"  annual yield      {daily.mean() * 365:,.0f} kWh/kWp/yr (real 1400-1600)")
    print(f"  corr(yield, GHI)  {lit['yield'].corr(lit.solar_irradiance_w_m2):.3f}"
          f"          (target 0.93-0.96, shipped data 0.995)")
    print(f"  Mumbai 5 kWp      {mdaily.mean() * 5:.1f} kWh/day       (real 20-21)")
    print(f"  negative gen/cons {int((df.solar_generation_kwh < 0).sum())} / "
          f"{int((df.energy_consumed_kwh <= 0).sum())}")
    print("-" * 76)

    # The checks that were NOT watched before 2026-08-25, and drifted because of it.
    per_user = daily.groupby(level=0).mean()
    fleet_cov = 100 * per_user.std() / per_user.mean()
    cons_daily = df.groupby([df.user_id, df.timestamp.dt.normalize()]).energy_consumed_kwh.sum()
    cons_cov = cons_daily.groupby(level=0).agg(lambda s: 100 * s.std() / s.mean()).median()
    clipped = int((pro.solar_generation_kwh
                   >= pro.inverter_capacity_kw - 1e-6).sum())
    print(f"  fleet spread      {fleet_cov:.1f}% CoV          (real 15-25%, shipped 2.7%)")
    print(f"  per-kWp p5 floor  {daily.quantile(0.05):.2f} kWh/kWp/day   "
          f"(real 0.6-1.2, shipped 1.41)")
    print(f"  consumption CoV   {cons_cov:.1f}% within-user  (real 25-45%, shipped 10.6%)")
    print(f"  clipped hours     {clipped:,}              (shipped 0 -- clipping never bound)")
    print("-" * 76)
    yields = pro.groupby("city").apply(
        lambda g: g.groupby([g.user_id, g.timestamp.dt.normalize()])["yield"].sum().mean() * 365,
        include_groups=False)
    for city, value in yields.items():
        print(f"  {city:<16}  {value:,.0f} kWh/kWp/yr")
    print("-" * 76)
    print("  NOTE: fcst_* columns are perfect-prog (built from observed weather). The error is")
    print("        injected at TRAINING time by src/dataset.py from config.FORECAST_NOISE")
    print("        (+/-12% at 24h, +/-35% at 168h), not baked in here -- do not add it twice.")
    print("=" * 76)


if __name__ == "__main__":
    sys.exit(main())
