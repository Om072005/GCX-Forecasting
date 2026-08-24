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
* **Mumbai coverage.** 35 localities from Colaba to Dahisar and Dharavi to Mulund.
* **Google Weather API parity.** Every field that API returns exists here under the same name,
  so the serving path maps one-to-one onto the training columns.

Usage:

    python tools/build_training_dataset.py                    # default 100 new Mumbai users
    python tools/build_training_dataset.py --new-mumbai 60    # smaller, faster
    python tools/build_training_dataset.py --gzip             # ~6x smaller output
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
from mumbai_locations import ERA5_ZONES, OTHER_CITIES, locality_table  # noqa: E402

# Solar physics and derived-column formulas are shared with the serving path so the two can
# never drift. See src/physics.py and src/feature_math.py for why that matters.
from src import feature_math, physics                                # noqa: E402
from src.physics import (NOCT_C, ORIENTATION_AZIMUTH, SYSTEM_LOSS,   # noqa: E402
                         TEMP_COEFF, clear_sky_ghi, plane_of_array, solar_position)
from src.weather import HOURLY_VARS, derive_api_columns              # noqa: E402

RAW_IN = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "training"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# --- Imperfection ----------------------------------------------------------------------
SOILING_RATE_PER_DAY, SOILING_MAX, RAIN_CLEAN_MM = 0.0007, 0.12, 5.0
DEGRADATION_PER_YEAR, OUTAGE_RATE = 0.005, 0.004
OUTAGE_MIN_H, OUTAGE_MAX_H, METER_NOISE_SD, SHADING_MAX = 4, 48, 0.015, 0.15

# ERA5 monsoon bias correction, calibrated onto published Maharashtra rooftop yields.
# MOVED to src/physics.py on 2026-08-18 and re-exported here for backwards compatibility. It was
# defined only in this file, so the serving path never applied it and every live forecast fed the
# model irradiance ~1.8x brighter than training through the monsoon. It now lives beside the other
# physics shared by the builder and the serving path, which is the whole reason that module exists.
MONTHLY_IRRADIANCE_CALIBRATION = physics.MONTHLY_IRRADIANCE_CALIBRATION

# Mumbai rooftops skew smaller than the Pune/Nagpur mix in the shipped data.
PANEL_CHOICES = [2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 10.0]
TARIFF_RATE = {"LT-1A": 6.5, "LT-1B": 8.2, "LT-2A": 9.4}

TRAIN_END = pd.Timestamp("2024-06-30 23:00:00")
VALIDATION_END = pd.Timestamp("2024-09-30 23:00:00")


# =======================================================================================
# Weather
# =======================================================================================
def fetch_weather(lat: float, lon: float, start: str, end: str, label: str) -> pd.DataFrame:
    url = (f"{ARCHIVE_URL}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
           f"&hourly={','.join(HOURLY_VARS)}&timezone=Asia%2FKolkata")
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                payload = json.loads(response.read())
            break
        except Exception as exc:                          # noqa: BLE001
            if attempt == 3:
                raise
            print(f"    {label}: attempt {attempt} failed ({exc}); retrying")
            time.sleep(5 * attempt)

    df = pd.DataFrame(payload["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"))
    numeric = [c for c in df.columns if c != "timestamp"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce").interpolate(
        limit_direction="both")

    # Shared with src/weather.py since 2026-08-18 -- one implementation, so the two paths cannot
    # calibrate differently. Behaviour here is unchanged.
    df = physics.apply_irradiance_calibration(df, physics.IRRADIANCE_COLUMNS_RAW)

    print(f"    {label}: {len(df):,} h, daylight GHI "
          f"{df.loc[df.shortwave_radiation > 50, 'shortwave_radiation'].mean():.0f} W/m2")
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
def build_profiles(existing: pd.DataFrame, n_new: int, rng: np.random.Generator) -> pd.DataFrame:
    """Existing 80 users placed on the map, plus new Mumbai users spread across all localities."""
    localities = pd.DataFrame(locality_table())

    rows = []
    for _, user in existing.iterrows():
        record = user.to_dict()
        if record["city"] == "Mumbai":
            spot = localities.iloc[rng.integers(0, len(localities))]
            record.update(area=spot["area"], pincode=spot["pincode"],
                          latitude=spot["latitude"], longitude=spot["longitude"],
                          era5_zone=spot["era5_zone"], discom=spot["discom"])
        else:
            pincode, lat, lon = OTHER_CITIES[record["city"]]
            record.update(area=record["city"], pincode=pincode, latitude=lat, longitude=lon,
                          era5_zone=record["city"].lower())
        rows.append(record)

    # New Mumbai users, dealt round-robin so every locality is represented.
    n_prosumer = int(n_new * 0.45)
    for i in range(n_new):
        spot = localities.iloc[i % len(localities)]
        is_prosumer = i < n_prosumer
        household = int(rng.integers(2, 8))
        connection = str(rng.choice(["Residential", "Residential", "Residential", "Commercial"]))
        tariff = str(rng.choice(["LT-1A", "LT-1A", "LT-1B", "LT-2A"]))
        capacity = float(rng.choice(PANEL_CHOICES)) if is_prosumer else np.nan

        rows.append({
            "user_id": f"USR_{'P' if is_prosumer else 'C'}_M{i + 1:03d}",
            "user_type": "PROSUMER" if is_prosumer else "CONSUMER",
            "city": "Mumbai", "area": spot["area"], "pincode": spot["pincode"],
            "latitude": spot["latitude"], "longitude": spot["longitude"],
            "era5_zone": spot["era5_zone"], "discom": spot["discom"],
            "household_size": household,
            "connection_type": connection, "tariff_category": tariff,
            "sanctioned_load_kw": float(rng.choice([3, 5, 5, 7, 10])),
            "panel_capacity_kw": capacity,
            "panel_efficiency_pct": round(float(rng.uniform(0.180, 0.220)), 3) if is_prosumer else np.nan,
            "panel_orientation": str(rng.choice(["South", "South", "South-West", "South-East"])) if is_prosumer else np.nan,
            "panel_tilt_deg": float(rng.choice([15.0, 18.0, 20.0, 23.0, 25.0])) if is_prosumer else np.nan,
            # Indian rooftop inverters are typically sized at or just under the array. A 1.25
            # DC/AC ratio is common in utility-scale but rare on residential roofs here.
            "inverter_capacity_kw": float(capacity * rng.choice([1.0, 1.0, 1.0, 0.9])) if is_prosumer else np.nan,
            "battery_storage_kwh": round(float(rng.uniform(0, 10)), 1) if is_prosumer else np.nan,
            "installation_year": float(rng.integers(2018, 2024)) if is_prosumer else np.nan,
            "base_consumption_kwh": round(float(2.5 + 1.35 * household + rng.normal(0, 1.1)), 2),
        })

    profiles = pd.DataFrame(rows)
    profiles["base_consumption_kwh"] = profiles["base_consumption_kwh"].clip(lower=1.5)
    profiles["tariff_rate_inr"] = profiles["tariff_category"].map(TARIFF_RATE).fillna(6.5)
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

    return np.maximum(base * weekend * cooling * drift * noise, 0.001)


# =======================================================================================
# Main
# =======================================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new-mumbai", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gzip", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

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

    print(f"[2/7] Building profiles (+{args.new_mumbai} Mumbai users)...")
    profiles = build_profiles(profiles_in, args.new_mumbai, rng)
    print(f"      {len(profiles)} users | Mumbai {(profiles.city == 'Mumbai').sum()} "
          f"| prosumers {(profiles.user_type == 'PROSUMER').sum()} "
          f"| localities {profiles.area.nunique()}")

    print(f"[3/7] Fetching ERA5 weather {start}..{end} for "
          f"{len(ERA5_ZONES) + len(OTHER_CITIES)} zones:")
    weather = {z: fetch_weather(lat, lon, start, end, z) for z, (lat, lon) in ERA5_ZONES.items()}
    for city, (_, lat, lon) in OTHER_CITIES.items():
        weather[city.lower()] = fetch_weather(lat, lon, start, end, city)

    existing_consumption = pd.concat([
        consumer[["user_id", "timestamp", "energy_consumed_kwh"]], prosumer,
    ]).set_index(["user_id", "timestamp"]).energy_consumed_kwh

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
        key = (user["user_id"], )
        if user["user_id"] in existing_consumption.index.get_level_values(0):
            series = existing_consumption.loc[key[0]].reindex(block.timestamp).to_numpy()
            block["energy_consumed_kwh"] = np.nan_to_num(series, nan=float(user["base_consumption_kwh"]) / 24)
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
            # Shading is heavily skewed: most roofs are barely obstructed, a few are badly
            # hemmed in by neighbouring towers. A uniform draw would put the population mean
            # at ~8%, roughly triple what a real rooftop fleet averages.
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
    print(f"  {path.relative_to(ROOT)}   {size_mb:,.0f} MB")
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
    print("  NOTE: fcst_* columns are perfect-prog (built from observed weather). Before")
    print("        training, add forecast error -- roughly +/-12% at 24h and +/-35% at 168h --")
    print("        or the model will over-trust them and disappoint against the live API.")
    print("=" * 76)


if __name__ == "__main__":
    sys.exit(main())
