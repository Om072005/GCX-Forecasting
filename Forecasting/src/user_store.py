"""Known users, resolved by id, with a live meter history -- so one command forecasts them.

The training fleet has profiles and two years of meter history, but that history ends
2024-12-31 and no live weather provider reaches back that far. The old answer was an export
step that shifted the last 14 days of 2024 forward to "now" -- which paired December readings
with whatever month it actually was (measured 2026-08-28: solar history inflated ~1.46x, and the
three horizons disagreed with each other for the same roof and the same weather).

This module replaces that with a history that is consistent with *today's* weather:

* **Solar generation** is recomputed from the real past-hours Open-Meteo weather, through the
  same plane-of-array + cell-temperature chain the dataset builder used, scaled by this roof's
  own **performance ratio** -- measured from its dataset history as actual generation over
  clean-physics generation. That ratio carries what makes one roof differ from another (system
  quality, shading, soiling, outages), which is exactly what the model reads from the history.
* **Consumption** is the user's own load from the **same calendar weeks** of the dataset,
  shifted by whole 52-week blocks so weekdays line up. October load for an October forecast,
  never December's.
* **Panel orientation** is not stored in the training CSV, so it is recovered per roof by
  matching the stored plane-of-array irradiance against each candidate orientation.

What this still is not: a real meter. Until GreenCashX streams real readings (via the HTTP API
in :mod:`serve`), the history is a faithful reconstruction, and the forecast inherits that.

The first call streams the 2.5 GB training CSV once (~1-2 min) into ``data/serving/``; every
later call loads a ~20 MB store in well under a second. The store is rebuilt automatically when
the training CSV changes, because a rebuild re-deals unpinned users across localities.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as cfg, live_features as lf, physics

logger = logging.getLogger(__name__)

STORE_VERSION = 1
CHUNK_ROWS = 500_000
# 52 weeks: shifting by a multiple of this keeps every timestamp on the same weekday.
ALIGN_STEP = pd.Timedelta(days=364)
# Performance-ratio hours: enough sun to mean something, and below the inverter cap so that
# clipping does not read as a bad roof.
RATIO_MIN_SUN_FRACTION = 0.05
RATIO_MAX_INVERTER_FRACTION = 0.8

PROFILE_COLUMNS = [
    "user_type", "city", "area", "latitude", "longitude", "household_size",
    "sanctioned_load_kw", "base_consumption_kwh", "tariff_rate_inr", "connection_type",
    "tariff_category", "discom", "panel_capacity_kw", "panel_tilt_deg",
    "inverter_capacity_kw", "battery_storage_kwh",
]
SOLAR_COLUMNS = [
    "solar_generation_kwh", "poa_irradiance_w_m2", "panel_temp_c", "dni_w_m2", "dhi_w_m2",
    "solar_irradiance_w_m2", "solar_elevation_deg", "solar_azimuth_deg",
]
READ_COLUMNS = ["user_id", "timestamp", "energy_consumed_kwh"] + PROFILE_COLUMNS + SOLAR_COLUMNS


class UnknownUser(LookupError):
    """Raised for an id that is not in the training fleet."""


@dataclass(frozen=True)
class StoredUser:
    """One fleet member: the model-facing profile plus what the live history needs."""

    profile: lf.UserProfile
    city: str
    area: str
    performance_ratio: float          # actual / clean-physics generation; 0.0 for consumers


# =======================================================================================
# Physics shared by the ratio fit and the live reconstruction
# =======================================================================================
def clean_generation_kwh(capacity_kw, poa, cell_temp_c) -> np.ndarray:
    """Hourly DC output before any per-roof loss -- the builder's chain up to SYSTEM_LOSS."""
    derate = 1 + physics.TEMP_COEFF * (np.asarray(cell_temp_c, dtype=float) - 25)
    return np.asarray(capacity_kw, dtype=float) * (np.asarray(poa, dtype=float) / 1000.0) \
        * derate * physics.SYSTEM_LOSS


# =======================================================================================
# Building the store -- one streaming pass over the training CSV
# =======================================================================================
def _json_safe(value):
    """A plain JSON value. NaN is not valid JSON, and a consumer's NaN panel field means 0."""
    value = value.item() if hasattr(value, "item") else value
    if isinstance(value, float) and np.isnan(value):
        return 0.0
    return value


def _source_signature() -> dict:
    stat = cfg.TRAINING_CSV.stat()
    return {"source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns}


def _orientation_errors(chunk: pd.DataFrame) -> pd.DataFrame:
    """Per-user squared error of each candidate orientation against the stored POA."""
    daylight = chunk[chunk["poa_irradiance_w_m2"] > 0]
    errors = {}
    for name, panel_azimuth in physics.ORIENTATION_AZIMUTH.items():
        poa = physics.plane_of_array(
            daylight["dni_w_m2"].to_numpy(), daylight["dhi_w_m2"].to_numpy(),
            daylight["solar_irradiance_w_m2"].to_numpy(),
            daylight["solar_elevation_deg"].to_numpy(), daylight["solar_azimuth_deg"].to_numpy(),
            daylight["panel_tilt_deg"].to_numpy(), panel_azimuth)
        errors[name] = (poa - daylight["poa_irradiance_w_m2"].to_numpy()) ** 2
    return pd.DataFrame(errors, index=daylight.index).groupby(daylight["user_id"]).sum()


def _ratio_sums(chunk: pd.DataFrame) -> pd.DataFrame:
    """Per-user (actual, clean) generation sums over the unclipped, sunlit hours."""
    capacity = chunk["panel_capacity_kw"].to_numpy()
    inverter = chunk["inverter_capacity_kw"].to_numpy()
    clean = clean_generation_kwh(capacity, chunk["poa_irradiance_w_m2"],
                                 chunk["panel_temp_c"])
    usable = (clean > RATIO_MIN_SUN_FRACTION * capacity) & (
        (inverter <= 0) | (clean < RATIO_MAX_INVERTER_FRACTION * inverter))
    frame = pd.DataFrame({"actual": chunk["solar_generation_kwh"].to_numpy()[usable],
                          "clean": clean[usable]})
    return frame.groupby(chunk["user_id"].to_numpy()[usable]).sum()


def build_store() -> None:
    """Stream the training CSV once and write the profile JSON and consumption matrix."""
    if not cfg.TRAINING_CSV.exists():
        raise FileNotFoundError(
            f"no user store and no training CSV at {cfg.TRAINING_CSV} to build one from")

    logger.info(f"building the user store from {cfg.TRAINING_CSV.name} "
                f"({cfg.TRAINING_CSV.stat().st_size / 1e9:.1f} GB) -- one-time, ~1-2 min")
    consumption, profiles, orient, ratio = [], {}, [], []
    for chunk in pd.read_csv(cfg.TRAINING_CSV, usecols=READ_COLUMNS, parse_dates=["timestamp"],
                             chunksize=CHUNK_ROWS, low_memory=False):
        consumption.append(chunk[["user_id", "timestamp", "energy_consumed_kwh"]]
                           .astype({"energy_consumed_kwh": np.float32}))
        for user_id, row in chunk.drop_duplicates("user_id", keep="last") \
                                 .set_index("user_id")[PROFILE_COLUMNS].iterrows():
            profiles[user_id] = row.to_dict()

        prosumers = chunk[chunk["user_type"] == "PROSUMER"]
        if not prosumers.empty:
            orient.append(_orientation_errors(prosumers))
            ratio.append(_ratio_sums(prosumers))

    readings = pd.concat(consumption, ignore_index=True)
    matrix = readings.pivot(index="timestamp", columns="user_id", values="energy_consumed_kwh")
    if matrix.isna().any().any() or not matrix.index.to_series().diff().iloc[1:].eq(
            pd.Timedelta(hours=1)).all():
        raise ValueError("training CSV users do not share one gap-free hourly calendar; "
                         "the consumption store assumes they do")

    orientation = pd.concat(orient).groupby(level=0).sum().idxmin(axis=1) if orient else {}
    sums = pd.concat(ratio).groupby(level=0).sum() if ratio else pd.DataFrame()
    users = {}
    for user_id, row in profiles.items():
        is_prosumer = str(row["user_type"]).upper() == "PROSUMER"
        clean = float(sums.loc[user_id, "clean"]) if user_id in sums.index else 0.0
        users[user_id] = {
            **{k: _json_safe(v) for k, v in row.items()},
            "panel_orientation": str(orientation[user_id]) if is_prosumer else "South",
            "performance_ratio": round(float(sums.loc[user_id, "actual"]) / clean, 4)
                                 if is_prosumer and clean > 0 else 0.0,
        }

    cfg.USER_STORE_DIR.mkdir(parents=True, exist_ok=True)
    user_ids = np.array(matrix.columns, dtype=str)
    np.savez_compressed(cfg.USER_CONSUMPTION_NPZ, user_ids=user_ids,
                        consumption=matrix.to_numpy(dtype=np.float32),
                        start=str(matrix.index[0]))
    meta = {"version": STORE_VERSION, **_source_signature(),
            "start": str(matrix.index[0]), "end": str(matrix.index[-1])}
    cfg.USER_PROFILES_JSON.write_text(json.dumps({"meta": meta, "users": users}, indent=1),
                                      encoding="utf-8")
    logger.info(f"user store written: {len(users)} users, {len(matrix):,} h "
                f"({meta['start']} .. {meta['end']}) -> {cfg.USER_STORE_DIR}")


def _store_is_current() -> bool:
    if not (cfg.USER_PROFILES_JSON.exists() and cfg.USER_CONSUMPTION_NPZ.exists()):
        return False
    meta = json.loads(cfg.USER_PROFILES_JSON.read_text(encoding="utf-8"))["meta"]
    if meta.get("version") != STORE_VERSION:
        return False
    if not cfg.TRAINING_CSV.exists():
        # A store copied to a machine without the 2.5 GB CSV is still the right store.
        return True
    return all(meta.get(k) == v for k, v in _source_signature().items())


def _ensure_store() -> dict:
    if not _store_is_current():
        build_store()
    return json.loads(cfg.USER_PROFILES_JSON.read_text(encoding="utf-8"))


# =======================================================================================
# Lookup
# =======================================================================================
def load_user(user_id: str) -> StoredUser:
    """Resolve a fleet id to its profile, location and performance ratio."""
    users = _ensure_store()["users"]
    if user_id not in users:
        sample = ", ".join(sorted(users)[:6])
        raise UnknownUser(f"user {user_id!r} is not in the training fleet "
                          f"({len(users)} users, e.g. {sample})")

    record = users[user_id]
    profile = lf.UserProfile.from_mapping({**record, "user_id": user_id})
    return StoredUser(profile=profile, city=str(record["city"]), area=str(record["area"]),
                      performance_ratio=float(record["performance_ratio"]))


def aligned_consumption(user_id: str, span: pd.DatetimeIndex) -> np.ndarray:
    """The user's own load for ``span``, read from the same weekday-aligned calendar weeks.

    Shifts back by whole 52-week blocks until the span sits inside the stored history, so a
    forecast made in October is fed October load on matching weekdays.
    """
    with np.load(cfg.USER_CONSUMPTION_NPZ) as store:
        column = int(np.flatnonzero(store["user_ids"] == user_id)[0])
        series = store["consumption"][:, column]
        stored_start = pd.Timestamp(str(store["start"]))
    stored_end = stored_start + pd.Timedelta(hours=len(series) - 1)

    offset = ALIGN_STEP
    while span[-1] - offset > stored_end:
        offset += ALIGN_STEP
    if span[0] - offset < stored_start:
        raise lf.InsufficientHistory(
            f"no stored calendar window covers {span[0]}..{span[-1]} for {user_id}")

    first = int((span[0] - offset - stored_start) / pd.Timedelta(hours=1))
    return series[first: first + len(span)].astype(float)


def live_readings(user: StoredUser, past_weather: pd.DataFrame) -> pd.DataFrame:
    """A gap-free meter history for the hours in ``past_weather`` (oldest first).

    Generation follows the weather that actually happened, at this roof's performance ratio;
    consumption is the user's own season-aligned load.
    """
    profile = user.profile
    frame = past_weather.sort_values("timestamp").reset_index(drop=True)
    span = pd.DatetimeIndex(frame["timestamp"])

    if profile.is_prosumer:
        solar = lf.attach_solar(frame.copy(), profile)
        generation = clean_generation_kwh(profile.panel_capacity_kw,
                                          solar["poa_irradiance_w_m2"],
                                          solar["panel_temp_c"]) * user.performance_ratio
        if profile.inverter_capacity_kw > 0:
            generation = np.minimum(generation, profile.inverter_capacity_kw)
        generation = np.maximum(generation, 0.0)
    else:
        generation = np.zeros(len(span))

    return pd.DataFrame({
        "timestamp": span,
        "energy_consumed_kwh": aligned_consumption(profile.user_id, span),
        "solar_generation_kwh": generation,
    })


def describe(user: StoredUser) -> dict:
    """Profile summary for logs -- the id, where it is, and what is on the roof."""
    return {"user_id": user.profile.user_id, "city": user.city, "area": user.area,
            **{k: v for k, v in asdict(user.profile).items()
               if k in ("user_type", "latitude", "longitude", "panel_capacity_kw",
                        "panel_orientation")},
            "performance_ratio": user.performance_ratio}
