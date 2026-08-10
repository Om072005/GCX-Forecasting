"""Rebuild the weather-derived features the way the **Google** provider would supply them.

The question this answers: the models were trained on ERA5 irradiance (GHI, DNI, DHI measured
and archived). The Google Weather API returns **no irradiance at all** -- only cloud cover -- so
``weather.GoogleWeatherProvider._add_irradiance`` reconstructs it from clear-sky physics
attenuated by cloud fraction (Kasten-Czeplak) and split with Erbs. That reconstruction is an
approximation, and an approximation on an input feature costs accuracy on the output.

Rather than assert the cost is small, this module measures it. It takes the training frame and
overwrites every column a Google-sourced pipeline would compute differently, using the *same*
functions the live provider uses, then evaluation re-scores the unchanged targets against the
degraded inputs. The gap between the two runs is what switching provider actually costs.

**Targets are never touched.** Real generation is what it was; only the model's view of the
weather degrades. That is the whole point of the experiment.

What changes, and why
---------------------
============================  =========================================================
``solar_irradiance_w_m2``     Google reports none; reconstructed from cloud cover
``dni_w_m2`` ``dhi_w_m2``     Google reports none; Erbs split of the reconstructed GHI
``clearness_index``           Derived from the reconstructed GHI
``poa_irradiance_w_m2``       Transposition of the reconstructed DNI/DHI/GHI
``panel_temp_c``              NOCT model driven by the reconstructed POA
``uv_index``                  Tied to broadband GHI, so it moves with the reconstruction
``fcst_ghi_mean_*``           Forward means of the reconstructed GHI
``fcst_clearness_mean_*``     Forward means of the reconstructed clearness
============================  =========================================================

What does **not** change: temperature, humidity, cloud cover, pressure, wind, dew point,
precipitation, and the ``fcst_cloud_*`` / ``fcst_temp_*`` aggregates -- Google reports all of
those directly, and they are the fields it is genuinely good at. Nor do the meter-derived
history, energy-flow, calendar, site or location features, none of which come from a weather
provider at all.

Not simulated
-------------
``precip_probability_pct``, ``thunderstorm_probability_pct`` and ``visibility_km`` were
*derived* when the training data was built (ERA5 does not carry them) and would arrive as
genuine Google values in production. There is no ground truth to substitute here, so they are
left alone and the measured gap excludes them. They are weak features relative to irradiance,
but the exclusion is a real caveat, not a rounding error.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import physics
from .feature_math import FORECAST_LEAD_HOURS

logger = logging.getLogger(__name__)

# Columns this module overwrites. Kept explicit so a reader can see the blast radius, and so a
# future feature rename fails loudly here instead of silently simulating nothing.
REBUILT_COLUMNS = [
    "solar_irradiance_w_m2", "dni_w_m2", "dhi_w_m2", "clearness_index",
    "poa_irradiance_w_m2", "panel_temp_c", "uv_index",
    *[f"fcst_{name}_mean_{hours}h"
      for name in ("ghi", "clearness") for hours in FORECAST_LEAD_HOURS],
]

# Below this the direct beam carries no usable information about the angle of incidence, so the
# recovery below would divide noise by noise.
MIN_DNI_FOR_AOI = 5.0


def _recover_cos_aoi(frame: pd.DataFrame, tilt: np.ndarray) -> np.ndarray:
    """Recover each row's cosine of the angle of incidence from the stored POA.

    ``plane_of_array`` needs the panel azimuth, and the training builder drew panel orientation
    from a seeded RNG without persisting it to the CSV. But POA is a linear combination whose
    only unknown is ``cos_aoi``: the two sky/ground terms depend on tilt, which *is* stored. So
    invert the stored row for ``cos_aoi``, then recombine it with the reconstructed irradiance.
    Algebraically identical to knowing the orientation, and it cannot drift from it.
    """
    cos_tilt = np.cos(np.radians(tilt))
    diffuse = (frame["dhi_w_m2"].to_numpy(np.float64) * (1 + cos_tilt) / 2
               + frame["solar_irradiance_w_m2"].to_numpy(np.float64)
               * physics.GROUND_ALBEDO * (1 - cos_tilt) / 2)

    dni = frame["dni_w_m2"].to_numpy(np.float64)
    poa = frame["poa_irradiance_w_m2"].to_numpy(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_aoi = np.where(dni > MIN_DNI_FOR_AOI, (poa - diffuse) / np.maximum(dni, 1e-9), 0.0)
    return np.clip(np.nan_to_num(cos_aoi), 0.0, 1.0)


def apply_google_weather(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with weather features as the Google path would build them.

    Operates on the whole frame before any split selection, because the forward-looking forecast
    aggregates roll across split boundaries exactly as they did when the dataset was built.
    """
    missing = [c for c in REBUILT_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(f"cannot simulate the Google provider: frame lacks {missing}")

    frame = frame.copy()
    elevation = frame["solar_elevation_deg"].to_numpy(np.float64)
    clear_sky = frame["clear_sky_ghi_w_m2"].to_numpy(np.float64)
    tilt = np.nan_to_num(frame["panel_tilt_deg"].to_numpy(np.float64))
    is_prosumer = (frame["user_type"].to_numpy() == "PROSUMER")
    cos_aoi = _recover_cos_aoi(frame, tilt)

    # --- what Google actually gives us: cloud cover, and physics for the rest ---------------
    ghi = physics.ghi_from_cloud_cover(clear_sky, frame["cloud_cover_pct"].to_numpy(np.float64))
    dni, dhi = physics.erbs_decomposition(ghi, clear_sky, elevation)
    clearness = physics.clearness_index(ghi, clear_sky)

    cos_tilt = np.cos(np.radians(tilt))
    poa = np.where(
        elevation > 0,
        np.maximum(dni * cos_aoi + dhi * (1 + cos_tilt) / 2
                   + ghi * physics.GROUND_ALBEDO * (1 - cos_tilt) / 2, 0.0),
        0.0)
    # A household with no panels has no plane of array and its "panel" temperature is just the
    # air temperature -- the same convention the training builder used. Zero would be a lie.
    poa = np.where(is_prosumer, poa, 0.0)
    ambient = frame["temperature_c"].to_numpy(np.float64)
    panel_temp = np.where(
        is_prosumer,
        physics.cell_temperature(ambient, poa, frame["wind_speed_kmh"].to_numpy(np.float64)),
        ambient)

    frame["solar_irradiance_w_m2"] = ghi.astype(np.float32)
    frame["dni_w_m2"] = dni.astype(np.float32)
    frame["dhi_w_m2"] = dhi.astype(np.float32)
    frame["clearness_index"] = clearness.astype(np.float32)
    frame["poa_irradiance_w_m2"] = poa.astype(np.float32)
    frame["panel_temp_c"] = panel_temp.astype(np.float32)
    frame["uv_index"] = np.clip(ghi / 92.0, 0, 13).astype(np.float32)

    # --- forecast aggregates, recomputed from the reconstructed series ----------------------
    # Same formula as feature_math.add_forecast_features, and the NaN tail it produces is the
    # same tail: the last 24/168 rows per user have no complete forward window and windows
    # anchored there are dropped, never zero-filled.
    for name, source in (("ghi", "solar_irradiance_w_m2"), ("clearness", "clearness_index")):
        grouped = frame.groupby("user_id")[source]
        for hours in FORECAST_LEAD_HOURS:
            frame[f"fcst_{name}_mean_{hours}h"] = grouped.transform(
                lambda s, h=hours: s.shift(-1).rolling(h, min_periods=h).mean().shift(-(h - 1))
            ).astype(np.float32)

    logger.info(f"google-provider simulation: rebuilt {len(REBUILT_COLUMNS)} weather features "
                f"from cloud cover; mean reconstructed GHI {ghi[elevation > 0].mean():.1f} W/m2")
    return frame


def reconstruction_error(original: pd.DataFrame, simulated: pd.DataFrame) -> dict:
    """How far the reconstructed weather features sit from the archive ones.

    Reported alongside the accuracy numbers so a reader can see *why* the model degrades: the
    input error is the cause, the output error is the effect.
    """
    daylight = original["solar_elevation_deg"].to_numpy() > 0
    summary = {}
    for column in REBUILT_COLUMNS:
        a = original[column].to_numpy(np.float64)
        b = simulated[column].to_numpy(np.float64)
        finite = np.isfinite(a) & np.isfinite(b)
        # Irradiance is exactly zero at night under both sources, and averaging those in would
        # halve every error figure while telling you nothing about the daytime reconstruction.
        rows = finite & daylight if column.startswith(("solar_irr", "dni", "dhi", "poa", "uv")) \
            else finite
        if not rows.any():
            continue
        total = np.abs(a[rows]).sum()
        summary[column] = {
            "archive_mean": round(float(a[rows].mean()), 3),
            "google_mean": round(float(b[rows].mean()), 3),
            "mae": round(float(np.abs(b[rows] - a[rows]).mean()), 3),
            "wape_pct": round(float(np.abs(b[rows] - a[rows]).sum() / total * 100), 2)
            if total > 0 else None,
        }
    return summary
