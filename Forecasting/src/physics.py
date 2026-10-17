"""Solar geometry and irradiance physics -- the single source of truth.

Both the training-data builder (``tools/build_training_dataset.py``) and the live serving path
(``src/live_features.py``) import from here. That is deliberate: if the two computed solar
position or plane-of-array transposition even slightly differently, predictions would be
silently wrong with no crash to warn anybody. v1 learned this lesson about feature *order*
(see ``LSTM-Test-Build/CLAUDE.md`` section 6); the same argument applies to feature *values*.

Everything here is a pure function of timestamp and location, which is what makes forecasting
possible past the end of any weather forecast: solar geometry for 2027 is exactly computable
today, so the 720-hour month horizon degrades to clear-sky climatology rather than becoming
impossible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Module-level physics constants, shared by the builder and the serving path.
NOCT_C = 45.0                 # nominal operating cell temperature
TEMP_COEFF = -0.004           # power temperature coefficient, per degree C above 25
SYSTEM_LOSS = 0.90            # inverter x wiring x mismatch x LID; see the builder's note
GROUND_ALBEDO = 0.20

ORIENTATION_AZIMUTH = {"South": 180.0, "South-West": 225.0, "South-East": 135.0}

WMO_CONDITION = {
    0: "Clear", 1: "Mainly Clear", 2: "Partly Cloudy", 3: "Overcast",
    45: "Fog", 48: "Fog", 51: "Light Drizzle", 53: "Drizzle", 55: "Heavy Drizzle",
    61: "Light Rain", 63: "Rain", 65: "Heavy Rain", 80: "Rain Showers",
    81: "Rain Showers", 82: "Violent Rain Showers", 95: "Thunderstorm",
    96: "Thunderstorm with Hail", 99: "Thunderstorm with Hail",
}

# India Standard Time is UTC+5:30, i.e. the 82.5 degrees East standard meridian. The hour-angle
# calculation below is written for local clock time on that meridian.
IST_STANDARD_MERIDIAN = 82.5


def solar_position(ts: pd.Series, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Solar elevation and azimuth in degrees, for local (IST) timestamps.

    NOAA's equation-of-time and declination series. Hours are taken at mid-point (``+ 0.5``)
    because each row represents an hour's accumulated energy, not an instant.
    """
    doy = ts.dt.dayofyear.to_numpy()
    hour = ts.dt.hour.to_numpy() + 0.5
    gamma = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)

    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))

    hour_angle = np.radians((hour * 60 + eqtime + 4 * (lon - IST_STANDARD_MERIDIAN)) / 4 - 180)
    lat_r = np.radians(lat)
    cos_z = np.clip(np.sin(lat_r) * np.sin(decl)
                    + np.cos(lat_r) * np.cos(decl) * np.cos(hour_angle), -1, 1)
    zenith = np.arccos(cos_z)
    elevation = 90 - np.degrees(zenith)

    sin_az = -np.sin(hour_angle) * np.cos(decl) / np.maximum(np.sin(zenith), 1e-6)
    cos_az = ((np.sin(decl) - np.sin(lat_r) * cos_z)
              / np.maximum(np.cos(lat_r) * np.sin(zenith), 1e-6))
    azimuth = np.degrees(np.arctan2(sin_az, np.clip(cos_az, -1, 1))) % 360
    return elevation, azimuth


def clear_sky_ghi(elevation: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky GHI -- the ceiling that weather can only subtract from.

    Exactly computable for any future timestamp, which is what lets the month horizon fall back
    to climatology instead of becoming impossible when the weather forecast runs out.
    """
    cos_z = np.sin(np.radians(np.maximum(elevation, 0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ghi = 1098.0 * cos_z * np.exp(-0.059 / np.maximum(cos_z, 1e-6))
    return np.where(elevation > 0, np.nan_to_num(ghi), 0.0)


def plane_of_array(dni, dhi, ghi, elevation, azimuth, tilt, panel_azimuth):
    """Transpose horizontal irradiance onto a tilted panel (isotropic sky + ground albedo)."""
    zenith = np.radians(90 - elevation)
    tilt_r, panel_r = np.radians(tilt), np.radians(panel_azimuth)
    cos_aoi = np.maximum(np.cos(zenith) * np.cos(tilt_r)
                         + np.sin(zenith) * np.sin(tilt_r)
                         * np.cos(np.radians(azimuth) - panel_r), 0.0)
    poa = dni * cos_aoi + dhi * (1 + np.cos(tilt_r)) / 2 \
        + ghi * GROUND_ALBEDO * (1 - np.cos(tilt_r)) / 2
    return np.where(elevation > 0, np.maximum(poa, 0.0), 0.0)


def clearness_index(ghi: np.ndarray, clear_sky: np.ndarray) -> np.ndarray:
    """GHI as a fraction of its clear-sky ceiling. Zero when the sun is effectively down."""
    return np.where(clear_sky > 20, np.clip(ghi / np.maximum(clear_sky, 1), 0, 1.1), 0.0)


# =======================================================================================
# Irradiance from cloud cover -- only needed for weather providers that omit irradiance
# =======================================================================================
# Cloud attenuation coefficients for ghi_from_cloud_cover, fitted on the 258,113 unique daylight
# weather rows of the *train* split only (tools/fit_cloud_attenuation.py). The textbook
# Kasten-Czeplak values (0.75, 3.4) barely attenuate until cloud cover is heavy, and the monsoon
# spends months in the middle of the range, so they run biased high over Mumbai.
#
# GHI MAE against the archive, by split:  train 120.3 -> 107.3   test 125.0 -> 108.3
#                                         validation 106.2 -> 108.3  (slightly worse)
# So this is a real but partial improvement, not a solved problem. The residual bias flips sign
# across splits (+1.5 train, +83 validation, -21 test), which says the true curve is seasonal and
# no single global pair fits all of it. A season- or elevation-dependent curve is the next step
# *if* an irradiance-less provider has to be used at all. Do not tune these against validation or
# test -- the fit above is deliberately train-only.
#
# Serving-side only. The training dataset carries measured ERA5 irradiance and never touches
# this function, so recalibrating it cannot invalidate a checkpoint.
CLOUD_ATTENUATION_A = 0.59
CLOUD_ATTENUATION_B = 0.70


def ghi_from_cloud_cover(clear_sky: np.ndarray, cloud_cover_pct: np.ndarray) -> np.ndarray:
    """Attenuate clear-sky GHI by cloud fraction (Kasten-Czeplak form, locally fitted).

    Needed because the Google Weather API returns cloud cover but **no irradiance**, while
    three model features (``solar_irradiance_w_m2``, ``dni_w_m2``, ``dhi_w_m2``) require it.

    This is the weakest link in the whole serving path, and it is weak by nature rather than by
    implementation: cloud cover percentage does not determine irradiance. Even fitted, GHI lands
    ~30% WAPE off the archive values the models trained on, which costs the day production head
    most of its skill. ``src/evaluate.py --weather-source google`` measures the damage end to
    end. Open-Meteo returns irradiance directly and needs none of this -- prefer it.
    """
    fraction = np.clip(np.asarray(cloud_cover_pct, dtype=float) / 100.0, 0.0, 1.0)
    return np.maximum(
        clear_sky * (1.0 - CLOUD_ATTENUATION_A * fraction ** CLOUD_ATTENUATION_B), 0.0)


def erbs_decomposition(ghi: np.ndarray, clear_sky: np.ndarray, elevation: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Split GHI into (DNI, DHI) via the Erbs diffuse-fraction correlation.

    Companion to :func:`ghi_from_cloud_cover` for irradiance-less providers. The diffuse
    fraction is a piecewise function of the clearness index; DNI then follows from the direct
    component divided by the cosine of the zenith angle.
    """
    kt = np.clip(clearness_index(ghi, clear_sky), 0.0, 1.0)
    diffuse_fraction = np.where(
        kt <= 0.22,
        1.0 - 0.09 * kt,
        np.where(kt <= 0.80,
                 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4,
                 0.165),
    )
    dhi = ghi * diffuse_fraction
    sin_elevation = np.sin(np.radians(np.maximum(elevation, 0.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        dni = np.where(sin_elevation > 0.02, (ghi - dhi) / sin_elevation, 0.0)
    return np.clip(np.nan_to_num(dni), 0.0, 1100.0), np.nan_to_num(dhi)


def cell_temperature(ambient_c: np.ndarray, poa: np.ndarray, wind_kmh: np.ndarray) -> np.ndarray:
    """NOCT cell temperature with a linear wind-cooling term."""
    return ambient_c + (NOCT_C - 20) / 800 * poa - 2.0 * np.asarray(wind_kmh, dtype=float) / 3.6


# =======================================================================================
# Monthly irradiance calibration -- SHARED by the training builder and the serving path
# =======================================================================================
# Raw ERA5 (and the Open-Meteo forecast models built on the same reanalysis family) runs
# substantially too sunny through the Indian monsoon -- roughly 50-90% high in June-September.
# `tools/build_training_dataset.py` has always scaled GHI/DNI/DHI by the factors below before
# writing the training CSV, calibrated onto published Maharashtra monthly rooftop yields. That
# is why the dataset lands at 1,422 kWh/kWp/yr, inside the real 1,400-1,600 band.
#
# THE BUG THIS FIXES (found 2026-08-18, see CHANGELOG.md):
# The builder applied these factors; `src/weather.py` did not. Every live forecast therefore fed
# irradiance ~1.8x brighter than the training distribution in August, and irradiance is the
# single strongest driver of the production head. Measured, same coordinate/month/year/provider:
#
#     raw ERA5 archive, Pune, Aug 2024        387.4 W/m2 daylight mean GHI
#     training CSV, same coord and month      215.8 W/m2
#     ratio                                     1.80x     (1 / 0.55 = 1.82x, as predicted)
#
# The constant now lives here, next to the other physics shared by both paths, for exactly the
# reason `physics.py` exists at all: a value applied on one side of the pipeline and not the
# other produces confident wrong numbers and no error.
#
# REGENERATED 2026-08-25 for the Pune/Nashik district rebuild.
# The single Maharashtra-wide vector that lived here was fitted on a Mumbai-dominated fleet and
# then applied to every city. Measured consequence: Mumbai and Nagpur came out at 1,412 and
# 1,413 kWh/kWp/yr -- identical to 1 kWh -- when coastal Konkan and inland Vidarbha genuinely
# differ by ~10%, and the whole monsoon ran 12-22% below published yields inland. The old note
# below already said to regenerate these for "a wider geography"; this is that regeneration.
#
# Factors are now per climate region and were FITTED, not guessed: the project's own PV chain
# (plane_of_array -> cell_temperature -> TEMP_COEFF -> SYSTEM_LOSS) was run on raw ERA5 for a
# representative zone per region over the dataset's own 2023-2024 span, and the monthly scale
# solved so a reference 1 kWp array lands on the region's target yield profile. Converged to
# under 0.1% monthly error. See tools/fit_region_calibration.py to refit.
#
# The gradient the old vector could not express: the Western Ghats crest needs August scaled to
# 0.58 while the Baramati rain shadow needs 0.82 -- a 41% difference inside one district.
# Targets are for a REFERENCE array; the fleet lands ~15% below once system_quality,
# soiling, shading, outages and degradation apply, which is where real fleets sit.
REGION_IRRADIANCE_CALIBRATION: dict[str, dict[int, float]] = {
    "konkan": {                                     # coastal Mumbai, heaviest coastal monsoon
        1: 0.95, 2: 0.94, 3: 0.98, 4: 0.97, 5: 1.00, 6: 0.86,
        7: 1.02, 8: 0.69, 9: 0.94, 10: 0.94, 11: 0.92, 12: 0.99,
    },
    "ghat": {                                       # Western Ghats crest -- lowest yield
        1: 0.91, 2: 0.91, 3: 0.98, 4: 0.99, 5: 0.96, 6: 0.70,
        7: 0.82, 8: 0.58, 9: 0.80, 10: 0.91, 11: 0.87, 12: 0.94,
    },
    "desh": {                                       # inland plateau: Pune city, PCMC, Nashik
        1: 0.96, 2: 0.95, 3: 1.03, 4: 1.09, 5: 1.06, 6: 0.90,
        7: 0.95, 8: 0.73, 9: 0.97, 10: 1.01, 11: 0.91, 12: 0.99,
    },
    "rain_shadow": {                                # Baramati / Malegaon -- highest yield
        1: 0.97, 2: 0.97, 3: 1.04, 4: 1.11, 5: 1.07, 6: 0.99,
        7: 1.09, 8: 0.82, 9: 0.99, 10: 1.02, 11: 0.96, 12: 1.01,
    },
    "vidarbha": {                                   # Nagpur
        1: 0.98, 2: 1.02, 3: 1.12, 4: 1.19, 5: 1.15, 6: 1.04,
        7: 0.98, 8: 0.87, 9: 1.10, 10: 0.96, 11: 0.97, 12: 1.02,
    },
}

# Region anchors: one entry per ERA5 fetch zone, so a coordinate resolves to a region the same
# way in the builder and in the serving path. Nearest anchor by plain euclidean degrees, which
# is ample at this scale -- the nearest two anchors are ~11 km apart and share a region.
CLIMATE_REGION_ANCHORS: tuple[tuple[float, float, str], ...] = (
    (18.9400, 72.8250, "konkan"), (19.0200, 72.8450, "konkan"),
    (19.0900, 72.8450, "konkan"), (19.2000, 72.8520, "konkan"),
    (19.1000, 72.9100, "konkan"), (19.0200, 72.9250, "konkan"),
    (18.5204, 73.8567, "desh"), (18.5200, 73.7900, "desh"),
    (18.5400, 73.9250, "desh"), (18.4600, 73.8700, "desh"),
    (18.6250, 73.8050, "desh"), (18.6950, 73.8400, "desh"),
    (18.6050, 73.7450, "desh"), (19.0200, 73.9000, "desh"),
    (18.2500, 73.9400, "desh"), (19.9975, 73.7898, "desh"),
    (19.8460, 74.0000, "desh"), (20.4300, 74.0200, "desh"),
    (18.7450, 73.5600, "ghat"), (19.8000, 73.5600, "ghat"),
    (18.8280, 74.3760, "rain_shadow"), (18.2000, 74.7000, "rain_shadow"),
    (20.1500, 74.3000, "rain_shadow"), (20.5540, 74.5250, "rain_shadow"),
    (21.1458, 79.0882, "vidarbha"), (21.0900, 78.9000, "vidarbha"),
    (21.2000, 79.2500, "vidarbha"),
)


def region_for(lat: float, lon: float) -> str:
    """Climate region for a coordinate: the nearest anchor above.

    Used by BOTH the training builder and the serving path. A user's forecast must be calibrated
    with the same factors their training rows were, and coordinates are the only thing both sides
    reliably share -- ``city`` is a free-text field a caller can get wrong.
    """
    return min(CLIMATE_REGION_ANCHORS,
               key=lambda a: (a[0] - lat) ** 2 + (a[1] - lon) ** 2)[2]

# The columns the factors apply to, under both the raw Open-Meteo names (builder) and the
# training-feature names (serving). Kept explicit so a rename fails loudly rather than silently
# calibrating nothing.
IRRADIANCE_COLUMNS_RAW = ("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation")
IRRADIANCE_COLUMNS_FEATURE = ("solar_irradiance_w_m2", "dni_w_m2", "dhi_w_m2")


def apply_irradiance_calibration(frame: pd.DataFrame, columns: tuple[str, ...],
                                 region: str | None = None,
                                 lat: float | None = None, lon: float | None = None,
                                 timestamp_column: str = "timestamp") -> pd.DataFrame:
    """Scale irradiance columns by the month's calibration factor, in place on a copy.

    Give either ``region`` or a ``lat``/``lon`` pair. Neither is optional: defaulting to some
    region would silently recreate the train/serve calibration mismatch this module exists to
    prevent, so a caller that supplies no location fails loudly instead.

    Applied to the whole span rather than only the forward hours: the training data was
    calibrated on every row, so the window's past hours must be too or the model sees a
    discontinuity halfway through its own input.
    """
    if region is None:
        if lat is None or lon is None:
            raise ValueError("apply_irradiance_calibration needs region= or lat=/lon=; "
                             "calibrating without a location is how training and serving drift")
        region = region_for(lat, lon)
    if region not in REGION_IRRADIANCE_CALIBRATION:
        raise ValueError(f"unknown climate region {region!r}; "
                         f"expected one of {sorted(REGION_IRRADIANCE_CALIBRATION)}")

    factor = frame[timestamp_column].dt.month.map(
        REGION_IRRADIANCE_CALIBRATION[region]).to_numpy()
    for column in columns:
        if column in frame.columns:
            frame[column] = (pd.to_numeric(frame[column], errors="coerce") * factor).clip(lower=0)
    return frame
