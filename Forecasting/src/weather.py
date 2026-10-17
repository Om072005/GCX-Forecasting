"""Live weather providers, emitting exactly the column names the model was trained on.

Two providers, because they have genuinely different capabilities:

``open-meteo`` (default)
    Returns measured/forecast **irradiance** (GHI, DNI, DHI) natively, and serves past and
    future hours from one endpoint. It is also the source the training dataset was built from
    (ERA5 archive, same variable names), so it is the highest-parity option available.

``google``
    Matches ``config.WEATHER_API`` field-for-field by name, but has two hard limits that the
    serving path has to work around:

    1. **No irradiance.** Google returns cloud cover and nothing else optical, while three
       model features need GHI/DNI/DHI. They are reconstructed here from clear-sky physics and
       cloud cover (:func:`physics.ghi_from_cloud_cover` + Erbs). That is a real approximation,
       not a like-for-like substitute, and ``src/provider_parity.py`` measures what it costs.
    2. **24 hours of history.** The model window needs up to 336 past hours of weather, so this
       provider *cannot* fill a window on its own and raises rather than padding.

``google-hybrid`` -- use this one if Google must be the forecast source
    Past hours from an archive (Open-Meteo, or your own stored observations) and forward hours
    from Google. Splitting the span is not a workaround, it is the only arrangement that covers
    it: neither provider can answer the whole request.

All three return one row per hour, indexed by local (Asia/Kolkata) timestamps, carrying every
column in ``config.WEATHER_API`` plus the three raw irradiance columns.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg, physics

logger = logging.getLogger(__name__)

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GOOGLE_FORECAST_URL = "https://weather.googleapis.com/v1/forecast/hours:lookup"

TIMEZONE = "Asia/Kolkata"
REQUEST_TIMEOUT_S = 60
MAX_ATTEMPTS = 3

# Open-Meteo variable names -- identical to the set the training dataset was built from.
HOURLY_VARS = [
    "shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
    "temperature_2m", "apparent_temperature", "relative_humidity_2m", "dew_point_2m",
    "cloud_cover", "surface_pressure", "precipitation",
    "wind_speed_10m", "wind_gusts_10m", "wind_direction_10m", "weather_code",
]

# Google's hourly forecast caps out here, and its history endpoint at 24 hours.
GOOGLE_MAX_FORECAST_HOURS = 240
GOOGLE_MAX_HISTORY_HOURS = 24
# hours:lookup returns at most 24 entries per page regardless of what `hours` asks for, so a
# 168 h forecast is seven paged requests, not one. Asking for more in `pageSize` does not error
# -- it silently returns 24 -- which is how a partially-filled forecast could reach the model.
GOOGLE_PAGE_SIZE = 24
GOOGLE_MAX_PAGES = 12

RAW_IRRADIANCE_COLUMNS = ["solar_irradiance_w_m2", "dni_w_m2", "dhi_w_m2"]


# Off-repo location for the Google key, so it can be supplied without ever appearing in source,
# in a shell history, or in a chat transcript. The directory carries a .gitignore of "*" -- if
# this tree is ever put under version control, the key still cannot be committed.
API_KEY_FILE = Path(__file__).resolve().parents[1] / ".secrets" / "google_weather_api_key"
# Notepad appends .txt to any filename saved without an extension, so accept that spelling too
# rather than failing with "no key found" while the key sits right there.
API_KEY_CANDIDATES = (API_KEY_FILE, API_KEY_FILE.with_suffix(".txt"))


class WeatherUnavailable(RuntimeError):
    """Raised when weather cannot be obtained for the requested span."""


def read_api_key() -> str:
    """Google Weather API key from the environment, falling back to :data:`API_KEY_FILE`.

    The environment wins, so a deployment can inject the key without touching the filesystem.
    The file exists for interactive use, where exporting a variable would put the key into shell
    history. Never returns a default and never logs the value.
    """
    from_env = os.environ.get("GOOGLE_WEATHER_API_KEY", "").strip()
    if from_env:
        return from_env
    for path in API_KEY_CANDIDATES:
        if not path.exists():
            continue
        # First non-empty, non-comment line, so a pasted key with a trailing newline just works.
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            candidate = line.strip()
            if candidate and not candidate.startswith("#"):
                return candidate
    return ""


def mask_key(key: str) -> str:
    """A key rendered safe to print in a log or a test report."""
    return f"{key[:4]}...{key[-4:]} ({len(key)} chars)" if len(key) >= 12 else f"<{len(key)} chars>"


def _fetch_json(url: str, label: str) -> dict:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_S) as response:
                return json.loads(response.read())
        except Exception as exc:                                    # noqa: BLE001
            if attempt == MAX_ATTEMPTS:
                raise WeatherUnavailable(f"{label}: {exc}") from exc
            logger.warning(f"{label}: attempt {attempt} failed ({exc}); retrying")
            time.sleep(5 * attempt)
    raise WeatherUnavailable(label)                                 # unreachable


def derive_api_columns(wx: pd.DataFrame, ghi: np.ndarray) -> dict:
    """Recreate the Google Weather API field set from Open-Meteo variables.

    Four of the fourteen are not Open-Meteo/ERA5 quantities and are derived so the column
    exists with sane values: precipitation and thunderstorm probability (from observed
    intensity), UV index (a near-fixed fraction of broadband shortwave under clear sky), and
    visibility (driven by humidity and rain; Mumbai's haze floor sits well under the 10 km
    "clear" default).

    Those four are the known train/serve mismatch when the live provider is Google, which
    reports them as measured or modelled quantities rather than these approximations.
    """
    rain = wx["precipitation"].to_numpy()
    code = wx["weather_code"].to_numpy().astype(int)
    humidity = wx["relative_humidity_2m"].to_numpy()

    visibility = np.clip(10.0 - 0.09 * np.maximum(humidity - 55, 0) - 1.8 * np.minimum(rain, 3),
                         0.4, 10.0)

    return {
        "weather_condition": [physics.WMO_CONDITION.get(c, "Cloudy") for c in code],
        "temperature_c": wx["temperature_2m"].to_numpy(),
        "feels_like_c": wx["apparent_temperature"].to_numpy(),
        "humidity_pct": humidity,
        "cloud_cover_pct": wx["cloud_cover"].to_numpy(),
        "precip_probability_pct": np.clip(100 * (1 - np.exp(-2.5 * rain)), 0, 100),
        "precip_qpf_mm": rain,
        "air_pressure_hpa": wx["surface_pressure"].to_numpy(),
        "wind_speed_kmh": wx["wind_speed_10m"].to_numpy(),
        "wind_gust_kmh": wx["wind_gusts_10m"].to_numpy(),
        "wind_direction_deg": wx["wind_direction_10m"].to_numpy(),
        "visibility_km": visibility,
        "thunderstorm_probability_pct": np.where(
            np.isin(code, [95, 96, 99]), 90.0, np.clip(100 * (1 - np.exp(-0.8 * rain)), 0, 60)),
        "uv_index": np.clip(ghi / 92.0, 0, 13),
        "dew_point_c": wx["dew_point_2m"].to_numpy(),
    }


# =======================================================================================
# Open-Meteo -- default provider, highest training parity
# =======================================================================================
class OpenMeteoProvider:
    """Past and future hours from one endpoint, irradiance included.

    ``calibrate`` applies :data:`physics.REGION_IRRADIANCE_CALIBRATION` to GHI/DNI/DHI, exactly
    as ``tools/build_training_dataset.py`` does when the training CSV is written. The region is
    resolved from the request's own lat/lon via :func:`physics.region_for`, so a Baramati roof
    and a Lonavala roof are calibrated differently -- as they are in training. It defaults to
    on because the models were trained on calibrated irradiance: serving raw values fed the
    production head inputs ~1.8x brighter than anything it saw in training through the monsoon.
    Set it False only to reproduce the pre-2026-08-18 behaviour, or after retraining on
    uncalibrated data. See CHANGELOG.md.
    """

    name = "open-meteo"

    def __init__(self, calibrate: bool = True) -> None:
        self.calibrate = calibrate

    def hourly(self, lat: float, lon: float, start: datetime, end: datetime) -> pd.DataFrame:
        now = pd.Timestamp.now(tz=None).normalize()
        past_days = int(np.clip((now - pd.Timestamp(start).normalize()).days + 1, 1, 92))
        forecast_days = int(np.clip((pd.Timestamp(end).normalize() - now).days + 2, 1, 16))

        query = urllib.parse.urlencode({
            "latitude": lat, "longitude": lon,
            "hourly": ",".join(HOURLY_VARS),
            "past_days": past_days, "forecast_days": forecast_days,
            "timezone": TIMEZONE,
        })
        payload = _fetch_json(f"{OPEN_METEO_FORECAST_URL}?{query}", f"open-meteo {lat},{lon}")

        wx = pd.DataFrame(payload["hourly"])
        wx["timestamp"] = pd.to_datetime(wx.pop("time"))
        numeric = [c for c in wx.columns if c != "timestamp"]
        wx[numeric] = wx[numeric].apply(pd.to_numeric, errors="coerce").interpolate(
            limit_direction="both")

        # Before anything downstream reads irradiance -- derive_api_columns computes uv_index
        # from GHI, and the builder derived it from the *calibrated* GHI. Calibrating here keeps
        # that ordering identical on both sides of the pipeline.
        if self.calibrate:
            wx = physics.apply_irradiance_calibration(wx, physics.IRRADIANCE_COLUMNS_RAW,
                                                      lat=lat, lon=lon)

        ghi = wx["shortwave_radiation"].to_numpy()
        out = pd.DataFrame({"timestamp": wx["timestamp"]})
        for key, values in derive_api_columns(wx, ghi).items():
            out[key] = values
        out["solar_irradiance_w_m2"] = ghi
        out["dni_w_m2"] = wx["direct_normal_irradiance"].to_numpy()
        out["dhi_w_m2"] = wx["diffuse_radiation"].to_numpy()

        return _clip_to_span(out, start, end, self.name)


# =======================================================================================
# Google Weather API -- name-for-name parity, irradiance reconstructed
# =======================================================================================
class GoogleWeatherProvider:
    """Forward hours from Google, with irradiance modelled from cloud cover.

    Requires ``GOOGLE_WEATHER_API_KEY`` in the environment. Never accepts a hardcoded key.
    """

    name = "google"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or read_api_key()
        if not self.api_key:
            raise WeatherUnavailable(
                f"no Google Weather API key found. Set GOOGLE_WEATHER_API_KEY, or write the key "
                f"as the only line of {API_KEY_FILE}. Or use the open-meteo provider, which "
                "needs no key and matches the training data source.")

    def hourly(self, lat: float, lon: float, start: datetime, end: datetime) -> pd.DataFrame:
        now = pd.Timestamp.now().floor("h")
        history_hours = int(max((now - pd.Timestamp(start)).total_seconds() // 3600, 0))
        if history_hours > GOOGLE_MAX_HISTORY_HOURS:
            raise WeatherUnavailable(
                f"Google serves at most {GOOGLE_MAX_HISTORY_HOURS} h of history but "
                f"{history_hours} h were requested. The model window needs up to 336 h of past "
                "weather -- source those hours from open-meteo or your own stored observations "
                "and use Google for the forward hours only.")

        hours = int(min(max((pd.Timestamp(end) - now).total_seconds() // 3600 + 1, 1),
                        GOOGLE_MAX_FORECAST_HOURS))
        entries = self._fetch_all_hours(lat, lon, hours)
        if not entries:
            raise WeatherUnavailable("google returned no forecast hours")
        if len(entries) < hours:
            # Loudly, because a short forecast leaves the fcst_*_168h features NaN and
            # build_matrix would turn those into zeros -- "the next week will be pitch dark".
            logger.warning(f"google returned {len(entries)}/{hours} forecast hours; the 168 h "
                           "aggregates may be incomplete and the window will be rejected")

        frame = pd.DataFrame([_flatten_google_hour(h) for h in entries])
        return _clip_to_span(self._add_irradiance(frame, lat, lon), start, end, self.name)

    def _fetch_all_hours(self, lat: float, lon: float, hours: int) -> list[dict]:
        """Page through ``hours:lookup`` until ``hours`` entries are collected.

        The endpoint caps a page at :data:`GOOGLE_PAGE_SIZE`, so a week-ahead forecast needs
        seven round trips chained by ``nextPageToken``.
        """
        collected: list[dict] = []
        token = None
        for _ in range(GOOGLE_MAX_PAGES):
            params = {"key": self.api_key, "location.latitude": lat, "location.longitude": lon,
                      "hours": hours, "pageSize": GOOGLE_PAGE_SIZE}
            if token:
                params["pageToken"] = token
            payload = _fetch_json(f"{GOOGLE_FORECAST_URL}?{urllib.parse.urlencode(params)}",
                                  f"google {lat},{lon}")
            collected.extend(payload.get("forecastHours", []))
            token = payload.get("nextPageToken")
            if not token or len(collected) >= hours:
                break
        return collected[:hours]

    def _add_irradiance(self, frame: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
        """Reconstruct GHI/DNI/DHI, which Google does not report, from cloud cover.

        **Deliberately NOT month-calibrated**, unlike the Open-Meteo path. ``CLOUD_ATTENUATION_A/B``
        were fitted by ``tools/fit_cloud_attenuation.py`` against ``solar_irradiance_w_m2`` read
        straight out of the training CSV -- i.e. against values that were *already* calibrated. The
        reconstruction therefore targets the calibrated scale by construction, and applying
        :data:`physics.REGION_IRRADIANCE_CALIBRATION` on top would correct twice.

        STALE AFTER 2026-08-25: the calibration became per-region and the training CSV was
        rebuilt, so these coefficients now target the old single-vector scale. Re-run
        ``tools/fit_cloud_attenuation.py`` before trusting the Google provider again.
        """
        elevation, _ = physics.solar_position(frame["timestamp"], lat, lon)
        clear = physics.clear_sky_ghi(elevation)
        ghi = physics.ghi_from_cloud_cover(clear, frame["cloud_cover_pct"].to_numpy())
        dni, dhi = physics.erbs_decomposition(ghi, clear, elevation)

        frame["solar_irradiance_w_m2"] = ghi
        frame["dni_w_m2"] = dni
        frame["dhi_w_m2"] = dhi
        return frame


# =======================================================================================
# Hybrid -- stored/archive weather for the past, Google for the future
# =======================================================================================
class HybridProvider:
    """Past hours from an archive source, forward hours from Google.

    This is the only shape in which Google can actually serve the model. The window needs up to
    336 past hours of weather and Google returns 24; the forecast aggregates need up to 168
    forward hours and the archive has none. Neither provider spans the request alone, so the
    span is split at the current hour and each side is asked for what it can answer.

    Pass ``history_frame`` to use your own stored observations for the past instead of calling
    Open-Meteo -- a DISCOM that already logs weather alongside meter data should, since those are
    the conditions the meter actually saw.
    """

    name = "google-hybrid"

    def __init__(self, history=None, forecast=None,
                 history_frame: pd.DataFrame | None = None) -> None:
        self.history = history or OpenMeteoProvider()
        self.forecast = forecast or GoogleWeatherProvider()
        self.history_frame = history_frame

    def hourly(self, lat: float, lon: float, start: datetime, end: datetime) -> pd.DataFrame:
        cutoff = pd.Timestamp.now().floor("h")
        start, end = pd.Timestamp(start), pd.Timestamp(end)

        if end <= cutoff:
            return self._past(lat, lon, start, end)
        if start > cutoff:
            return self.forecast.hourly(lat, lon, start, end)

        past = self._past(lat, lon, start, cutoff)
        future = self.forecast.hourly(lat, lon, cutoff + pd.Timedelta(hours=1), end)
        logger.info(f"{self.name}: {len(past)} past hours + {len(future)} forecast hours "
                    f"across {start}..{end}")

        # Column sets are identical by construction -- both paths emit config.WEATHER_API plus the
        # three irradiance columns -- so a plain concat aligns. Reindexing to the union would
        # silently tolerate a provider that dropped a field, so require the sets to match.
        if set(past.columns) != set(future.columns):
            raise WeatherUnavailable(
                f"{self.name}: history and forecast column sets differ; "
                f"history-only {sorted(set(past.columns) - set(future.columns))}, "
                f"forecast-only {sorted(set(future.columns) - set(past.columns))}")

        combined = pd.concat([past, future[past.columns]], ignore_index=True)
        return _clip_to_span(combined, start, end, self.name)

    def _past(self, lat: float, lon: float, start: pd.Timestamp,
              end: pd.Timestamp) -> pd.DataFrame:
        if self.history_frame is None:
            return self.history.hourly(lat, lon, start, end)
        return _clip_to_span(self.history_frame.copy(), start, end, f"{self.name} stored history")


def _flatten_google_hour(hour: dict) -> dict:
    """One Google ``forecastHours`` entry -> a row using training column names."""
    def nested(*path, default=0.0):
        node = hour
        for key in path:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node if isinstance(node, (int, float)) else default

    interval = hour.get("interval", {}).get("startTime", "")
    return {
        "timestamp": pd.to_datetime(interval).tz_convert(TIMEZONE).tz_localize(None),
        "temperature_c": nested("temperature", "degrees"),
        "feels_like_c": nested("feelsLikeTemperature", "degrees"),
        "humidity_pct": nested("relativeHumidity"),
        "cloud_cover_pct": nested("cloudCover"),
        "precip_probability_pct": nested("precipitation", "probability", "percent"),
        "precip_qpf_mm": nested("precipitation", "qpf", "quantity"),
        "air_pressure_hpa": nested("airPressure", "meanSeaLevelMillibars", default=1010.0),
        "wind_speed_kmh": nested("wind", "speed", "value"),
        "wind_gust_kmh": nested("wind", "gust", "value"),
        "wind_direction_deg": nested("wind", "direction", "degrees"),
        "visibility_km": nested("visibility", "distance", default=10.0),
        "thunderstorm_probability_pct": nested("thunderstormProbability"),
        "uv_index": nested("uvIndex"),
        "dew_point_c": nested("dewPoint", "degrees"),
        "weather_condition": hour.get("weatherCondition", {}).get("type", "Cloudy"),
    }


def clamp_to_training_range(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Hold live weather inside the bounds the feature scaler was fitted on, and say when it did.

    Not cosmetic. Verified against the live Google API on 2026-08-08: it reports Mumbai visibility
    as a flat 16 km, while ``derive_api_columns`` clipped visibility at 10 km when the training
    data was built, so the scaler has never seen a value above 10. Feeding 16 through it produces
    a z-score outside the training distribution on every single row.

    Clamping is the right trade here: for a feature the model only ever reads through a fitted
    scaler, parity with training beats fidelity to the API. The warning matters as much as the
    clamp -- a field that clamps constantly is a train/serve mismatch worth fixing at the source,
    not a transient.
    """
    for column, (low, high) in cfg.WEATHER_TRAINING_RANGE.items():
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        outside = int(((values < low) | (values > high)).sum())
        if outside:
            logger.warning(
                f"{label}: {column} outside the training range [{low}, {high}] on {outside}/"
                f"{len(values)} rows (live {values.min():.2f}..{values.max():.2f}); clamping")
            frame[column] = values.clip(low, high)
    return frame


def _clip_to_span(frame: pd.DataFrame, start: datetime, end: datetime, label: str
                  ) -> pd.DataFrame:
    """Restrict to the requested hours and fail loudly on a gap the model cannot absorb."""
    frame = (frame.sort_values("timestamp")
                  .drop_duplicates("timestamp")
                  .set_index("timestamp")
                  .reindex(pd.date_range(start, end, freq="h")))
    missing = int(frame["temperature_c"].isna().sum())
    if missing:
        logger.warning(f"{label}: {missing} h missing in {start}..{end}; interpolating")
        frame = frame.interpolate(limit_direction="both")
    if frame["temperature_c"].isna().any():
        raise WeatherUnavailable(f"{label}: no usable weather for {start}..{end}")

    # Every provider funnels through here, so this is the one place the training-range guard has
    # to live for no provider to be able to bypass it.
    frame = clamp_to_training_range(frame, label)
    return frame.rename_axis("timestamp").reset_index()


PROVIDERS = {
    "open-meteo": OpenMeteoProvider,
    "google": GoogleWeatherProvider,
    # Prefer this over bare "google": the window's past hours cannot come from Google at all.
    "google-hybrid": HybridProvider,
}


def get_provider(name: str | None = None):
    """Instantiate a provider by name, defaulting to ``WEATHER_PROVIDER`` then open-meteo."""
    key = (name or os.environ.get("WEATHER_PROVIDER") or "open-meteo").lower()
    if key not in PROVIDERS:
        raise WeatherUnavailable(f"unknown weather provider '{key}'; "
                                 f"choose from {sorted(PROVIDERS)}")
    return PROVIDERS[key]()
