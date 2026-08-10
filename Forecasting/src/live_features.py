"""Turn a live meter feed plus a weather API into one model-ready window.

This is the piece v1 never had (``LSTM-Test-Build/CLAUDE.md`` section 15, gap 1): the trained
pipeline transformed CSVs, and nothing converted a running meter and a forecast endpoint into
the feature row a checkpoint expects. Everything derived here uses the *same* functions the
training dataset was built from -- :mod:`physics`, :mod:`feature_math`, :mod:`calendar_features`
-- so training and serving cannot drift apart.

Time convention: the anchor is the **last observed reading**, and a forecast covers
``anchor + 1h`` through ``anchor + horizon``. Wall-clock "now" is deliberately not used; a feed
that is three hours behind should forecast from where its data actually ends, and say so.

History requirement: a window is not the whole story, because ``lag_168h`` reaches 168 hours
back from the *oldest* row in it. The real need is ``window + 168`` hours of gap-free readings
-- 240 h (10 days) for the day model, 336 h (14 days) for week and month. A user with less is
**rejected**, never served. v1's hard rule: too little history silently produces zero-filled
lags and a confident wrong answer rather than an error.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from . import calendar_features, config as cfg, feature_math, physics, weather as wx

logger = logging.getLogger(__name__)

# lag_168h and rolling_mean_168h both reach this far back from the oldest window row.
LAG_REACH_HOURS = 168
# fcst_*_168h at the final window row looks this far forward.
FORWARD_HOURS = 168
# A feed further behind than this is stale enough that the caller should know.
DEFAULT_MAX_STALENESS_HOURS = 3


class InsufficientHistory(ValueError):
    """Raised when a user's readings cannot support a trustworthy window."""


@dataclass(frozen=True)
class UserProfile:
    """Static attributes of one metered site."""

    user_id: str
    user_type: str                       # "PROSUMER" or "CONSUMER"
    latitude: float
    longitude: float
    household_size: float
    sanctioned_load_kw: float
    base_consumption_kwh: float
    tariff_rate_inr: float
    connection_type: str
    tariff_category: str
    discom: str
    panel_capacity_kw: float = 0.0
    panel_tilt_deg: float = 0.0
    inverter_capacity_kw: float = 0.0
    battery_storage_kwh: float = 0.0
    panel_orientation: str = "South"

    @property
    def is_prosumer(self) -> bool:
        return str(self.user_type).upper() == "PROSUMER"

    @classmethod
    def from_mapping(cls, data: dict) -> "UserProfile":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in fields})


def required_history_hours(kind: str) -> int:
    """Gap-free hours of readings needed before ``kind`` can be served."""
    return cfg.MODELS[kind]["window"] + LAG_REACH_HOURS


# =======================================================================================
# Readings
# =======================================================================================
def validate_readings(kind: str, readings: pd.DataFrame,
                      max_staleness_hours: int = DEFAULT_MAX_STALENESS_HOURS
                      ) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Normalise a reading feed to a gap-free hourly series and return it with its anchor.

    Rejects, rather than repairs, three conditions that would each produce a confident wrong
    forecast: too little history, holes inside the required span, and a feed so far behind that
    the "forecast" would silently start in the past.
    """
    if readings.empty:
        raise InsufficientHistory(f"no readings supplied for the {kind} model")

    frame = readings.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).dt.floor("h")
    if "solar_generation_kwh" not in frame.columns:
        frame["solar_generation_kwh"] = 0.0

    frame = (frame.sort_values("timestamp")
                  .drop_duplicates("timestamp", keep="last")
                  .set_index("timestamp"))

    anchor = frame.index.max()
    needed = required_history_hours(kind)
    span = pd.date_range(anchor - pd.Timedelta(hours=needed - 1), anchor, freq="h")

    available = frame.index.min()
    if available > span[0]:
        have = int((anchor - available).total_seconds() // 3600) + 1
        raise InsufficientHistory(
            f"{kind} model needs {needed} h of history ({needed // 24} days); "
            f"only {have} h available. Serve the naive baseline or wait for the feed to fill.")

    frame = frame.reindex(span)
    gaps = int(frame["energy_consumed_kwh"].isna().sum())
    if gaps:
        raise InsufficientHistory(
            f"{gaps} missing hour(s) inside the {needed} h window ending {anchor}. "
            "v2 has no missing-data machinery; backfill the feed before forecasting.")

    staleness = (pd.Timestamp.now().floor("h") - anchor).total_seconds() / 3600
    if staleness > max_staleness_hours:
        logger.warning(
            f"feed is {staleness:.0f} h behind (last reading {anchor}); the forecast starts at "
            f"{anchor + pd.Timedelta(hours=1)}, not now.")

    frame["solar_generation_kwh"] = frame["solar_generation_kwh"].fillna(0.0)
    return frame.rename_axis("timestamp").reset_index(), anchor


# =======================================================================================
# Weather, geometry and generation physics
# =======================================================================================
def _attach_solar(frame: pd.DataFrame, profile: UserProfile) -> pd.DataFrame:
    """Solar geometry for every row, plus plane-of-array and cell temperature."""
    elevation, azimuth = physics.solar_position(
        frame["timestamp"], profile.latitude, profile.longitude)
    clear = physics.clear_sky_ghi(elevation)

    frame["clear_sky_ghi_w_m2"] = clear
    frame["clearness_index"] = physics.clearness_index(
        frame["solar_irradiance_w_m2"].to_numpy(), clear)
    frame["solar_elevation_deg"] = elevation
    frame["solar_azimuth_deg"] = azimuth
    frame["day_length_h"] = (frame.groupby(frame.timestamp.dt.date)["solar_elevation_deg"]
                                  .transform(lambda s: (s > 0).sum()))

    if profile.is_prosumer:
        poa = physics.plane_of_array(
            frame["dni_w_m2"].to_numpy(), frame["dhi_w_m2"].to_numpy(),
            frame["solar_irradiance_w_m2"].to_numpy(), elevation, azimuth,
            float(profile.panel_tilt_deg),
            physics.ORIENTATION_AZIMUTH.get(str(profile.panel_orientation), 180.0))
        frame["poa_irradiance_w_m2"] = poa
        frame["panel_temp_c"] = physics.cell_temperature(
            frame["temperature_c"].to_numpy(), poa, frame["wind_speed_kmh"].to_numpy())
    else:
        # No panel: plane-of-array is meaningless and panel temperature is simply ambient.
        # Zeroing panel_temp_c would inject a false 0 C reading -- v1 section 5, trap 3.
        frame["poa_irradiance_w_m2"] = 0.0
        frame["panel_temp_c"] = frame["temperature_c"]
    return frame


def _attach_profile(frame: pd.DataFrame, profile: UserProfile) -> pd.DataFrame:
    """Broadcast the static site attributes across every row."""
    frame["user_id"] = profile.user_id
    frame["user_type"] = str(profile.user_type).upper()
    frame["connection_type"] = profile.connection_type
    frame["tariff_category"] = profile.tariff_category
    frame["discom"] = profile.discom
    frame["latitude"] = float(profile.latitude)
    frame["longitude"] = float(profile.longitude)

    for name in ("household_size", "sanctioned_load_kw", "base_consumption_kwh",
                 "tariff_rate_inr", "panel_capacity_kw", "panel_tilt_deg",
                 "inverter_capacity_kw", "battery_storage_kwh"):
        value = getattr(profile, name)
        frame[name] = 0.0 if value is None or pd.isna(value) else float(value)
    return frame


# =======================================================================================
# Assembly
# =======================================================================================
def build_window_frame(kind: str, profile: UserProfile, readings: pd.DataFrame,
                       provider=None, max_staleness_hours: int = DEFAULT_MAX_STALENESS_HOURS
                       ) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Readings + profile + live weather -> the raw feature rows for one window.

    Returns the ``window`` most recent rows (ending at the anchor) with every column
    :func:`dataset.build_matrix` needs, and the anchor timestamp itself.

    Forward hours are fetched and carried through the derivation but never returned: they exist
    only so the ``fcst_*`` aggregates on the final window row have real forecast data behind
    them, exactly as the perfect-prog columns did at training time.
    """
    readings, anchor = validate_readings(kind, readings, max_staleness_hours)
    provider = provider or wx.get_provider()

    start = readings["timestamp"].min()
    end = anchor + pd.Timedelta(hours=FORWARD_HOURS)
    logger.info(f"[{profile.user_id}/{kind}] anchor {anchor} | weather {start}..{end} "
                f"via {provider.name}")

    frame = provider.hourly(profile.latitude, profile.longitude, start, end)
    frame = frame.merge(readings, on="timestamp", how="left")

    frame = calendar_features.add_calendar_columns(frame)
    frame = feature_math.add_cyclic_encodings(frame)
    frame = _attach_solar(frame, profile)
    frame = _attach_profile(frame, profile)

    frame["solar_generation_kwh"] = frame["solar_generation_kwh"].fillna(0.0)
    frame = feature_math.add_energy_flows(frame)
    frame = feature_math.add_history_features(frame)
    frame = feature_math.add_forecast_features(frame)

    window = frame[frame["timestamp"] <= anchor].tail(cfg.MODELS[kind]["window"]).copy()
    _verify_window(window, kind)
    return window, anchor


def _verify_window(window: pd.DataFrame, kind: str) -> None:
    """Fail loudly on a short or unusable window rather than forecasting from zeros."""
    expected = cfg.MODELS[kind]["window"]
    if len(window) != expected:
        raise InsufficientHistory(
            f"{kind} window is {len(window)} rows, expected {expected}")

    required = set(cfg.NUMERICAL_COLUMNS + cfg.NON_SCALED_COLUMNS + cfg.CATEGORICAL_COLUMNS)
    missing = sorted(required - set(window.columns))
    if missing:
        raise InsufficientHistory(f"{kind} window is missing columns: {missing}")

    # The forecast aggregates are the one group a live provider can genuinely fail to fill --
    # a short forecast horizon leaves the 168 h means NaN, and build_matrix would quietly
    # turn those into zeros, i.e. "the next week will be pitch dark and freezing".
    forecast_nan = [c for c in cfg.FORECAST if window[c].isna().any()]
    if forecast_nan:
        raise InsufficientHistory(
            f"forecast columns still NaN after the weather fetch: {forecast_nan}. "
            f"The provider did not return {FORWARD_HOURS} h of forward data.")


def build_model_input(kind: str, profile: UserProfile, readings: pd.DataFrame,
                      scaler, encoder, order: list[str], provider=None
                      ) -> tuple[np.ndarray, pd.Timestamp]:
    """The full path from raw feed to a ``(1, window, n_features)`` model input."""
    from . import dataset as v2ds                       # local import avoids a torch cost here

    window, anchor = build_window_frame(kind, profile, readings, provider)
    matrix = v2ds.build_matrix(window, scaler, encoder, order)
    return matrix[np.newaxis, :, :], anchor
