"""Derived-column formulas shared by the training builder and the live serving path.

Every function here is imported by **both** ``tools/build_training_dataset.py`` and
``src/live_features.py``. Keeping one implementation is not tidiness -- a lag computed one way
at training and another way at serving produces confident wrong numbers and no error, which is
the single most expensive failure mode this project has.

All history features are strictly backward-looking (shifted by one hour, so the current row
never sees itself) and all forecast features are strictly forward-looking. Both are computed
within a user, never across the boundary between two users.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Forward-looking weather aggregates and the lead times they cover.
FORECAST_SOURCES = [
    ("ghi", "solar_irradiance_w_m2"),
    ("clearness", "clearness_index"),
    ("cloud", "cloud_cover_pct"),
    ("temp", "temperature_c"),
]
FORECAST_LEAD_HOURS = (24, 168)

HORIZONS = [("day24", 24), ("week", 168), ("month", 720)]


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking lag / rolling / same-hour features, computed inside each user."""
    for prefix, column in [("", "energy_consumed_kwh"), ("solar_", "solar_generation_kwh")]:
        grouped = df.groupby("user_id")[column]
        df[f"{prefix}lag_1h"] = grouped.shift(1)
        df[f"{prefix}lag_24h"] = grouped.shift(24)
        df[f"{prefix}lag_168h"] = grouped.shift(168)
        df[f"{prefix}rolling_mean_24h"] = grouped.transform(
            lambda s: s.shift(1).rolling(24, min_periods=1).mean())
        df[f"{prefix}rolling_std_24h"] = grouped.transform(
            lambda s: s.shift(1).rolling(24, min_periods=1).std()).fillna(0)
        df[f"{prefix}rolling_mean_168h"] = grouped.transform(
            lambda s: s.shift(1).rolling(168, min_periods=1).mean())
        df[f"{prefix}samehour_avg_7d"] = pd.concat(
            [grouped.shift(24 * k) for k in range(1, 8)], axis=1).mean(axis=1)

    df = df.rename(columns={"samehour_avg_7d": "cons_samehour_avg_7d"})
    return df


def add_forecast_features(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-looking weather aggregates -- what the API supplies at serving time.

    At training these are "perfect prog": built by shifting *observed* weather backwards, so
    they are more accurate than any real forecast. ``config.FORECAST_NOISE`` compensates during
    training. At serving the same columns are filled from real forecast data, which is why the
    column names and lead times must match exactly.
    """
    for column, source in FORECAST_SOURCES:
        grouped = df.groupby("user_id")[source]
        for hours in FORECAST_LEAD_HOURS:
            df[f"fcst_{column}_mean_{hours}h"] = grouped.transform(
                lambda s, h=hours: s.shift(-1).rolling(h, min_periods=h).mean().shift(-(h - 1)))
    return df


def add_cyclic_encodings(df: pd.DataFrame) -> pd.DataFrame:
    """Sine/cosine encodings of hour, weekday and month, avoiding the 23 -> 0 discontinuity."""
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["day_sin"] = np.sin(2 * np.pi * df.day_of_week / 7)
    df["day_cos"] = np.cos(2 * np.pi * df.day_of_week / 7)
    df["month_sin"] = np.sin(2 * np.pi * df.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.month / 12)
    return df


# A residential battery charges at roughly its capacity over a couple of hours and loses about
# 10% on the round trip. Both are C-rate and efficiency figures typical of a LFP home unit.
BATTERY_C_RATE = 0.5
BATTERY_ROUND_TRIP = 0.90
BATTERY_RESERVE = 0.10          # depth-of-discharge floor kept for backup


def dispatch_battery(surplus: np.ndarray, capacity: float) -> tuple[np.ndarray, np.ndarray]:
    """Charge from surplus, discharge into deficit. Returns (level, net surplus after battery).

    Sequential by nature -- an hour's state of charge depends on every hour before it -- so this
    is an explicit loop per user rather than a vectorised transform.
    """
    level = np.zeros(len(surplus))
    net = surplus.copy()
    if capacity <= 0:
        return level, net

    usable, floor = capacity * (1 - BATTERY_RESERVE), capacity * BATTERY_RESERVE
    rate, efficiency = capacity * BATTERY_C_RATE, np.sqrt(BATTERY_ROUND_TRIP)
    charge_level = floor
    for i, value in enumerate(surplus):
        if value > 0:
            room = (floor + usable) - charge_level
            taken = min(value, rate, room / efficiency if efficiency else 0.0)
            charge_level += taken * efficiency
            net[i] = value - taken
        elif value < 0:
            available = charge_level - floor
            given = min(-value, rate, available * efficiency)
            charge_level -= given / efficiency if efficiency else 0.0
            net[i] = value + given
        level[i] = charge_level
    return level, net


def add_energy_flows(df: pd.DataFrame) -> pd.DataFrame:
    """Self-consumption, surplus, grid exchange and battery state of charge.

    ``battery_level_kwh`` used to be a rolling 24-hour sum of exports clipped at capacity, which
    is not a battery: it never discharged, so owning one changed neither imports nor exports.
    Measured on the shipped data, battery owners imported 0.179 kWh/h against non-owners' 0.205
    and exported *more*, not less. Anything downstream that reasons about reserve capacity --
    which is what makes a sell commitment safe -- was reading a number that meant nothing.

    It now dispatches: charge from surplus, discharge into deficit, within a C-rate limit, a
    round-trip efficiency and a reserve floor. Grid import and export are computed AFTER the
    battery, so ownership genuinely shifts energy out of the evening peak.
    """
    generation = df["solar_generation_kwh"].to_numpy()
    consumption = df["energy_consumed_kwh"].to_numpy()
    raw_surplus = generation - consumption

    df["self_consumed_kwh"] = np.minimum(generation, consumption)
    # Signed, and named for the spec's "expected surplus". Negative means a deficit.
    df["surplus_kwh"] = raw_surplus

    level = np.zeros(len(df))
    net = raw_surplus.copy()
    capacity_by_user = df.groupby("user_id")["battery_storage_kwh"].first()
    for user_id, positions in df.groupby("user_id").indices.items():
        capacity = float(capacity_by_user.loc[user_id])
        if capacity <= 0:
            continue
        user_level, user_net = dispatch_battery(raw_surplus[positions], capacity)
        level[positions], net[positions] = user_level, user_net

    df["battery_level_kwh"] = level
    df["fed_to_grid_kwh"] = np.maximum(net, 0.0)
    df["grid_import_kwh"] = np.maximum(-net, 0.0)
    return df


def forward_sum(series: pd.Series, hours: int) -> pd.Series:
    """Sum over t+1 .. t+hours. NaN wherever the full future window is unavailable."""
    return series.shift(-1).rolling(hours, min_periods=hours).sum().shift(-(hours - 1))


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative totals over each horizon, plus capacity-normalised production targets.

    The per-kWp targets are what make the model portable: train on kWh per kWp, multiply by the
    roof's capacity at serving time, and a 5 kW install in a locality the model never saw needs
    no retraining. Reporting always converts back to kWh -- see ``src/units.py``.

    The last 24/168/720 rows per user have no complete future window and are NaN by design.
    Never zero-fill them: a zero target is a false label. Drop those windows instead.
    """
    for horizon, hours in HORIZONS:
        df[f"target_{horizon}"] = df.groupby("user_id")["energy_consumed_kwh"].transform(
            lambda s, h=hours: forward_sum(s, h))
        df[f"target_prod_{horizon}"] = df.groupby("user_id")["solar_generation_kwh"].transform(
            lambda s, h=hours: forward_sum(s, h))
        df[f"target_prod_{horizon}_per_kwp"] = (
            df[f"target_prod_{horizon}"] / df["panel_capacity_kw"].replace(0, np.nan)
        ).fillna(0.0)
    return df
