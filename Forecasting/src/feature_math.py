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


def add_energy_flows(df: pd.DataFrame) -> pd.DataFrame:
    """Self-consumption, surplus, grid exchange and a rolling battery proxy."""
    generation = df["solar_generation_kwh"].to_numpy()
    consumption = df["energy_consumed_kwh"].to_numpy()
    df["self_consumed_kwh"] = np.minimum(generation, consumption)
    df["surplus_kwh"] = generation - consumption
    df["fed_to_grid_kwh"] = np.maximum(generation - consumption, 0.0)
    df["grid_import_kwh"] = np.maximum(consumption - generation, 0.0)
    df["battery_level_kwh"] = (df.groupby("user_id")["fed_to_grid_kwh"]
                               .transform(lambda s: s.rolling(24, min_periods=1).sum())
                               .clip(upper=df["battery_storage_kwh"]))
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
