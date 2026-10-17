"""Configuration for LSTM-v2: same architecture, richer data.

v2 keeps the v1 network exactly -- LSTM(128) -> Dropout -> LSTM(64) -> Dense(64) -> 2 heads --
so any change in results is attributable to the data and features, not the model. What changes:

* one flat training CSV with a ``split`` column, instead of three per-split files
* 84 processed features instead of 47 (weather API parity, solar geometry, forecast horizon):
  63 numerical + 9 unscaled flags + 12 one-hot columns
* the production head predicts **kWh per kWp**, so a roof size the model never saw is just a
  multiplication at serving time
* windows are sliced lazily; at this scale materialising them would need ~20 GB

Artifacts are written under v2-specific names. Nothing v1 owns is overwritten.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAINING_CSV = ROOT / "data" / "training" / "greencashx_training_dataset.csv"
CACHE_NPZ = ROOT / "data" / "training" / "_v2_cache.npz"

# Compact per-user store behind `src.predict --user`, built from TRAINING_CSV on first use and
# rebuilt automatically whenever that file changes. Gitignored with the rest of data/.
USER_STORE_DIR = ROOT / "data" / "serving"
USER_PROFILES_JSON = USER_STORE_DIR / "user_profiles.json"
USER_CONSUMPTION_NPZ = USER_STORE_DIR / "consumption.npz"

ARTIFACTS = ROOT / "artifacts"
V2_PREPROCESSING = ARTIFACTS / "preprocessing_v2"
V2_MODELS = ARTIFACTS / "models"
V2_REPORTS = ARTIFACTS / "reports"

SCALER_PKL = V2_PREPROCESSING / "scaler_v2.pkl"
ENCODER_PKL = V2_PREPROCESSING / "encoder_v2.pkl"
TARGET_SCALER_PKL = V2_PREPROCESSING / "target_scaler_v2.pkl"
FEATURE_CONFIG_PKL = V2_PREPROCESSING / "feature_config_v2.pkl"

MODEL_FILE = {k: V2_MODELS / f"energy_prediction_model_v2_{k}.pt" for k in ("day", "week", "month")}
HISTORY_FILE = {k: V2_MODELS / f"training_history_v2_{k}.json" for k in ("day", "week", "month")}
REPORT_FILE = {k: V2_REPORTS / f"evaluation_report_v2_{k}.json" for k in ("day", "week", "month")}
# `train --diagnose` writes here instead of touching a checkpoint, so the overfitting-versus-
# distribution-shift question can be answered without overwriting trained weights.
DIAGNOSTIC_FILE = {k: V2_REPORTS / f"diagnostic_history_v2_{k}.json"
                   for k in ("day", "week", "month")}

ALL_DIRS = [V2_PREPROCESSING, V2_MODELS, V2_REPORTS]

# --------------------------------------------------------------------------------------
# Optional per-head production specialist
# --------------------------------------------------------------------------------------
# The two heads want opposite capacity, measured 2026-08-09 (README section 14.4):
#   production  -- noisy, weather-driven      -> small + heavily regularised generalises better,
#                                                especially through the monsoon
#   consumption -- near-deterministic at 168 h -> needs capacity to track a household's base load
# A single multi-head model forces one setting on both, so every tuning attempt was a trade: the
# config that lifted monsoon production 83.95% -> 86.79% dropped cons_week from beating its
# baseline to losing to it.
#
# The fix is two models per horizon. When a specialist checkpoint exists, the **production**
# number is taken from it and consumption stays with the main model. If the file is absent,
# every path behaves exactly as it did with one model -- this is opt-in by file existence.
PROD_MODEL_FILE = {k: V2_MODELS / f"energy_prediction_model_v2_{k}_prod.pt"
                   for k in ("day", "week", "month")}
PROD_HISTORY_FILE = {k: V2_MODELS / f"training_history_v2_{k}_prod.json"
                     for k in ("day", "week", "month")}

# Horizons worth a specialist, with the settings that won for production. Only `week` qualifies:
# `day` already beats its baseline in every measured month with one model, and `month` is
# data-bound (4,392 independent monthly totals), so a second model buys nothing there.
PROD_SPECIALIST = {
    "week": {"arch": {"lstm1_units": 48, "lstm2_units": 24, "dense_units": 32, "dropout": 0.35},
             "weight_decay": 1e-4,
             "learning_rate": 1e-4},
}


def prod_specialist(kind: str) -> dict | None:
    """Training overrides for a horizon's production specialist, or None if it has no specialist."""
    return PROD_SPECIALIST.get(kind)

# --------------------------------------------------------------------------------------
# Feature schema
# --------------------------------------------------------------------------------------
ID_COLUMNS = ["user_id", "timestamp", "split"]

# Dropped on purpose:
#   city / area / pincode  -> latitude+longitude carry this continuously, and a category can
#                             never generalise to a locality the model has not seen
#   season / hour / day_of_week / month -> replaced by cyclic encodings
#   weather_condition      -> a text label fully implied by cloud cover and precipitation
EXCLUDED_COLUMNS = [
    "city", "area", "pincode", "season", "hour", "day_of_week", "month", "weather_condition",
]

CONSUMPTION_HISTORY = [
    "energy_consumed_kwh", "lag_1h", "lag_24h", "lag_168h",
    "rolling_mean_24h", "rolling_std_24h", "rolling_mean_168h", "cons_samehour_avg_7d",
]
SOLAR_HISTORY = [
    "solar_generation_kwh", "solar_lag_1h", "solar_lag_24h", "solar_lag_168h",
    "solar_rolling_mean_24h", "solar_rolling_std_24h", "solar_rolling_mean_168h",
    "solar_samehour_avg_7d",
]
ENERGY_FLOWS = [
    "self_consumed_kwh", "surplus_kwh", "fed_to_grid_kwh", "grid_import_kwh", "battery_level_kwh",
]
# Exactly the fields the Google Weather API returns, under the same names, so a live payload
# maps onto training columns without a translation layer.
WEATHER_API = [
    "temperature_c", "feels_like_c", "humidity_pct", "cloud_cover_pct",
    "precip_probability_pct", "precip_qpf_mm", "air_pressure_hpa",
    "wind_speed_kmh", "wind_gust_kmh", "wind_direction_deg", "visibility_km",
    "thunderstorm_probability_pct", "uv_index", "dew_point_c",
]
# Observed min/max of each weather field across all 3,157,920 training rows. This is a serving
# contract, not documentation: the feature scaler was fitted inside these bounds, so a live value
# outside them is mapped to a z-score the network never saw. Google reports visibility up to 16 km
# where the training data was itself clipped at 10, which is exactly the case this catches.
# Regenerate if the training dataset is ever rebuilt.
WEATHER_TRAINING_RANGE = {
    "temperature_c": (10.3, 45.5),
    "feels_like_c": (8.0, 47.8),
    "humidity_pct": (5.0, 100.0),
    "cloud_cover_pct": (0.0, 100.0),
    "precip_probability_pct": (0.0, 100.0),
    "precip_qpf_mm": (0.0, 25.3),
    "air_pressure_hpa": (936.1, 1018.3),
    "wind_speed_kmh": (0.0, 44.1),
    "wind_gust_kmh": (0.7, 79.9),
    "wind_direction_deg": (1.0, 360.0),
    "visibility_km": (0.6, 10.0),
    "thunderstorm_probability_pct": (0.0, 60.0),
    "uv_index": (0.0, 12.2),
    "dew_point_c": (-8.5, 29.0),
    # Added 2026-08-18. These three were missing, and they are the *strongest* drivers of the
    # production head -- so the one guard built to catch train/serve drift had a hole exactly
    # where it mattered most. Live Open-Meteo was arriving ~1.8x brighter than training through
    # the monsoon (uncalibrated irradiance) and nothing warned, because uv_index -- the only
    # irradiance-derived field that *was* covered -- stayed inside its own bounds. See
    # CHANGELOG.md and physics.REGION_IRRADIANCE_CALIBRATION.
    "solar_irradiance_w_m2": (0.0, 1122.0),
    "dni_w_m2": (0.0, 976.4),
    "dhi_w_m2": (0.0, 495.0),
}

SOLAR_GEOMETRY = [
    "solar_irradiance_w_m2", "dni_w_m2", "dhi_w_m2", "clear_sky_ghi_w_m2",
    "clearness_index", "poa_irradiance_w_m2", "solar_elevation_deg", "solar_azimuth_deg",
    "day_length_h", "panel_temp_c",
]
LOCATION = ["latitude", "longitude"]
FORECAST = [
    "fcst_ghi_mean_24h", "fcst_ghi_mean_168h",
    "fcst_clearness_mean_24h", "fcst_clearness_mean_168h",
    "fcst_cloud_mean_24h", "fcst_cloud_mean_168h",
    "fcst_temp_mean_24h", "fcst_temp_mean_168h",
]
SITE = [
    "household_size", "sanctioned_load_kw", "base_consumption_kwh", "tariff_rate_inr",
    "panel_capacity_kw", "panel_tilt_deg", "inverter_capacity_kw", "battery_storage_kwh",
]

NUMERICAL_COLUMNS = (
    CONSUMPTION_HISTORY + SOLAR_HISTORY + ENERGY_FLOWS + WEATHER_API
    + SOLAR_GEOMETRY + LOCATION + FORECAST + SITE
)

NON_SCALED_COLUMNS = [
    "hour_sin", "hour_cos", "day_sin", "day_cos", "month_sin", "month_cos",
    "is_weekend", "is_holiday", "is_peak_hours",
]

CATEGORICAL_COLUMNS = ["user_type", "connection_type", "tariff_category", "discom"]

# The vocabulary present in the training split, i.e. what a serving profile should send. The
# encoder uses handle_unknown="ignore", so an unrecognised value is silently encoded as all
# zeros rather than raising -- the forecast still returns, just without that signal. Validate
# incoming profiles against this if a caller could send anything else.
CATEGORICAL_VOCABULARY = {
    "user_type": ("CONSUMER", "PROSUMER"),
    "connection_type": ("Commercial", "Residential"),
    "tariff_category": ("LT-1A", "LT-1B", "LT-2", "LT-2A"),
    "discom": ("Adani Electricity", "BEST", "MSEDCL", "Tata Power"),
}

PROSUMER_ONEHOT_COLUMN = "user_type_PROSUMER"

# --------------------------------------------------------------------------------------
# Targets -- production is per-kWp so the model is portable across roof sizes
# --------------------------------------------------------------------------------------
# ``arch`` and ``weight_decay`` override the global defaults for one horizon only.
#
# Why per-horizon: consecutive windows overlap almost entirely, so the number of *independent*
# target observations falls with the horizon. Measured 2026-08-09 --
#   day    731 x 180 = 131,580 independent targets -> 1.2 : 1 against 163,522 params -> healthy
#   week   104 x 180 =  18,792                     -> 8.7 : 1                        -> severe
#   month   24 x 180 =   4,392                     -> 37   : 1                        -> plateaued
# The `week` diagnostic showed test loss rising +353.9% from epoch 1, so its capacity is cut here.
# `day` is left alone -- it generalises, and shrinking it would only cost accuracy. `month` is
# left alone too: its held-out loss is FLAT despite a 145x train collapse, so capacity is not its
# binding constraint (the 4,392 independent monthly totals are), and shrinking it would buy
# nothing measurable.
MODELS = {
    "day":   {"window": 72,  "horizon_hours": 24,
              "targets": ["target_day24", "target_prod_day24_per_kwp"]},
    # `week` overrides, from the 2026-08-09 sweep (README section 14.4). Capacity alone cut
    # test-loss degradation +353.9% -> +125.6% but left the optimum at epoch 1. Adding lr 1e-4
    # moved it to epoch 5 and cut degradation to +23.2% -- the model finally trains rather than
    # overshooting inside one epoch. 759 Adam steps/epoch at 1e-3 was simply too much
    # optimisation for ~18,792 independent weekly totals.
    # TESTED 2026-08-09, REJECTED -- README section 14.4. Reducing `week` to 33,698 params at
    # lr 1e-4 fixed the overfitting (optimum moved epoch 1 -> 3, test-loss degradation
    # +353.9% -> +23.2%) and improved monsoon PRODUCTION (83.95% -> 86.79%, skill +0.340 ->
    # +0.457). But CONSUMPTION regressed on both splits and test cons_week flipped from beating
    # its baseline (+0.072) to losing to it (-0.146). The two heads want opposite capacity, and
    # one setting serves both. Left inactive; re-enable only alongside per-head models.
    "week":  {"window": 168, "horizon_hours": 168,
              "targets": ["target_week", "target_prod_week_per_kwp"]},
              # "arch": {"lstm1_units": 48, "lstm2_units": 24, "dense_units": 32,
              #          "dropout": 0.35},
              # "weight_decay": 1e-4,
              # "learning_rate": 1e-4,
    "month": {"window": 168, "horizon_hours": 720,
              "targets": ["target_month", "target_prod_month_per_kwp"]},
}

# The NaN check spans every target, so the 720-hour month tail governs all three models --
# matching v1, which passed all six targets for the same reason.
ALL_TARGET_COLUMNS = [
    "target_day24", "target_week", "target_month",
    "target_prod_day24", "target_prod_week", "target_prod_month",
    "target_prod_day24_per_kwp", "target_prod_week_per_kwp", "target_prod_month_per_kwp",
]

# --------------------------------------------------------------------------------------
# Training -- identical to v1 so the comparison stays honest
# --------------------------------------------------------------------------------------
SEED = 42
STRIDE = 6
BATCH_SIZE = 512
MAX_EPOCHS = 50
# Was 25, inherited from v1. Measured 2026-08-09: `week` reached its optimum at epoch 1 and
# `month` at epoch 6, so the floor forced 24 and 19 further epochs whose weights the best-state
# restore then discarded -- roughly 35 of the 59 training minutes, spent making models worse.
# Patience alone governs stopping now. Raise this only if a model is seen to escape a plateau.
MIN_EPOCHS = 1
PATIENCE = 8
# `train --diagnose` traces a fixed length so its curves stay comparable with the original
# 25-epoch histories in artifacts/models/training_history_v2_*.json.
DIAGNOSTIC_EPOCHS = 25
MAX_GRAD_NORM = 5.0
LEARNING_RATE = 1e-3
LR_FACTOR = 0.5
LR_PATIENCE = 3
N_CONSUMPTION_HEADS = 1

MODEL_ARCH = {"lstm1_units": 128, "lstm2_units": 64, "dense_units": 64, "dropout": 0.2}
# Global default. Overridden per horizon via MODELS[kind]["weight_decay"]; v1 used none.
WEIGHT_DECAY = 0.0


# The reduced-capacity preset from the 2026-08-09 experiment: 33,698 params, 1.79:1 against
# `week`'s 18,792 independent weekly totals. Reachable via `train --arch small`; not a default,
# because on its own it traded dry-season accuracy for monsoon accuracy (README section 14.4).
SMALL_ARCH = {"lstm1_units": 48, "lstm2_units": 24, "dense_units": 32, "dropout": 0.35}
SMALL_WEIGHT_DECAY = 1e-4


def model_arch(kind: str, preset: str = "default") -> dict:
    """Architecture for one horizon: global default, per-horizon override, then any preset."""
    arch = {**MODEL_ARCH, **MODELS[kind].get("arch", {})}
    return {**arch, **SMALL_ARCH} if preset == "small" else arch


def learning_rate(kind: str) -> float:
    """LEARNING_RATE with any per-horizon override applied."""
    return float(MODELS[kind].get("learning_rate", LEARNING_RATE))


def weight_decay(kind: str, preset: str = "default") -> float:
    if preset == "small":
        return SMALL_WEIGHT_DECAY
    return float(MODELS[kind].get("weight_decay", WEIGHT_DECAY))

# Forecast columns are perfect-prog in the CSV (built from observed weather). Live forecasts
# are not perfect, so noise is injected at training time -- otherwise the model learns to
# trust a weather forecast more than any weather forecast deserves.
FORECAST_NOISE = {24: 0.12, 168: 0.35}

# Windows spawns DataLoader workers instead of forking them, so each worker pickles its own
# copy of the feature matrix rather than sharing the parent's pages. At ~800 MB per copy that
# is several GB of duplication for no gain, and it is what produced the OpenBLAS allocation
# failure on the first training attempt. Slicing a window is a memcpy; the main process keeps
# up with the GPU on its own.
DATALOADER_WORKERS = 0 if sys.platform == "win32" else 4

# Row block used when transforming features, so a 2 M-row split never needs a full-size
# float64 intermediate. Purely a memory knob -- the output is identical at any block size.
TRANSFORM_BLOCK_ROWS = 250_000


def ensure_dirs() -> None:
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
