"""Per-user inference. Every number this module returns is in kWh.

The output contract:

* **consumption** -- total kWh over the horizon, straight from the consumption head.
* **production** -- the head predicts kWh per kWp; :mod:`units` multiplies by the installed
  capacity and forces zero for a household with no panels. Callers never see a per-kWp number.

Those two are the whole response. Naive baselines and true values are *not* in it: a forecast
should be unambiguous about which number to act on. Whether the model is worth more than a
one-line rule is a question about the model, not about one request, and ``src.evaluate``
answers it per head across the whole test split.

Three guards run on every call, each protecting against a failure that produces a plausible
wrong number rather than an error: the feature-order contract, the history-length check (in
:mod:`live_features`), and the consumer-production guard.

One command, live weather, no files to prepare:

    python -m src.predict --user USR_P_M014                # day-ahead
    python -m src.predict --user USR_P_M014 --kind all     # day, week and month
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
import torch

from . import config as cfg, live_features as lf, units, user_store as store, weather
from .model import EnergyLSTM

logger = logging.getLogger(__name__)


class ContractViolation(RuntimeError):
    """Raised when a checkpoint and the live preprocessing no longer agree."""


@dataclass(frozen=True)
class Forecast:
    """One horizon's answer for one user, in kWh. The model's output and nothing else.

    Naive baselines are deliberately not part of this. They are a *judging* tool, not an
    answer, and mixing them into the response made it ambiguous which number to act on. They
    are still computed by :func:`naive_baseline` and reported per-head by ``src.evaluate``,
    which is where the model-versus-baseline question belongs.
    """

    user_id: str
    horizon: str
    horizon_hours: int
    anchor: str
    period_start: str
    period_end: str
    consumption_kwh: float
    production_kwh: float
    is_prosumer: bool
    unit: str = "kWh"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# =======================================================================================
# Loading
# =======================================================================================
def load_preprocessors() -> tuple:
    """Scaler, encoder, feature order and target scalers, as saved by training."""
    missing = [p.name for p in (cfg.SCALER_PKL, cfg.ENCODER_PKL,
                                cfg.TARGET_SCALER_PKL, cfg.FEATURE_CONFIG_PKL)
               if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing preprocessing artifacts {missing} in {cfg.V2_PREPROCESSING}. "
            "Run training first -- it fits and saves them before the first epoch.")

    feature_config = joblib.load(cfg.FEATURE_CONFIG_PKL)
    return (joblib.load(cfg.SCALER_PKL), joblib.load(cfg.ENCODER_PKL),
            feature_config["final_feature_order"], joblib.load(cfg.TARGET_SCALER_PKL))


def verify_feature_contract(checkpoint: dict, order: list[str]) -> None:
    """Refuse to serve if the checkpoint's feature layout differs from the live one.

    v1's most expensive near-miss: reorder a feature-creation line and every checkpoint starts
    consuming misaligned inputs with no crash, just wrong numbers. Cheap check, keep it.
    """
    trained = list(checkpoint.get("feature_names", []))
    if trained and trained != list(order):
        drifted = [(i, a, b) for i, (a, b) in enumerate(zip(trained, order)) if a != b]
        raise ContractViolation(
            f"feature order drifted since training: {len(trained)} trained vs {len(order)} live; "
            f"first mismatch at index {drifted[0] if drifted else 'n/a'}. "
            "Retrain, or restore the feature_config the checkpoint was saved with.")


def load_model(kind: str, order: list[str], device: torch.device | None = None
               ) -> tuple[EnergyLSTM, dict]:
    """Load one horizon's checkpoint with its contract verified."""
    path = cfg.MODEL_FILE[kind]
    if not path.exists():
        raise FileNotFoundError(f"no trained {kind} model at {path}. Train it first.")

    device = device or torch.device("cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    verify_feature_contract(checkpoint, order)

    model = EnergyLSTM(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


# =======================================================================================
# Baselines -- reconstructed from the window, exactly as evaluation does
# =======================================================================================
def load_production_specialist(kind: str, order: list[str], device: torch.device | None = None):
    """The per-head production model for this horizon, or ``None`` if it has not been trained.

    Opt-in by file existence: absent the checkpoint, every caller falls back to the main model's
    production head and behaviour is identical to a single-model setup. See config.PROD_MODEL_FILE
    for why two models exist (the heads want opposite capacity).
    """
    path = cfg.PROD_MODEL_FILE[kind]
    if not path.exists():
        return None

    device = device or torch.device("cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    verify_feature_contract(checkpoint, order)

    model = EnergyLSTM(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def naive_baseline(kind: str, window: pd.DataFrame) -> tuple[float, float]:
    """The trivial rule the model has to beat, in kWh, for (consumption, production)."""
    consumption = window["energy_consumed_kwh"].to_numpy(dtype=np.float64)
    production = window["solar_generation_kwh"].to_numpy(dtype=np.float64)

    if kind == "day":
        return float(consumption[-24:].sum()), float(production[-24:].sum())
    if kind == "week":
        return float(consumption[-168:].sum()), float(production[-168:].sum())
    hours = cfg.MODELS["month"]["horizon_hours"]
    return float(consumption.mean() * hours), float(production.mean() * hours)


# =======================================================================================
# Inference
# =======================================================================================
def verify_forecast_columns(window: pd.DataFrame, kind: str) -> None:
    """Refuse a window whose forward-looking weather columns are missing.

    ``build_matrix`` fills NaN with 0 *before* scaling, so an absent forecast does not become
    "unknown" -- it becomes "the next week has zero irradiance and 0 C", and the model answers
    that question instead of the one asked. This bites hardest at the end of a stored dataset,
    where ``fcst_*_168h`` is NaN for the final 168 rows by construction.

    Lives here rather than only in ``live_features`` so that *every* path is covered, including
    the dataset-backed smoke test, which does not build its window through the live path.
    """
    present = [c for c in cfg.FORECAST if c in window.columns]
    empty = [c for c in present if window[c].isna().any()]
    if empty:
        raise ValueError(
            f"{kind} window has NaN in forecast columns {empty}. These would be zero-filled "
            "and the model would forecast darkness. Anchor on a row with complete forward "
            "weather, or fetch it from the live provider.")


def predict_from_window(kind: str, window: pd.DataFrame, profile: lf.UserProfile,
                        anchor: pd.Timestamp, bundle: tuple | None = None,
                        models: tuple | None = None) -> Forecast:
    """Run one window through the model and return kWh.

    ``models`` is an optional preloaded ``(main, production_specialist_or_None)`` pair. Pass it
    from a long-lived process: without it this function reads the checkpoints off disk on every
    call, which a request handler should never do.
    """
    from . import dataset as v2ds

    verify_forecast_columns(window, kind)
    scaler, encoder, order, target_scaler = bundle or load_preprocessors()
    if models is not None:
        model, specialist_model = models
    else:
        model, _ = load_model(kind, order)
        specialist = load_production_specialist(kind, order)
        specialist_model = specialist[0] if specialist else None

    matrix = v2ds.build_matrix(window, scaler, encoder, order)
    tensor = torch.from_numpy(matrix[np.newaxis, :, :])
    with torch.no_grad():
        raw = model(tensor).numpy()[0]

        # Production comes from the specialist when one exists for this horizon. Consumption
        # always stays with the main model -- it is the head that needs the capacity.
        raw_production = specialist_model(tensor).numpy()[0][1] if specialist_model else raw[1]

    scalers = target_scaler[kind]
    consumption_kwh = float(units.inverse_scale(raw[:1], scalers["consumption"])[0])
    production_per_kwp = units.inverse_scale(np.array([raw_production]), scalers["production"])
    production_kwh = float(units.production_kwh_from_prediction(
        production_per_kwp, [profile.panel_capacity_kw], [profile.is_prosumer])[0])

    hours = cfg.MODELS[kind]["horizon_hours"]
    start = anchor + pd.Timedelta(hours=1)

    return Forecast(
        user_id=profile.user_id, horizon=kind, horizon_hours=hours,
        anchor=str(anchor), period_start=str(start),
        period_end=str(anchor + pd.Timedelta(hours=hours)),
        consumption_kwh=round(max(consumption_kwh, 0.0), 3),
        production_kwh=round(max(production_kwh, 0.0), 3),
        is_prosumer=profile.is_prosumer,
    )


def predict_live(kind: str, profile: lf.UserProfile, readings: pd.DataFrame,
                 provider=None, bundle: tuple | None = None,
                 models: tuple | None = None) -> Forecast:
    """Forecast from a live meter feed and a live weather API."""
    window, anchor = lf.build_window_frame(kind, profile, readings, provider)
    return predict_from_window(kind, window, profile, anchor, bundle, models)




# =======================================================================================
# Fleet users -- one id in, a live forecast out
# =======================================================================================
class _PrefetchedWeather:
    """Serves slices of one already-fetched frame, so history and forward hours cost one call."""

    def __init__(self, frame: pd.DataFrame, name: str) -> None:
        self._frame = frame
        self.name = name

    def hourly(self, lat: float, lon: float, start, end) -> pd.DataFrame:
        stamps = self._frame["timestamp"]
        return self._frame[(stamps >= pd.Timestamp(start)) & (stamps <= pd.Timestamp(end))] \
            .reset_index(drop=True)


def predict_user(user_id: str, kinds: list[str], provider=None) -> list[Forecast]:
    """Live forecast for a fleet user: profile from the store, weather from the live provider.

    Anchors on the last complete hour. The meter history behind the window is reconstructed by
    :mod:`user_store` -- generation from the weather that actually fell on this roof over the
    past 14 days, consumption from the user's own season-aligned load -- because the fleet's
    real readings stop at 2024-12-31. One weather call covers both the history and the forward
    hours of every requested horizon.
    """
    user = store.load_user(user_id)
    profile = user.profile
    provider = provider or weather.get_provider()
    logger.info(f"user {json.dumps(store.describe(user))}")

    anchor = pd.Timestamp.now().floor("h") - pd.Timedelta(hours=1)
    history_hours = max(lf.required_history_hours(kind) for kind in kinds)
    start = anchor - pd.Timedelta(hours=history_hours - 1)
    end = anchor + pd.Timedelta(hours=lf.FORWARD_HOURS)
    frame = provider.hourly(profile.latitude, profile.longitude, start, end)

    readings = store.live_readings(user, frame[frame["timestamp"] <= anchor])
    days = len(readings) / 24
    yield_note = (f", {readings.solar_generation_kwh.sum() / days / profile.panel_capacity_kw:.2f}"
                  " kWh/kWp/day" if profile.is_prosumer and profile.panel_capacity_kw else "")
    logger.info(f"history {readings.timestamp.iloc[0]} .. {readings.timestamp.iloc[-1]} "
                f"({len(readings)} h): consumption {readings.energy_consumed_kwh.sum():.1f} kWh, "
                f"generation {readings.solar_generation_kwh.sum():.1f} kWh{yield_note}")

    prefetched = _PrefetchedWeather(frame, provider.name)
    bundle = load_preprocessors()
    return [predict_live(kind, profile, readings, prefetched, bundle) for kind in kinds]


# =======================================================================================
# CLI
# =======================================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LSTM-v2 live per-user forecast from Open-Meteo, reported in kWh.")
    parser.add_argument("--user", required=True, help="fleet user id, e.g. USR_P_M014")
    parser.add_argument("--kind", default="day", choices=[*cfg.MODELS, "all"],
                        help="horizon to forecast (default day; 'all' runs day, week and month)")
    # Taken from the registry so a new provider cannot be added without the CLI offering it.
    parser.add_argument("--provider", choices=sorted(weather.PROVIDERS),
                        help="open-meteo (default) returns real irradiance. google-hybrid uses "
                             "an archive for past hours and Google for forward hours; bare "
                             "google cannot fill a window. See SERVING.md section 5.1.")
    args = parser.parse_args(argv)

    # Logs to stderr, never stdout. stdout carries the forecast JSON and nothing else, so
    # `... | jq` and `$(...)` work. Interleaving the two made the output unparseable.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    kinds = list(cfg.MODELS) if args.kind == "all" else [args.kind]
    try:
        forecasts = predict_user(args.user, kinds, weather.get_provider(args.provider))
    except (store.UnknownUser, lf.InsufficientHistory, weather.WeatherUnavailable,
            FileNotFoundError) as exc:
        logger.error(str(exc))
        return 1

    if args.kind != "all":
        print(forecasts[0].to_json())
        return 0
    print(json.dumps({"user_id": args.user, "unit": "kWh",
                      "forecasts": {f.horizon: asdict(f) for f in forecasts}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
