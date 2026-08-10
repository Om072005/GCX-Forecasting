"""Per-user inference. Every number this module returns is in kWh.

The output contract:

* **consumption** -- total kWh over the horizon, straight from the consumption head.
* **production** -- the head predicts kWh per kWp; :mod:`units` multiplies by the installed
  capacity and forces zero for a household with no panels. Callers never see a per-kWp number.

Those two are the whole response. Naive baselines and true values are *not* in it: a forecast
should be unambiguous about which number to act on. Whether the model is worth more than a
one-line rule is a question about the model, not about one request, and ``src.evaluate``
answers it per head across the whole test split. ``--from-dataset --compare`` shows the
comparison for a single user when you are verifying by hand.

Three guards run on every call, each protecting against a failure that produces a plausible
wrong number rather than an error: the feature-order contract, the history-length check (in
:mod:`live_features`), and the consumer-production guard.

    python -m src.predict --kind day --user USR_P_M001 --from-dataset
    python -m src.predict --kind week --user USR_P_M001 --readings feed.csv --profile site.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from . import config as cfg, live_features as lf, units, weather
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
# Dataset-backed smoke test -- not a serving path
# =======================================================================================
def _load_user_from_dataset(user_id: str) -> tuple[pd.DataFrame, lf.UserProfile]:
    """Pull one user's full history out of the training CSV, for verification without a feed.

    Streams in chunks because the file is ~1.8 GB; this is a test convenience, not something a
    request handler should ever do.
    """
    collected = []
    for chunk in pd.read_csv(cfg.TRAINING_CSV, parse_dates=["timestamp"],
                             chunksize=500_000, low_memory=False):
        part = chunk[chunk["user_id"] == user_id]
        if not part.empty:
            collected.append(part)
    if not collected:
        raise SystemExit(f"user {user_id} not found in {cfg.TRAINING_CSV.name}")

    frame = pd.concat(collected).sort_values("timestamp").reset_index(drop=True)
    return frame, lf.UserProfile.from_mapping(frame.iloc[-1].to_dict())


def _predict_from_dataset(kind: str, user_id: str) -> tuple[Forecast, dict]:
    """Use stored feature rows directly, bypassing the weather API.

    Anchors on the **last row whose forward weather is complete**, not on the last row of the
    file. The final 168 rows of every user have NaN ``fcst_*_168h`` by construction -- they have
    no future to average -- and anchoring there feeds the model a forecast of darkness.

    Because that anchor sits inside the data, the true targets are known, so this returns the
    actuals alongside the forecast. That makes it a real check rather than a smoke test: a
    number that merely *appears* is not evidence the model works.
    """
    window_rows = cfg.MODELS[kind]["window"]
    suffix = "day24" if kind == "day" else kind
    frame, profile = _load_user_from_dataset(user_id)

    # Both conditions matter and they bite from opposite ends of the file: forecast columns run
    # out in the last 168 rows, and the targets in the last 24/168/720. The month horizon is
    # governed by its 720-hour tail, so its anchor sits ~30 days before the end.
    needed = list(cfg.FORECAST) + [f"target_{suffix}", f"target_prod_{suffix}"]
    complete = frame.dropna(subset=needed)
    if complete.empty:
        raise SystemExit(f"{user_id} has no row with both complete forecasts and known targets")
    anchor_position = int(complete.index[-1])
    if anchor_position + 1 < window_rows:
        raise SystemExit(f"{user_id} has too few rows before the last usable anchor")

    window = frame.iloc[anchor_position + 1 - window_rows: anchor_position + 1]
    anchor = frame["timestamp"].iloc[anchor_position]
    forecast = predict_from_window(kind, window, profile, anchor)

    target_row = frame.iloc[anchor_position]
    base_cons, base_prod = naive_baseline(kind, window)
    comparison = {
        "actual_consumption_kwh": round(float(target_row[f"target_{suffix}"]), 3),
        "actual_production_kwh": round(float(target_row[f"target_prod_{suffix}"]), 3),
        "baseline_consumption_kwh": round(base_cons, 3),
        "baseline_production_kwh": round(base_prod if profile.is_prosumer else 0.0, 3),
    }
    return forecast, comparison


# =======================================================================================
# CLI
# =======================================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LSTM-v2 per-user forecast, reported in kWh.")
    parser.add_argument("--kind", required=True, choices=list(cfg.MODELS))
    parser.add_argument("--user", required=True)
    parser.add_argument("--readings", help="CSV: timestamp, energy_consumed_kwh, "
                                           "solar_generation_kwh")
    parser.add_argument("--profile", help="JSON file of the user's static attributes")
    # Taken from the registry so a new provider cannot be added without the CLI offering it.
    parser.add_argument("--provider", choices=sorted(weather.PROVIDERS),
                        help="open-meteo (default) returns real irradiance. google-hybrid uses "
                             "an archive for past hours and Google for forward hours; bare "
                             "google cannot fill a window. See SERVING.md section 5.1.")
    parser.add_argument("--from-dataset", action="store_true",
                        help="read the window from the training CSV instead of a live feed")
    parser.add_argument("--compare", action="store_true",
                        help="with --from-dataset, also show the true values, the naive "
                             "baseline and the error. Verification only -- live forecasts have "
                             "no actuals, because the period has not happened yet.")
    args = parser.parse_args(argv)

    # Logs to stderr, never stdout. stdout carries the forecast JSON and nothing else, so
    # `... | jq` and `$(...)` work. Interleaving the two made the output unparseable.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    if args.from_dataset:
        forecast, comparison = _predict_from_dataset(args.kind, args.user)
        if not args.compare:
            print(forecast.to_json())
            return 0

        combined = {**asdict(forecast), **comparison}
        for quantity in ("consumption", "production"):
            truth = combined[f"actual_{quantity}_kwh"]
            known = not pd.isna(truth)
            # A consumer's production is genuinely 0, which is a fact, not a missing value --
            # report it as 0 and only suppress the percentage, which would divide by zero.
            combined[f"actual_{quantity}_kwh"] = float(truth) if known else None
            combined[f"{quantity}_error_pct"] = (
                round(100 * (combined[f"{quantity}_kwh"] - truth) / truth, 1)
                if known and truth else None)
        print(json.dumps(combined, indent=2))
        return 0

    if not (args.readings and args.profile):
        parser.error(
            "--readings and --profile are required unless --from-dataset is used.\n"
            "  Generate a runnable pair with:\n"
            "    python tools/make_example_user.py --out examples\n"
            "  then pass --readings examples/feed.csv --profile examples/site.json")

    for label, path in (("--profile", args.profile), ("--readings", args.readings)):
        if not Path(path).exists():
            parser.error(
                f"{label} file not found: {path}\n"
                f"  These are files you supply, not defaults that ship with the project.\n"
                f"  Generate a runnable pair with: "
                f"python tools/make_example_user.py --out examples")

    profile_data = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    profile_data.setdefault("user_id", args.user)
    forecast = predict_live(
        args.kind,
        lf.UserProfile.from_mapping(profile_data),
        pd.read_csv(args.readings, parse_dates=["timestamp"]),
        provider=weather.get_provider(args.provider),
    )
    print(forecast.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
