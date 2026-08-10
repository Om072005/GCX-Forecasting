"""HTTP serving layer -- loads every model once, then answers per-user forecasts in kWh.

v1's ``predict.py`` was a CLI wearing a request handler's clothes: it re-read a multi-hundred-MB
CSV, the checkpoint, the scalers and the encoder on *every* call. Compute was never the
bottleneck there (a forward pass measured ~8,000 windows/second); the I/O path was. So this
module loads the three checkpoints and the preprocessing artifacts once at startup and keeps
them resident. Per request the only work is a weather fetch and one forward pass.

    pip install fastapi uvicorn
    python -m uvicorn src.serve:app --host 127.0.0.1 --port 8000

    curl -X POST localhost:8000/forecast -H "content-type: application/json" -d @request.json
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from . import config as cfg, live_features as lf, predict as pred, weather

logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:                                          # pragma: no cover
    raise SystemExit(
        "The serving layer needs FastAPI: pip install fastapi uvicorn\n"
        "(src.predict works without it if you only need the CLI.)") from exc


# =======================================================================================
# Request / response contracts
# =======================================================================================
class Reading(BaseModel):
    timestamp: str
    energy_consumed_kwh: float
    solar_generation_kwh: float = 0.0


class ForecastRequest(BaseModel):
    profile: dict[str, Any] = Field(..., description="Static site attributes; see UserProfile")
    readings: list[Reading] = Field(..., description="Hourly history, oldest first. Needs "
                                                     "240 h for day, 336 h for week/month.")
    provider: str | None = Field(
        None, description="open-meteo (default), google-hybrid, or google. Bare google cannot "
                          "fill a window -- it serves 24 h of history and the window needs 336.")


# =======================================================================================
# Resident state
# =======================================================================================
class Registry:
    """Preprocessors and checkpoints, loaded once."""

    def __init__(self) -> None:
        self.bundle = pred.load_preprocessors()
        self.models: dict[str, Any] = {}
        # (main_model, production_specialist_or_None) per horizon, loaded once and handed to
        # predict_* on every request. Without this the handler reads checkpoints off disk per call.
        self.runtime: dict[str, tuple] = {}
        for kind in cfg.MODELS:
            try:
                loaded = pred.load_model(kind, self.bundle[2])
                self.models[kind] = loaded
                specialist = pred.load_production_specialist(kind, self.bundle[2])
                self.runtime[kind] = (loaded[0], specialist[0] if specialist else None)
                logger.info(f"loaded v2 {kind} checkpoint"
                            + ("  + production specialist" if specialist else ""))
            except FileNotFoundError:
                logger.warning(f"no {kind} checkpoint yet; /forecast will reject that horizon")

    def require(self, kind: str) -> None:
        if kind not in self.models:
            raise HTTPException(503, f"the {kind} model is not trained yet")


app = FastAPI(title="GreenCashX Energy Forecast v2",
              description="Per-user day/week/month forecasts. All values in kWh.",
              version="2.0")
registry: Registry | None = None


@app.on_event("startup")
def _startup() -> None:
    global registry
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    registry = Registry()


# =======================================================================================
# Endpoints
# =======================================================================================
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "unit": "kWh",
        "models_loaded": sorted(registry.models) if registry else [],
        "weather_provider": weather.get_provider().name,
        "history_required_hours": {k: lf.required_history_hours(k) for k in cfg.MODELS},
    }


@app.post("/forecast/{kind}")
def forecast(kind: str, request: ForecastRequest) -> dict:
    """One horizon for one user, in kWh."""
    if kind not in cfg.MODELS:
        raise HTTPException(404, f"unknown horizon '{kind}'; choose from {sorted(cfg.MODELS)}")
    registry.require(kind)
    return _run(kind, request)


@app.post("/forecast")
def forecast_all(request: ForecastRequest) -> dict:
    """Every horizon the user has enough history for, in kWh.

    A horizon that cannot be served is reported with its reason rather than omitted -- a
    missing number and a rejected one mean very different things to a caller.
    """
    results, rejected = {}, {}
    for kind in cfg.MODELS:
        if kind not in (registry.models if registry else {}):
            rejected[kind] = "model not trained"
            continue
        try:
            results[kind] = _run(kind, request)
        except HTTPException as exc:
            rejected[kind] = str(exc.detail)
    return {"unit": "kWh", "forecasts": results, "unavailable": rejected}


def _run(kind: str, request: ForecastRequest) -> dict:
    """Shared request path: validate, build the window, predict, convert to kWh."""
    try:
        profile = lf.UserProfile.from_mapping(request.profile)
    except TypeError as exc:
        raise HTTPException(422, f"invalid profile: {exc}") from exc

    readings = pd.DataFrame([r.model_dump() for r in request.readings])

    try:
        result = pred.predict_live(
            kind, profile, readings,
            provider=weather.get_provider(request.provider),
            bundle=registry.bundle,
            models=registry.runtime.get(kind),
        )
    except lf.InsufficientHistory as exc:
        # 422, not 500: the request is well-formed but the data behind it cannot support a
        # trustworthy answer. Serving a zero-filled guess here is the failure v1 warned about.
        raise HTTPException(422, str(exc)) from exc
    except weather.WeatherUnavailable as exc:
        raise HTTPException(503, f"weather unavailable: {exc}") from exc
    except pred.ContractViolation as exc:
        raise HTTPException(500, f"model contract violation: {exc}") from exc

    return result.__dict__
