"""Live verification of the Google Weather API leg. Needs a real key; prints none of it.

Everything except the network call is already covered without a key. This checks the four things
only Google itself can answer:

1. **Auth and quota** -- does the key work on ``forecast/hours:lookup`` at all.
2. **Pagination** -- 168 forward hours must arrive as 7 chained pages, not a silent 24.
3. **Wind units.** ``wind.speed.value`` is unitless in the payload and depends on the account's
   units system. The training data is km/h. A m/s value is 3.6x too small and would be scaled,
   fed to the model, and quietly degrade every forecast with no error anywhere.
4. **Field coverage** -- which of ``config.WEATHER_API`` actually arrive populated vs fall back to
   the defaults in ``_flatten_google_hour``, since a default is a constant the model will read as
   real weather.

Then it forecasts one synthetic site through ``google-hybrid`` and compares against the same site
served by Open-Meteo, so the provider difference is visible on a real number.

    python tools/check_google_weather.py
    python tools/check_google_weather.py --lat 18.5204 --lon 73.8567   # Pune

Key resolution: ``GOOGLE_WEATHER_API_KEY``, else ``.secrets/google_weather_api_key``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as cfg, live_features as lf, predict, weather as wx   # noqa: E402

logger = logging.getLogger("check_google")

MUMBAI = (19.0760, 72.8777)
FORWARD_HOURS = 168

# Plausible ranges for Mumbai. A value outside these is a units or parsing problem, not weather.
SANITY = {
    "temperature_c": (5.0, 50.0),
    "humidity_pct": (5.0, 100.0),
    "cloud_cover_pct": (0.0, 100.0),
    "air_pressure_hpa": (900.0, 1080.0),
    "wind_speed_kmh": (0.0, 120.0),
    "dew_point_c": (0.0, 35.0),
    "visibility_km": (0.0, 50.0),
    "uv_index": (0.0, 14.0),
}

# Defaults _flatten_google_hour substitutes when a field is absent. Seeing one on every single
# row means Google is not sending that field and the model is reading a constant.
FALLBACKS = {"air_pressure_hpa": 1010.0, "visibility_km": 10.0}


def _synthetic_readings(kind: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """A gap-free feed ending an hour ago. Values are plausible, not real -- this checks the
    weather path, and the meter path is already verified against the dataset."""
    anchor = pd.Timestamp.now().floor("h") - pd.Timedelta(hours=1)
    hours = lf.required_history_hours(kind)
    span = pd.date_range(anchor - pd.Timedelta(hours=hours - 1), anchor, freq="h")
    rng = np.random.default_rng(0)
    hour = span.hour.to_numpy(dtype=float)      # an Index does not support .clip
    return pd.DataFrame({
        "timestamp": span,
        "energy_consumed_kwh": np.clip(0.35 + 0.25 * np.sin(2 * np.pi * hour / 24)
                                       + rng.normal(0, 0.03, len(span)), 0.05, None),
        "solar_generation_kwh": np.clip(3.6 * np.sin(np.pi * (hour - 6.5) / 11.5), 0, None),
    }), anchor


PROFILE = lf.UserProfile(
    user_id="CHECK-GOOGLE", user_type="PROSUMER", latitude=MUMBAI[0], longitude=MUMBAI[1],
    household_size=4, sanctioned_load_kw=5.0, base_consumption_kwh=8.4, tariff_rate_inr=6.5,
    connection_type="Residential", tariff_category="LT-1A", discom="Adani Electricity",
    panel_capacity_kw=5.0, panel_tilt_deg=20.0, inverter_capacity_kw=5.0,
    battery_storage_kwh=5.0, panel_orientation="South")


def check_raw_payload(lat: float, lon: float) -> pd.DataFrame:
    """Fetch forward hours straight from Google and audit the payload before any modelling."""
    provider = wx.GoogleWeatherProvider()
    print(f"  key: {wx.mask_key(provider.api_key)}   "
          f"source: {'environment' if not wx.API_KEY_FILE.exists() else 'env or .secrets file'}")

    entries = provider._fetch_all_hours(lat, lon, FORWARD_HOURS)
    print(f"\n  [1] pagination: {len(entries)}/{FORWARD_HOURS} hours "
          f"in pages of {wx.GOOGLE_PAGE_SIZE}"
          + ("  OK" if len(entries) >= FORWARD_HOURS else "  SHORT -- 168 h aggregates will be "
                                                          "NaN and the window will be rejected"))
    if not entries:
        raise SystemExit("  google returned no hours; nothing further to check")

    frame = pd.DataFrame([wx._flatten_google_hour(h) for h in entries])

    print("\n  [2] field coverage and sanity")
    print(f"      {'field':30s} {'min':>10s} {'max':>10s} {'mean':>10s}  status")
    for field in cfg.WEATHER_API:
        if field not in frame.columns:
            print(f"      {field:30s} {'-':>10s} {'-':>10s} {'-':>10s}  MISSING from payload")
            continue
        values = pd.to_numeric(frame[field], errors="coerce")
        if values.isna().all():
            print(f"      {field:30s} {'-':>10s} {'-':>10s} {'-':>10s}  non-numeric")
            continue
        status = "ok"
        if field in FALLBACKS and np.allclose(values.dropna(), FALLBACKS[field]):
            status = f"CONSTANT {FALLBACKS[field]} -- field absent, model reads a constant"
        elif field in SANITY:
            low, high = SANITY[field]
            if values.min() < low or values.max() > high:
                status = f"OUT OF RANGE (expected {low}-{high})"
        print(f"      {field:30s} {values.min():>10.2f} {values.max():>10.2f} "
              f"{values.mean():>10.2f}  {status}")

    # Wind is the one field whose units cannot be inferred from the payload, and the training
    # data is km/h. Mumbai sea breeze sits around 10-25 km/h, i.e. 3-7 m/s.
    wind = pd.to_numeric(frame["wind_speed_kmh"], errors="coerce")
    print(f"\n  [3] wind units: mean {wind.mean():.1f}, max {wind.max():.1f}")
    if wind.mean() < 4.0:
        print("      LIKELY m/s, NOT km/h. Training data is km/h -- values would be 3.6x too "
              "small.\n      Fix by requesting unitsSystem=METRIC, or multiply in "
              "_flatten_google_hour.")
    else:
        print("      consistent with km/h  OK")

    return frame


def _prefetch_google(lat: float, lon: float) -> "_Prefetched":
    """One Google fetch of the full forward span, with irradiance reconstructed."""
    provider = wx.GoogleWeatherProvider()
    start = pd.Timestamp.now().floor("h") + pd.Timedelta(hours=1)
    end = start + pd.Timedelta(hours=FORWARD_HOURS - 1)
    logger.info(f"prefetching {FORWARD_HOURS} google forecast hours "
                f"({FORWARD_HOURS // wx.GOOGLE_PAGE_SIZE + 1} pages, slow endpoint)")
    return _Prefetched(provider.hourly(lat, lon, start, end))


class _Prefetched:
    """Serve an already-fetched forecast frame, so one Google fetch covers all three horizons.

    Measured 170 s per 24 h page against the live endpoint from this network, so a 168 h forecast
    is ~20 minutes. Fetching it once per horizon would triple that for no new information -- the
    three models read the same forward weather.
    """

    name = "google (prefetched)"

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def hourly(self, lat: float, lon: float, start, end) -> pd.DataFrame:
        return wx._clip_to_span(self.frame.copy(), start, end, self.name)


def compare_providers(lat: float, lon: float) -> None:
    """Same site, same feed, both providers -- the difference is the provider's contribution."""
    # Build the feeds and load the models BEFORE the Google prefetch. The prefetch costs ~23
    # minutes against the live endpoint, and a crash in feed construction after paying that is
    # 23 minutes spent to learn something detectable in zero seconds. Cheap work first.
    feeds = {kind: _synthetic_readings(kind)[0] for kind in cfg.MODELS}
    bundle = predict.load_preprocessors()
    openmeteo = wx.OpenMeteoProvider()
    google = wx.HybridProvider(forecast=_prefetch_google(lat, lon))

    print("\n  [4] forecasts, same site and feed, both providers (kWh)")
    print(f"      {'horizon':8s} {'open-meteo cons':>17s} {'google cons':>13s} "
          f"{'open-meteo prod':>17s} {'google prod':>13s} {'prod diff':>11s}")
    for kind, readings in feeds.items():
        results = {}
        for label, provider in (("open-meteo", openmeteo), ("google", google)):
            try:
                results[label] = predict.predict_live(kind, PROFILE, readings,
                                                      provider=provider, bundle=bundle)
            except Exception as exc:                                    # noqa: BLE001
                print(f"      {kind:8s} {label} FAILED: {type(exc).__name__}: {exc}")
                results[label] = None
        a, b = results.get("open-meteo"), results.get("google")
        if a is None or b is None:
            continue
        diff = (b.production_kwh - a.production_kwh) / a.production_kwh * 100 \
            if a.production_kwh else float("nan")
        print(f"      {kind:8s} {a.consumption_kwh:>17.3f} {b.consumption_kwh:>13.3f} "
              f"{a.production_kwh:>17.3f} {b.production_kwh:>13.3f} {diff:>10.1f}%")

    print("\n      The production gap is the cloud-cover irradiance reconstruction, on one site")
    print("      and one day. For the population-level cost see SERVING.md section 5.1:")
    print("      python -m src.evaluate --splits test --weather-source google")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=MUMBAI[0])
    parser.add_argument("--lon", type=float, default=MUMBAI[1])
    parser.add_argument("--skip-forecast", action="store_true",
                        help="audit the payload only; do not load models or predict")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    if not wx.read_api_key():
        print(f"No key found.\n  Write it as the only line of: {wx.API_KEY_FILE}\n"
              f"  or set GOOGLE_WEATHER_API_KEY in the environment.")
        return 1

    print("=" * 100)
    print(f"  GOOGLE WEATHER API -- LIVE CHECK  ({args.lat}, {args.lon})")
    print("=" * 100)
    check_raw_payload(args.lat, args.lon)
    if not args.skip_forecast:
        compare_providers(args.lat, args.lon)
    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
