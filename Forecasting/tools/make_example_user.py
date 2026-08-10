"""Write a runnable ``site.json`` + ``feed.csv`` pair so the serving commands work immediately.

``src.predict --readings/--profile`` expects two files you supply. Nothing in the project shipped
them, so every documented per-user command failed on a missing file. This generates a valid pair.

The feed is **generated fresh each run, anchored one hour before now**, and that is not laziness:

* the forecast anchors on the last reading, so a stale file forecasts a period already past;
* the live weather fetch has to cover the window, and Open-Meteo's forecast endpoint reaches only
  92 days back, so a checked-in static CSV would silently stop working after about three months.

The consumption and generation values are **synthetic** -- a plausible daily shape, not a real
household. They exercise the pipeline; they do not make the output a real forecast. Replace with a
real meter feed before quoting a number to anyone.

    python tools/make_example_user.py --out examples
    python tools/make_example_user.py --out examples --user-type CONSUMER
    python tools/make_example_user.py --out examples --hours 240      # day model only

Then:

    python -m src.predict --kind day --user EXAMPLE-1 \
        --readings examples/feed.csv --profile examples/site.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as cfg, live_features as lf                    # noqa: E402

# 336 h covers every horizon: day needs 240, week and month need 336.
DEFAULT_HOURS = max(lf.required_history_hours(k) for k in cfg.MODELS)

MUMBAI = (19.0760, 72.8777)
PEAK_LOAD_KWH = 0.25          # amplitude of the daily consumption swing
BASE_LOAD_KWH = 0.35          # overnight floor
METER_NOISE_KWH = 0.03
SUNRISE_HOUR, SUNSET_HOUR = 6.5, 18.0


def build_profile(user_id: str, user_type: str, lat: float, lon: float) -> dict:
    """A profile whose categorical values all come from config.CATEGORICAL_VOCABULARY.

    An out-of-vocabulary value would not raise -- the encoder uses handle_unknown="ignore" and
    encodes it as all zeros -- so the forecast would return quieter and worse. Hence picking from
    the vocabulary rather than typing plausible-looking strings.
    """
    profile = {
        "user_id": user_id,
        "user_type": user_type,
        "latitude": lat, "longitude": lon,
        "household_size": 4, "sanctioned_load_kw": 5.0,
        "base_consumption_kwh": 8.4, "tariff_rate_inr": 6.5,
        "connection_type": cfg.CATEGORICAL_VOCABULARY["connection_type"][1],   # Residential
        "tariff_category": cfg.CATEGORICAL_VOCABULARY["tariff_category"][0],   # LT-1A
        "discom": cfg.CATEGORICAL_VOCABULARY["discom"][0],                     # Adani Electricity
    }
    if user_type == "PROSUMER":
        profile |= {"panel_capacity_kw": 5.0, "panel_tilt_deg": 20.0,
                    "inverter_capacity_kw": 5.0, "battery_storage_kwh": 5.0,
                    "panel_orientation": "South"}
    return profile


def build_feed(hours: int, is_prosumer: bool, capacity_kw: float, seed: int) -> pd.DataFrame:
    """A gap-free hourly feed ending one hour before now."""
    anchor = pd.Timestamp.now().floor("h") - pd.Timedelta(hours=1)
    span = pd.date_range(anchor - pd.Timedelta(hours=hours - 1), anchor, freq="h")
    hour = span.hour.to_numpy(dtype=float)          # a DatetimeIndex .hour is an Index, not array
    rng = np.random.default_rng(seed)

    consumption = np.clip(
        BASE_LOAD_KWH + PEAK_LOAD_KWH * np.sin(2 * np.pi * hour / 24)
        + rng.normal(0, METER_NOISE_KWH, len(span)), 0.05, None)

    if is_prosumer:
        daylight = (hour >= SUNRISE_HOUR) & (hour <= SUNSET_HOUR)
        shape = np.sin(np.pi * (hour - SUNRISE_HOUR) / (SUNSET_HOUR - SUNRISE_HOUR))
        generation = np.where(daylight, np.clip(shape, 0, None) * capacity_kw * 0.72, 0.0)
    else:
        generation = np.zeros(len(span))

    return pd.DataFrame({
        "timestamp": span.strftime("%Y-%m-%d %H:%M:%S"),
        "energy_consumed_kwh": consumption.round(3),
        "solar_generation_kwh": generation.round(3),
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="examples", help="directory to write into")
    parser.add_argument("--user", default="EXAMPLE-1")
    parser.add_argument("--user-type", default="PROSUMER", choices=["PROSUMER", "CONSUMER"])
    parser.add_argument("--hours", type=int, default=DEFAULT_HOURS,
                        help=f"hours of history (default {DEFAULT_HOURS}: 240 for day, "
                             f"336 for week/month)")
    parser.add_argument("--lat", type=float, default=MUMBAI[0])
    parser.add_argument("--lon", type=float, default=MUMBAI[1])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    shortest = min(lf.required_history_hours(k) for k in cfg.MODELS)
    if args.hours < shortest:
        parser.error(f"--hours {args.hours} is below the {shortest} h the day model needs; "
                     "every horizon would be rejected")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    profile = build_profile(args.user, args.user_type, args.lat, args.lon)
    feed = build_feed(args.hours, args.user_type == "PROSUMER",
                      profile.get("panel_capacity_kw", 0.0), args.seed)

    (out / "site.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    feed.to_csv(out / "feed.csv", index=False)

    servable = [k for k in cfg.MODELS if lf.required_history_hours(k) <= args.hours]
    print(f"wrote {out / 'site.json'}")
    print(f"wrote {out / 'feed.csv'}  ({len(feed)} h, {feed.timestamp.iloc[0]} .. "
          f"{feed.timestamp.iloc[-1]})")
    print(f"\nSYNTHETIC meter values -- the pipeline is real, the household is not.")
    print(f"horizons this feed can serve: {', '.join(servable)}\n")
    print(f"  python -m src.predict --kind {servable[0]} --user {args.user} \\")
    print(f"      --readings {out / 'feed.csv'} --profile {out / 'site.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
