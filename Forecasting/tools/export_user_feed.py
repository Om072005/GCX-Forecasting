"""Export a real dataset user as ``site.json`` + ``feed.csv`` so they can be served with LIVE weather.

The problem this solves: dataset users have real meter history, but it ends **2024-12-31**, and no
live weather provider reaches that far back (Open-Meteo's forecast endpoint ~92 days, Google 24
hours). So a real user cannot be served with live weather as-is.

This exports the user's genuine consumption and generation series with the **timestamps shifted
forward** so the feed ends one hour before now, which the live providers can cover.

WHAT THIS IS AND IS NOT
-----------------------
It **is** a real per-user test of the live serving path: real load shape, real solar behaviour,
real panel capacity and tariff class, real weather fetched now.

It is **not** an accurate forecast, and the reason is not subtle. Shifting December 2024 readings
onto August 2026 weather pairs winter consumption with monsoon irradiance. The model sees a
history that never happened under the weather it is given. Use it to prove the pipeline runs
per-user against a live API; use ``--from-dataset --compare`` when you want to know whether the
model is *right*, because only that path has true values to check against.

    python tools/export_user_feed.py --user USR_P_M001
    python tools/export_user_feed.py --user USR_C_M060 --out users/USR_C_M060
    python tools/export_user_feed.py --user USR_P_M001 --no-shift    # keep real 2024 timestamps

``--no-shift`` keeps the original timestamps, which is honest but cannot be served with live
weather -- useful only if you have your own historical weather source.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import fields
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as cfg, live_features as lf                    # noqa: E402
from src.predict import _load_user_from_dataset                       # noqa: E402

FEED_COLUMNS = ["timestamp", "energy_consumed_kwh", "solar_generation_kwh"]
DEFAULT_HOURS = max(lf.required_history_hours(k) for k in cfg.MODELS)


def profile_to_dict(profile: lf.UserProfile) -> dict:
    """A JSON-safe profile. NaN is not valid JSON and a NaN panel field must become 0.0.

    Consumers carry NaN in every panel column of the training CSV, so writing the dataclass out
    raw would produce a file json.load cannot read back.
    """
    out = {}
    for field in fields(profile):
        value = getattr(profile, field.name)
        if isinstance(value, float) and math.isnan(value):
            value = 0.0
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
        else:
            value = str(value)
        out[field.name] = value
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", required=True, help="dataset user id, e.g. USR_P_M001")
    parser.add_argument("--out", help="output directory (default users/<user>)")
    parser.add_argument("--hours", type=int, default=DEFAULT_HOURS,
                        help=f"hours of history to export (default {DEFAULT_HOURS})")
    parser.add_argument("--no-shift", action="store_true",
                        help="keep the original 2024 timestamps; live weather cannot cover them")
    args = parser.parse_args(argv)

    frame, profile = _load_user_from_dataset(args.user)
    readings = frame[FEED_COLUMNS].tail(args.hours).copy()
    if len(readings) < args.hours:
        parser.error(f"{args.user} has only {len(readings)} h of history, {args.hours} requested")

    original_end = readings["timestamp"].iloc[-1]
    if not args.no_shift:
        target_end = pd.Timestamp.now().floor("h") - pd.Timedelta(hours=1)
        readings["timestamp"] = readings["timestamp"] + (target_end - original_end)

    out = Path(args.out or f"users/{args.user}")
    out.mkdir(parents=True, exist_ok=True)
    profile_data = profile_to_dict(profile)
    (out / "site.json").write_text(json.dumps(profile_data, indent=2), encoding="utf-8")
    readings.assign(timestamp=readings["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")) \
            .to_csv(out / "feed.csv", index=False)

    print(f"{args.user}: {profile_data['user_type']}, "
          f"{profile_data['panel_capacity_kw']:.1f} kW panel, "
          f"({profile_data['latitude']:.4f}, {profile_data['longitude']:.4f})")
    print(f"wrote {out / 'site.json'}")
    print(f"wrote {out / 'feed.csv'}  ({len(readings)} h, "
          f"{readings.timestamp.iloc[0]} .. {readings.timestamp.iloc[-1]})")
    print(f"  consumption {readings.energy_consumed_kwh.sum():.1f} kWh, "
          f"generation {readings.solar_generation_kwh.sum():.1f} kWh  -- REAL meter values")

    if args.no_shift:
        print("\n  --no-shift: timestamps are original. Live providers cannot reach these hours;\n"
              "  serving this will fail unless you supply your own historical weather.")
    else:
        print(f"\n  Timestamps shifted from {original_end} to {readings.timestamp.iloc[-1]}.")
        print("  Real load and solar shape, but paired with TODAY's weather -- good for testing")
        print("  the live path per-user, not for judging accuracy. Use --from-dataset --compare")
        print("  for that, since only it has true values to score against.")

    print(f"\n  G:\\LSTM\\venv\\Scripts\\python.exe -m src.predict --kind day --user {args.user} `")
    print(f"      --readings {out / 'feed.csv'} --profile {out / 'site.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
