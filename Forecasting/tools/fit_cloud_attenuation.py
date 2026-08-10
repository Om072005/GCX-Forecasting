"""Fit the cloud-cover -> GHI attenuation coefficients used by irradiance-less providers.

``physics.ghi_from_cloud_cover`` is the only way to get irradiance out of the Google Weather API,
which reports cloud cover and nothing optical. The textbook Kasten-Czeplak coefficients are a
global fit; this refits them against the training split's own paired (cloud cover, measured GHI,
clear-sky GHI) rows, which removes a large positive bias over Mumbai.

Fits on the **train** split only, and on *unique weather rows* -- one ERA5 series is shared by up
to 32 users, so fitting the raw frame would give dense localities 32 votes each.

    python tools/fit_cloud_attenuation.py
    python tools/fit_cloud_attenuation.py --split validation   # sanity-check the fit holds

Prints the coefficients to paste into ``physics.CLOUD_ATTENUATION_A/B``. Deliberately does not
edit the module: a constant that changes serving behaviour should be a reviewed diff.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as cfg, physics                                # noqa: E402

FIT_COLUMNS = ["cloud_cover_pct", "solar_irradiance_w_m2", "clear_sky_ghi_w_m2",
               "solar_elevation_deg", "dni_w_m2", "dhi_w_m2", "split"]

A_GRID = np.arange(0.40, 0.99, 0.01)
B_GRID = np.arange(0.40, 5.01, 0.05)


def load_unique_daylight(split: str) -> pd.DataFrame:
    dtypes = {c: np.float32 for c in FIT_COLUMNS if c != "split"}
    frame = pd.read_csv(cfg.TRAINING_CSV, usecols=FIT_COLUMNS, dtype=dtypes)
    daylight = frame[(frame.solar_elevation_deg > 0) & (frame.split == split)]
    unique = daylight.drop_duplicates(
        subset=["cloud_cover_pct", "clear_sky_ghi_w_m2", "solar_elevation_deg",
                "solar_irradiance_w_m2"])
    print(f"{split}: {len(daylight):,} daylight rows -> {len(unique):,} unique weather rows")
    return unique


def score(fraction, clear, ghi, a: float, b: float) -> tuple[float, float]:
    predicted = np.maximum(clear * (1 - a * fraction ** b), 0.0)
    return float(np.abs(predicted - ghi).mean()), float((predicted - ghi).mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    args = parser.parse_args(argv)

    data = load_unique_daylight(args.split)
    fraction = np.clip(data.cloud_cover_pct.to_numpy(np.float64) / 100, 0, 1)
    clear = data.clear_sky_ghi_w_m2.to_numpy(np.float64)
    ghi = data.solar_irradiance_w_m2.to_numpy(np.float64)
    elevation = data.solar_elevation_deg.to_numpy(np.float64)

    mae, bias = score(fraction, clear, ghi, 0.75, 3.4)
    print(f"  literature (a=0.75, b=3.40): GHI MAE {mae:7.3f} W/m2   bias {bias:+7.3f}")

    current = score(fraction, clear, ghi,
                    physics.CLOUD_ATTENUATION_A, physics.CLOUD_ATTENUATION_B)
    print(f"  in use     (a={physics.CLOUD_ATTENUATION_A:.2f}, "
          f"b={physics.CLOUD_ATTENUATION_B:.2f}): GHI MAE {current[0]:7.3f} W/m2   "
          f"bias {current[1]:+7.3f}")

    best_mae, best_a, best_b = min(
        (score(fraction, clear, ghi, a, b)[0], a, b) for a in A_GRID for b in B_GRID)
    _, best_bias = score(fraction, clear, ghi, best_a, best_b)
    print(f"  best fit   (a={best_a:.2f}, b={best_b:.2f}): GHI MAE {best_mae:7.3f} W/m2   "
          f"bias {best_bias:+7.3f}")

    # The Erbs split is downstream of GHI, so a better GHI does not automatically mean a better
    # DNI/DHI. Report both rather than assume.
    print("\n  downstream of the Erbs split:")
    for label, (a, b) in (("literature", (0.75, 3.4)), ("best fit", (best_a, best_b))):
        predicted = np.maximum(clear * (1 - a * fraction ** b), 0.0)
        dni, dhi = physics.erbs_decomposition(predicted, clear, elevation)
        for name, values, truth in (("dni", dni, data.dni_w_m2.to_numpy(np.float64)),
                                    ("dhi", dhi, data.dhi_w_m2.to_numpy(np.float64))):
            wape = np.abs(values - truth).sum() / np.abs(truth).sum() * 100
            print(f"    {label:11s} {name}: MAE {np.abs(values - truth).mean():7.2f} W/m2   "
                  f"WAPE {wape:5.2f}%")

    print(f"\n  -> physics.CLOUD_ATTENUATION_A = {best_a:.2f}\n"
          f"     physics.CLOUD_ATTENUATION_B = {best_b:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
