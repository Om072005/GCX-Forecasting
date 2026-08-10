"""Accuracy for LSTM-v2, per split and per weather source. Every metric is reported in kWh.

The production head trains on kWh per kWp, but nothing here reports that: predictions are
multiplied by each user's installed capacity before a single metric is computed, and compared
against the raw ``target_prod_*`` kWh columns. So MAE, RMSE and the baseline are all in the
unit a bill is written in.

**Skill is the metric that decides.** ``1 - model_MAE / baseline_MAE``, where the baseline is a
one-line rule reconstructed from the input window. Household energy is strongly persistent, so
that rule is a serious competitor: v1 had a head post 97.58% accuracy and still *lose* to it.
Accuracy quoted without skill overstates the model. MAPE is never used -- solar is exactly zero
every night, so it divides by zero.

Three axes, all independent:

``--splits``
    ``train`` shows what the model learned on data it has already seen; ``test`` shows what it
    does on data it has not. The gap between them is overfitting, and it is only visible if both
    are scored.

``--realistic-forecasts``
    The CSV's forecast columns are perfect-prog -- built by shifting *observed* weather backwards
    -- so by default the test numbers assume perfect foreknowledge of the weather. This injects
    the same lead-time-scaled error training used, which is closer to live serving.

``--weather-source google``
    Rebuilds every irradiance-derived feature the way ``weather.GoogleWeatherProvider`` would,
    from cloud cover instead of measured GHI. Targets are untouched, so the drop against the
    default run is exactly what the provider substitution costs. See ``src/provider_parity.py``.

    python -m src.evaluate                                        # test split, archive weather
    python -m src.evaluate --splits train validation test          # the overfitting picture
    python -m src.evaluate --weather-source google --splits test    # the API-integration cost
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config as cfg, dataset as v2ds, provider_parity, units
from .predict import load_model, load_preprocessors, load_production_specialist

logger = logging.getLogger(__name__)

INFERENCE_BATCH = 2048
DEFAULT_SPLITS = ("train", "validation", "test")


def metrics(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> dict:
    """MAE, RMSE, R2, WAPE, accuracy and skill for one head, all in kWh."""
    error = predicted - actual
    mae = float(np.abs(error).mean())
    base_mae = float(np.abs(baseline - actual).mean())
    total = float(np.abs(actual).sum())
    variance = float(((actual - actual.mean()) ** 2).sum())

    wape = float(np.abs(error).sum() / total) if total > 0 else float("nan")
    return {
        "n": int(len(actual)),
        "mae_kwh": round(mae, 4),
        "rmse_kwh": round(float(np.sqrt((error ** 2).mean())), 4),
        "r2": round(float(1 - (error ** 2).sum() / variance), 4) if variance > 0 else None,
        "wape_pct": round(wape * 100, 3),
        "accuracy_pct": round((1 - wape) * 100, 3),
        "baseline_mae_kwh": round(base_mae, 4),
        "skill": round(float(1 - mae / base_mae), 4) if base_mae > 0 else None,
        "beats_baseline": bool(base_mae > 0 and mae < base_mae),
    }


def window_baselines(kind: str, part: pd.DataFrame, starts: np.ndarray,
                     rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Naive forecasts in kWh, reconstructed from each window's own history.

    day  = the last 24 h summed; week = the last 168 h summed;
    month = the window's mean hourly rate extended over 720 h.
    """
    window = cfg.MODELS[kind]["window"]
    consumption = part["energy_consumed_kwh"].to_numpy(dtype=np.float64)
    production = part["solar_generation_kwh"].to_numpy(dtype=np.float64)
    cumulative_c = np.concatenate([[0.0], np.cumsum(consumption)])
    cumulative_p = np.concatenate([[0.0], np.cumsum(production)])

    def trailing(cumulative: np.ndarray, hours: int) -> np.ndarray:
        end = starts + window
        return cumulative[end] - cumulative[end - hours]

    if kind == "day":
        return trailing(cumulative_c, 24), trailing(cumulative_p, 24)
    if kind == "week":
        return trailing(cumulative_c, 168), trailing(cumulative_p, 168)

    hours = cfg.MODELS["month"]["horizon_hours"]
    return (trailing(cumulative_c, window) / window * hours,
            trailing(cumulative_p, window) / window * hours)


def infer(model, dataset, device: torch.device) -> np.ndarray:
    """Scaled predictions for every window, in dataset order."""
    loader = DataLoader(dataset, batch_size=INFERENCE_BATCH, shuffle=False, num_workers=0)
    outputs = []
    with torch.no_grad():
        for x, _, _ in loader:
            outputs.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(outputs)


def score_split(kind: str, split: str, frame: pd.DataFrame, model, bundle: tuple,
                device: torch.device, realistic_forecasts: bool = False,
                by_month: bool = False) -> dict:
    """Both heads' metrics for one model on one split, in kWh.

    ``by_month`` adds a per-calendar-month breakdown. A single split-level number hides the
    regime that actually matters here: Mumbai solar output swings 3.6x between April and July,
    and a split that spans one season reports that season, not the year. The breakdown is the
    cheapest way to see where in the year a head is weak -- it needs no retraining, only a
    second pass over predictions already computed.
    """
    scaler, encoder, order, target_scaler = bundle
    datasets = v2ds.prepare(kind, frame, scaler, encoder, order, target_scaler,
                            splits=(split,),
                            noise_splits=(split,) if realistic_forecasts else ())
    windows = datasets[split]
    part = frame[frame["split"] == split].reset_index(drop=True)

    raw = infer(model, windows, device)
    # Score the production head from the specialist when one exists, so the reported metrics
    # describe what serving actually returns rather than the main model's discarded head.
    specialist = load_production_specialist(kind, order, device)
    raw_production = infer(specialist[0], windows, device)[:, 1] if specialist else raw[:, 1]
    rows = windows.target_rows
    scalers = target_scaler[kind]
    suffix = "day24" if kind == "day" else kind

    # --- consumption: already kWh once inverse-scaled -----------------------------------
    # Floored at zero to match what serving returns -- see units.clip_non_negative. Production is
    # floored inside production_kwh_from_prediction.
    cons_pred = units.clip_non_negative(units.inverse_scale(raw[:, 0], scalers["consumption"]))
    cons_actual = part[f"target_{suffix}"].to_numpy()[rows]

    # --- production: per-kWp -> kWh, then the consumer guard ----------------------------
    capacity = part["panel_capacity_kw"].to_numpy()[rows]
    is_prosumer = (part["user_type"].to_numpy()[rows] == "PROSUMER")
    prod_pred = units.production_kwh_from_prediction(
        units.inverse_scale(raw_production, scalers["production"]), capacity, is_prosumer)
    prod_actual = part[f"target_prod_{suffix}"].to_numpy()[rows]

    base_cons, base_prod = window_baselines(kind, part, windows.starts, rows)

    scores = {
        "windows": int(len(rows)),
        "prosumer_windows": int(is_prosumer.sum()),
        f"cons_{kind}": metrics(cons_actual, cons_pred, base_cons),
        # Production is scored on prosumer rows only. A consumer's actual and predicted are
        # both a definitional zero, and including ~55% such rows would inflate every accuracy
        # figure while telling you nothing about forecasting solar.
        f"prod_{kind}": metrics(prod_actual[is_prosumer], prod_pred[is_prosumer],
                                base_prod[is_prosumer]),
    }

    if by_month:
        # Bucket by the month the *forecast period starts*, i.e. the target row's timestamp.
        month = part["timestamp"].to_numpy()[rows].astype("datetime64[M]")
        scores["months"] = {}
        for label in np.unique(month):
            pick = month == label
            prosumer_pick = pick & is_prosumer
            scores["months"][str(label)] = {
                "windows": int(pick.sum()),
                f"cons_{kind}": metrics(cons_actual[pick], cons_pred[pick], base_cons[pick]),
                # A month with no prosumer windows would divide by zero in WAPE; skip it rather
                # than emit a NaN row that reads like a measurement.
                f"prod_{kind}": (metrics(prod_actual[prosumer_pick], prod_pred[prosumer_pick],
                                         base_prod[prosumer_pick])
                                 if prosumer_pick.any() else None),
            }

    return scores


def evaluate_model(kind: str, frame: pd.DataFrame, bundle: tuple, device: torch.device,
                   realistic_forecasts: bool, splits: tuple[str, ...],
                   weather_source: str, by_month: bool = False) -> dict:
    """Score one horizon across every requested split and write its JSON report."""
    order = bundle[2]
    model, checkpoint = load_model(kind, order, device)

    report = {
        "model": kind,
        "unit": "kWh",
        "production_head_trained_in": "kWh per kWp, converted to kWh for every metric here",
        # Self-describing, because two runs under different flags are not comparable and a bare
        # JSON file on someone's desk gives no hint which one it is.
        "weather_source": weather_source,
        "production_specialist": cfg.PROD_MODEL_FILE[kind].exists(),
        "forecast_columns": ("noise-injected (live-serving realism)" if realistic_forecasts
                             else "perfect-prog (optimistic vs live serving)"),
        "horizon_hours": cfg.MODELS[kind]["horizon_hours"],
        "window_hours": cfg.MODELS[kind]["window"],
        "best_val_loss": checkpoint.get("best_val_loss"),
        "best_epoch": checkpoint.get("best_epoch"),
        "splits": {split: score_split(kind, split, frame, model, bundle, device,
                                      realistic_forecasts, by_month)
                   for split in splits},
    }

    cfg.ensure_dirs()
    # Each flag combination gets its own file. Overwriting one run's report with another's would
    # leave a file whose name says nothing about which experiment produced it.
    path = cfg.REPORT_FILE[kind]
    suffixes = ([] if weather_source == "dataset" else [weather_source]) + \
               (["noisyfcst"] if realistic_forecasts else [])
    if suffixes:
        path = path.with_name(f"{path.stem}_{'_'.join(suffixes)}{path.suffix}")
    path.write_text(json.dumps(report, indent=2))
    logger.info(f"saved {path.name}")
    return report


# =======================================================================================
# Presentation
# =======================================================================================
HEAD_ROW = ("  {split:17s} {head:12s} {mae:>9.3f} {rmse:>9.3f} {r2:>7.3f} {wape:>7.2f} "
            "{acc:>7.2f} {base:>9.3f} {skill:>+8.3f}  {verdict}")


def _print_summary(reports: list[dict], splits: tuple[str, ...]) -> None:
    line = "=" * 104
    source = reports[0]["weather_source"]
    print(f"\n{line}\n  LSTM-v2 ACCURACY  --  all values in kWh  --  weather source: {source}"
          f"\n  forecast columns: {reports[0]['forecast_columns']}\n{line}")

    for report in reports:
        print(f"\n  [{report['model']}]  window {report['window_hours']} h  ->  "
              f"horizon {report['horizon_hours']} h")
        print(f"  {'split':17s} {'head':12s} {'MAE':>9s} {'RMSE':>9s} {'R2':>7s} {'WAPE%':>7s} "
              f"{'Acc%':>7s} {'baseMAE':>9s} {'SKILL':>8s}  verdict")
        print("  " + "-" * 100)
        for split in splits:
            scores = report["splits"][split]
            for head in (f"cons_{report['model']}", f"prod_{report['model']}"):
                m = scores[head]
                print(HEAD_ROW.format(
                    split=f"{split} ({scores['windows']//1000}k)", head=head,
                    mae=m["mae_kwh"], rmse=m["rmse_kwh"],
                    r2=m["r2"] if m["r2"] is not None else float("nan"),
                    wape=m["wape_pct"], acc=m["accuracy_pct"], base=m["baseline_mae_kwh"],
                    skill=m["skill"] if m["skill"] is not None else float("nan"),
                    verdict="beats baseline" if m["beats_baseline"] else "LOSES to baseline"))

    print(f"\n{line}")
    if "train" in splits and "test" in splits:
        print("  TRAIN vs TEST -- accuracy points lost from seen to unseen data (overfit gap)")
        print("  " + "-" * 100)
        for report in reports:
            for head in (f"cons_{report['model']}", f"prod_{report['model']}"):
                tr = report["splits"]["train"][head]["accuracy_pct"]
                te = report["splits"]["test"][head]["accuracy_pct"]
                print(f"  {head:14s} train {tr:6.2f}%   test {te:6.2f}%   gap {tr - te:+6.2f} pt")
        print("")
    print("  Skill > 0 means the model beats a one-line rule. Quote it alongside accuracy --")
    print("  in v1 a head scored 97.58% accuracy and still lost to its baseline.")
    print(line)


def _print_seasonal(reports: list[dict], splits: tuple[str, ...]) -> None:
    """Per-calendar-month accuracy and skill, so the seasonal curve is visible.

    This is the view that decides whether a head is usable year-round. A split-level number
    averages monsoon and dry season together, or -- worse, as with the test split here -- covers
    only one of them.
    """
    line = "=" * 104
    print(f"\n{line}\n  SEASONAL BREAKDOWN  --  accuracy % and skill, by forecast-period month"
          f"\n{line}")
    for report in reports:
        kind = report["model"]
        print(f"\n  [{kind}]")
        print(f"  {'month':9s} {'split':11s} {'windows':>8s} "
              f"{'cons Acc%':>10s} {'cons SKILL':>11s} {'prod Acc%':>10s} {'prod SKILL':>11s}")
        print("  " + "-" * 100)
        for split in splits:
            for label, scores in sorted(report["splits"][split].get("months", {}).items()):
                cons = scores[f"cons_{kind}"]
                prod = scores[f"prod_{kind}"]
                prod_acc = f"{prod['accuracy_pct']:>10.2f}" if prod else f"{'-':>10s}"
                prod_skill = f"{prod['skill']:>+11.3f}" if prod and prod["skill"] is not None \
                    else f"{'-':>11s}"
                # A losing head is the thing to spot at a glance, so mark it rather than
                # leaving the reader to compare signs across four columns.
                losers = [n for n, m in (("cons", cons), ("prod", prod))
                          if m and not m["beats_baseline"]]
                # Exact counts, not thousands. Rounding hid that December carries only 720 of
                # 42,480 test windows -- the NaN contract drops the last 720 h per user, so the
                # test split is effectively October and November alone.
                print(f"  {label:9s} {split:11s} {scores['windows']:>8,} "
                      f"{cons['accuracy_pct']:>10.2f} {cons['skill']:>+11.3f} "
                      f"{prod_acc} {prod_skill}"
                      + (f"   LOSES: {'+'.join(losers)}" if losers else ""))
    print(f"\n{line}")
    print("  Mumbai monsoon is roughly June-September; solar output there is about a third of")
    print("  the April peak. A head that only holds up outside those months is not year-round.")
    print(line)


def _print_input_error(summary: dict) -> None:
    print("\n  WEATHER INPUT ERROR -- how far Google's reconstructed features sit from the")
    print("  ERA5 archive features the models were trained on (daylight hours for irradiance)")
    print("  " + "-" * 100)
    print(f"  {'feature':28s} {'archive':>12s} {'google':>12s} {'MAE':>12s} {'WAPE%':>9s}")
    for column, stats in summary.items():
        wape = stats["wape_pct"]
        print(f"  {column:28s} {stats['archive_mean']:>12.3f} {stats['google_mean']:>12.3f} "
              f"{stats['mae']:>12.3f} "
              f"{(wape if wape is not None else float('nan')):>9.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate LSTM-v2 per split and per weather source, in kWh.")
    parser.add_argument("--models", nargs="+", choices=list(cfg.MODELS))
    parser.add_argument("--splits", nargs="+", choices=["train", "validation", "test"],
                        default=list(DEFAULT_SPLITS))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--weather-source", choices=["dataset", "google"], default="dataset",
                        help="'dataset' scores the ERA5 archive weather the models were trained "
                             "on. 'google' rebuilds every irradiance-derived feature from cloud "
                             "cover the way the live Google provider must, leaving targets "
                             "untouched -- the drop is what the provider substitution costs.")
    parser.add_argument("--by-month", action="store_true",
                        help="add a per-calendar-month breakdown. Needs no retraining and is the "
                             "only view that shows whether a head holds up through the monsoon "
                             "as well as the dry season.")
    parser.add_argument("--realistic-forecasts", action="store_true",
                        help="inject forecast error into the scored splits too, so the numbers "
                             "reflect live serving rather than perfect foreknowledge of the "
                             "weather. Run both; the gap is what a real forecast costs you.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"device {device} | splits {args.splits} | weather {args.weather_source}")

    frame = v2ds.load_frame()
    input_error = None
    if args.weather_source == "google":
        simulated = provider_parity.apply_google_weather(frame)
        input_error = provider_parity.reconstruction_error(frame, simulated)
        frame = simulated

    bundle = load_preprocessors()
    splits = tuple(args.splits)
    reports = [evaluate_model(kind, frame, bundle, device, args.realistic_forecasts, splits,
                              args.weather_source, args.by_month)
               for kind in (args.models or list(cfg.MODELS))]

    _print_summary(reports, splits)
    if args.by_month:
        _print_seasonal(reports, splits)
    if input_error:
        _print_input_error(input_error)
        print("\n  Not simulated: precip_probability_pct, thunderstorm_probability_pct and")
        print("  visibility_km were derived when the training data was built and would arrive as")
        print("  genuine Google values. No ground truth exists to substitute, so the gap above")
        print("  excludes them.")
    if args.realistic_forecasts:
        print("\n  NOTE: forecast error was injected, so these are live-serving numbers, not "
              "perfect-prog ones.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
