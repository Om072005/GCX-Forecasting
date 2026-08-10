"""LSTM-v2 training: identical architecture to v1, GPU-aware, lazy windows.

The network and loss are imported unchanged from ``model.py``, so any difference in results
comes from the data and features rather than the model. Everything else about the training
recipe -- Adam at 1e-3, batch 512, <=50 epochs with a 25-epoch floor, patience 8,
ReduceLROnPlateau 0.5/3, grad clip 5.0, seed 42, stride 6 -- also matches v1.

    python -m src.train --benchmark          # measure s/epoch, print an ETA, train nothing
    python -m src.train --models day
    python -m src.train                      # all three
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as cfg
from . import dataset as v2ds
from .model import EnergyLSTM, count_parameters, masked_multihead_mse

logger = logging.getLogger(__name__)


def set_seed(seed: int = cfg.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(dataset, shuffle: bool, device: torch.device) -> DataLoader:
    """Batch windows for one split.

    Workers overlap window slicing with the GPU step where the platform can fork them cheaply.
    On Windows ``cfg.DATALOADER_WORKERS`` is 0, because spawned workers each pickle their own
    copy of the ~800 MB feature matrix -- several GB of duplication that bought an out-of-memory
    crash rather than throughput. ``persistent_workers`` must follow the worker count, not the
    device, or DataLoader rejects the combination outright.
    """
    workers = cfg.DATALOADER_WORKERS if device.type == "cuda" else 0
    return DataLoader(
        dataset, batch_size=cfg.BATCH_SIZE, shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=False,
    )


def run_epoch(model, loader, optimizer, device, n_heads, train: bool, max_batches: int | None = None):
    model.train() if train else model.eval()
    total, seen = 0.0, 0
    head_totals = torch.zeros(n_heads)

    with torch.enable_grad() if train else torch.no_grad():
        for batch, (x, y, mask) in enumerate(loader):
            if max_batches is not None and batch >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)
            loss, head_losses = masked_multihead_mse(
                model(x), y, mask, n_consumption=cfg.N_CONSUMPTION_HEADS)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.MAX_GRAD_NORM)
                optimizer.step()

            size = x.size(0)
            total += loss.item() * size
            seen += size
            head_totals += torch.stack(head_losses).detach().cpu() * size

    return total / max(seen, 1), (head_totals / max(seen, 1)).tolist()


def build(kind: str, frame, artifacts, device,
          splits: tuple[str, ...] = ("train", "validation"), preset: str = "default") -> tuple:
    scaler, encoder, order, target_scaler = artifacts
    datasets = v2ds.prepare(kind, frame, scaler, encoder, order, target_scaler, splits=splits)

    model = EnergyLSTM({
        "input_dim": len(order), **cfg.model_arch(kind, preset),
        "n_targets": 2, "sequence_length": cfg.MODELS[kind]["window"],
    }).to(device)
    return datasets, model, order


def benchmark(kind: str, frame, artifacts, device, batches: int = 40) -> dict:
    """Time a fixed number of batches and extrapolate a full-training estimate."""
    set_seed()
    datasets, model, order = build(kind, frame, artifacts, device)
    loader = make_loader(datasets["train"], True, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE,
                                 weight_decay=cfg.weight_decay(kind))

    run_epoch(model, loader, optimizer, device, 2, True, max_batches=3)   # warm up kernels
    if device.type == "cuda":
        torch.cuda.synchronize()

    started = time.time()
    run_epoch(model, loader, optimizer, device, 2, True, max_batches=batches)
    if device.type == "cuda":
        torch.cuda.synchronize()
    per_batch = (time.time() - started) / batches

    n_batches = len(loader)
    epoch_s = per_batch * n_batches * 1.18          # +18% for the validation pass
    return {
        "kind": kind, "windows": len(datasets["train"]), "batches": n_batches,
        "features": len(order), "parameters": count_parameters(model),
        "s_per_batch": per_batch, "s_per_epoch": epoch_s,
        "epochs_expected": 26, "total_min": epoch_s * 26 / 60,
        "vram_mb": (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0,
    }


def diagnose_model(kind: str, frame, artifacts, device, lr: float | None = None,
                   preset: str = "default", tag: str | None = None) -> dict:
    """Trace train / validation / **test** loss per epoch. Writes no checkpoint.

    Answers one question: is a rising validation loss overfitting, or distribution shift?

    * test loss rises alongside validation  -> variance. Regularisation is the fix.
    * test loss stays flat or falls while validation rises -> the model is specialising away
      from the validation *regime*, not failing to generalise. Regularisation will not help;
      the validation season is underrepresented in training.

    That distinction matters because the two fixes cost very different amounts, and the v2
    splits are seasonal: validation is the 2024 monsoon, test is the dry October-December.
    ``week`` scores 83.95% on validation and 96.62% on test from the *same* weights, which is
    what prompted this.

    Scoring test every epoch would be improper for model *selection*. Nothing here selects on
    it: no checkpoint is written at all, and the trace is diagnostic output.
    """
    logger.info("=" * 72)
    logger.info(f"DIAGNOSTIC {kind.upper()} | tracing train/val/test loss | no checkpoint written")
    logger.info("=" * 72)

    set_seed()
    learning_rate = lr if lr is not None else cfg.learning_rate(kind)
    datasets, model, order = build(kind, frame, artifacts, device,
                                  splits=("train", "validation", "test"), preset=preset)
    logger.info(f"arch={preset} params={count_parameters(model):,} lr={learning_rate:.0e} "
                f"weight_decay={cfg.weight_decay(kind, preset)}")
    train_loader = make_loader(datasets["train"], True, device)
    val_loader = make_loader(datasets["validation"], False, device)
    test_loader = make_loader(datasets["test"], False, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=cfg.weight_decay(kind, preset))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE)

    history = {"setup": {"arch": preset, "lr": learning_rate,
                         "weight_decay": cfg.weight_decay(kind, preset),
                         "params": count_parameters(model)},
               "train_loss": [], "val_loss": [], "test_loss": [],
               "val_head_loss": [], "test_head_loss": [], "lr": []}

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        train_loss, _ = run_epoch(model, train_loader, optimizer, device, 2, True)
        val_loss, val_heads = run_epoch(model, val_loader, optimizer, device, 2, False)
        test_loss, test_heads = run_epoch(model, test_loader, optimizer, device, 2, False)
        # Stepped on validation only, exactly as in training, so the trajectory is the one the
        # real run would have followed.
        scheduler.step(val_loss)

        for key, value in [("train_loss", train_loss), ("val_loss", val_loss),
                           ("test_loss", test_loss), ("val_head_loss", val_heads),
                           ("test_head_loss", test_heads),
                           ("lr", optimizer.param_groups[0]["lr"])]:
            history[key].append(value)

        logger.info(f"epoch {epoch:02d} | train {train_loss:.5f} | val {val_loss:.5f} "
                    f"| test {test_loss:.5f} | val_prod {val_heads[1]:.5f} "
                    f"test_prod {test_heads[1]:.5f}")

        # Fixed length, not early-stopped: the point is to see the whole trajectory, including
        # the part a real run would stop before.
        if epoch >= cfg.DIAGNOSTIC_EPOCHS:
            break

    cfg.ensure_dirs()
    path = cfg.DIAGNOSTIC_FILE[kind]
    if tag:
        path = path.with_name(f"{path.stem}_{tag}{path.suffix}")
    path.write_text(json.dumps(history, indent=2))
    logger.info(f"saved {path.name} (no checkpoint touched)")
    return {"kind": kind, "epochs": len(history["val_loss"])}


def train_model(kind: str, frame, artifacts, device, specialist: bool = False) -> dict:
    """Train one horizon and write its checkpoint.

    ``specialist=True`` trains the **production specialist** for this horizon using
    ``cfg.PROD_SPECIALIST[kind]`` and writes to ``cfg.PROD_MODEL_FILE[kind]``. It is still a
    two-head network trained with the same masked loss -- only its consumption head is discarded
    at serving. Training both heads is deliberate: the shared encoder learns from the consumption
    signal too, and a single-head variant would need a separate loss path for no measured benefit.
    """
    overrides = cfg.prod_specialist(kind) if specialist else None
    if specialist and overrides is None:
        raise SystemExit(f"no production specialist is configured for '{kind}'; "
                         f"see config.PROD_SPECIALIST")

    role = "PRODUCTION SPECIALIST" if specialist else "MAIN"
    logger.info("=" * 72)
    logger.info(f"Training v2 {kind.upper()} [{role}] | window={cfg.MODELS[kind]['window']}h | "
                f"targets={cfg.MODELS[kind]['targets']} | device={device}")
    logger.info("=" * 72)

    arch = {**cfg.model_arch(kind), **(overrides.get("arch", {}) if overrides else {})}
    lr = overrides.get("learning_rate", cfg.learning_rate(kind)) if overrides         else cfg.learning_rate(kind)
    wd = overrides.get("weight_decay", cfg.weight_decay(kind)) if overrides         else cfg.weight_decay(kind)

    set_seed()
    datasets, _, order = build(kind, frame, artifacts, device)
    model = EnergyLSTM({"input_dim": len(order), **arch, "n_targets": 2,
                        "sequence_length": cfg.MODELS[kind]["window"]}).to(device)
    train_loader = make_loader(datasets["train"], True, device)
    val_loader = make_loader(datasets["validation"], False, device)

    n_params = count_parameters(model)
    logger.info(f"trainable parameters: {n_params:,} (input_dim={len(order)})")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE)
    logger.info(f"params={n_params:,} lr={lr:.0e} weight_decay={wd} dropout={arch['dropout']}")

    history = {"train_loss": [], "val_loss": [], "val_head_loss": [], "lr": [], "epoch_s": []}
    best_val, best_state, best_epoch, waited = float("inf"), None, 0, 0

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        started = time.time()
        train_loss, _ = run_epoch(model, train_loader, optimizer, device, 2, True)
        val_loss, val_heads = run_epoch(model, val_loader, optimizer, device, 2, False)
        scheduler.step(val_loss)
        elapsed = time.time() - started

        lr = optimizer.param_groups[0]["lr"]
        for key, value in [("train_loss", train_loss), ("val_loss", val_loss),
                           ("val_head_loss", val_heads), ("lr", lr), ("epoch_s", elapsed)]:
            history[key].append(value)
        logger.info(f"epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f} "
                    f"| cons {val_heads[0]:.4f} prod {val_heads[1]:.4f} "
                    f"| lr {lr:.2e} | {elapsed:.0f}s")

        if val_loss < best_val - 1e-5:
            best_val, best_epoch, waited = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.PATIENCE and epoch >= cfg.MIN_EPOCHS:
                logger.info(f"early stopping at epoch {epoch} (best {best_val:.6f} @ {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(f"restored best weights from epoch {best_epoch} (val {best_val:.6f})")

    checkpoint = {
        "state_dict": model.state_dict(),
        # Must be cfg.model_arch(kind), not the global default -- predict.load_model rebuilds the
        # network from this dict, so a per-horizon override recorded wrong here would fail to
        # load the state_dict (or worse, load a mismatched one).
        # cfg.model_arch(kind), not the global default -- predict.load_model rebuilds the network
        # from this dict, so a per-horizon override recorded wrong here would fail to load the
        # state_dict. No `preset` here: presets are a --diagnose-only experiment knob, and a real
        # checkpoint must record the config that config.py actually ships.
        "config": {"input_dim": len(order), **arch, "n_targets": 2,
                   "sequence_length": cfg.MODELS[kind]["window"]},
        "role": "production_specialist" if specialist else "main",
        "version": "v2",
        "target_names": cfg.MODELS[kind]["targets"],
        "feature_names": order,
        "n_consumption": cfg.N_CONSUMPTION_HEADS,
        "horizon": kind,
        "horizon_hours": cfg.MODELS[kind]["horizon_hours"],
        "sequence_length": cfg.MODELS[kind]["window"],
        "production_is_per_kwp": True,
        "best_val_loss": best_val, "best_epoch": best_epoch,
        "epochs_run": len(history["val_loss"]),
        "seed": cfg.SEED, "stride": cfg.STRIDE, "batch_size": cfg.BATCH_SIZE,
    }
    cfg.ensure_dirs()
    model_path = cfg.PROD_MODEL_FILE[kind] if specialist else cfg.MODEL_FILE[kind]
    history_path = cfg.PROD_HISTORY_FILE[kind] if specialist else cfg.HISTORY_FILE[kind]
    torch.save(checkpoint, model_path)
    history_path.write_text(json.dumps(history, indent=2))
    logger.info(f"saved {model_path.name}")

    return {"kind": kind, "best_val_loss": best_val, "best_epoch": best_epoch,
            "epochs_run": len(history["val_loss"]), "parameters": n_params,
            "minutes": sum(history["epoch_s"]) / 60}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train LSTM-v2.")
    parser.add_argument("--models", nargs="+", choices=list(cfg.MODELS))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--benchmark", action="store_true",
                        help="measure throughput and print an ETA without training")
    # Experiment overrides. Applied in-process only, so config.py stays the shipped default and a
    # sweep cannot leave the repo describing a setting nobody chose.
    parser.add_argument("--lr", type=float,
                        help="override LEARNING_RATE for this run (experiments)")
    parser.add_argument("--arch", choices=["default", "small"], default="default",
                        help="'small' applies the reduced-capacity preset to the models being run")
    parser.add_argument("--tag", help="suffix for the diagnostic filename, so a sweep does not "
                                      "overwrite its own earlier runs")
    parser.add_argument("--production-specialist", action="store_true",
                        help="train the per-head PRODUCTION specialist for the given horizons "
                             "(config.PROD_SPECIALIST) and write it alongside the main "
                             "checkpoint. Consumption keeps using the main model.")
    parser.add_argument("--diagnose", action="store_true",
                        help="trace train/validation/TEST loss per epoch to tell overfitting "
                             "apart from distribution shift. Writes no checkpoint, so existing "
                             "trained weights are untouched.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    cfg.ensure_dirs()
    device = pick_device(args.device)

    frame = v2ds.load_frame()
    artifacts = v2ds.fit_preprocessors(frame[frame.split == "train"])
    if not (args.benchmark or args.diagnose):
        # Refitting is deterministic, so rewriting these would be harmless -- but a diagnostic
        # run should leave every artifact on disk exactly as it found it.
        v2ds.save_preprocessors(*artifacts)

    kinds = args.models or list(cfg.MODELS)

    if args.benchmark:
        results = [benchmark(kind, frame, artifacts, device) for kind in kinds]
        _print_benchmark(results, device)
        return 0

    if args.diagnose:
        started = time.time()
        for kind in kinds:
            diagnose_model(kind, frame, artifacts, device, args.lr, args.arch, args.tag)
        logger.info(f"diagnostics complete in {(time.time() - started)/60:.1f} min; "
                    f"no checkpoints were written")
        return 0

    started = time.time()
    for kind in kinds:
        train_model(kind, frame, artifacts, device, specialist=args.production_specialist)
    logger.info(f"v2 training complete in {(time.time() - started)/60:.1f} min")
    return 0


def _print_benchmark(results: list[dict], device: torch.device) -> None:
    line = "=" * 88
    print(f"\n{line}\n  LSTM-v2 TRAINING ESTIMATE  --  device: {device}\n{line}")
    print(f"  {'model':7s} {'features':>9s} {'params':>10s} {'windows':>10s} {'batches':>8s} "
          f"{'s/batch':>8s} {'s/epoch':>8s} {'est. total':>11s}")
    print("-" * 88)
    total = 0.0
    for r in results:
        total += r["total_min"]
        print(f"  {r['kind']:7s} {r['features']:>9d} {r['parameters']:>10,} "
              f"{r['windows']:>10,} {r['batches']:>8,} {r['s_per_batch']:>8.3f} "
              f"{r['s_per_epoch']:>8.1f} {r['total_min']:>8.1f} min")
    print("-" * 88)
    print(f"  ESTIMATED TOTAL: {total:.0f} min ({total/60:.1f} h) for {len(results)} model(s)")
    if device.type == "cuda":
        print(f"  peak VRAM: {results[-1]['vram_mb']:,.0f} MB of "
              f"{torch.cuda.get_device_properties(0).total_memory/1e6:,.0f} MB")
    print("  assumes ~26 epochs each (v1 ran 28/25/26 under the same stop rule)")
    print(line)


if __name__ == "__main__":
    sys.exit(main())
