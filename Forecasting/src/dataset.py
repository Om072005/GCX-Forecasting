"""Lazy window dataset for LSTM-v2.

v1 materialised every training window into one array. At v2 scale that array would be about
20 GB, which does not fit. This module keeps the ``(n_rows, n_features)`` matrix in memory once
(~800 MB) and cuts each window in ``__getitem__``. Peak memory drops by roughly 25x, and with
DataLoader workers the slicing overlaps the GPU step so it costs no wall-clock time.

Window semantics are unchanged from v1: a window is ``seq_len`` consecutive hours belonging to
one user, its label sits on the row immediately after, windows never span two users, and any
window whose target row contains a NaN in **any** target column is dropped.
"""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset

from . import config as cfg

logger = logging.getLogger(__name__)


# =======================================================================================
# Loading
# =======================================================================================
def load_frame() -> pd.DataFrame:
    """Read the single training CSV, caching the parsed result for later runs."""
    needed = (cfg.ID_COLUMNS + cfg.NUMERICAL_COLUMNS + cfg.NON_SCALED_COLUMNS
              + cfg.CATEGORICAL_COLUMNS + cfg.ALL_TARGET_COLUMNS)
    # The CSV was written as float32 rounded to 4 decimals, so reading it back as float32
    # loses nothing and halves a frame that would otherwise sit near 5 GB in memory.
    dtypes = {c: np.float32 for c in
              cfg.NUMERICAL_COLUMNS + cfg.NON_SCALED_COLUMNS + cfg.ALL_TARGET_COLUMNS}
    logger.info(f"reading {cfg.TRAINING_CSV.name} ({cfg.TRAINING_CSV.stat().st_size/1e6:,.0f} MB)")
    df = pd.read_csv(cfg.TRAINING_CSV, usecols=needed, dtype=dtypes,
                     parse_dates=["timestamp"], low_memory=False)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    logger.info(f"loaded {len(df):,} rows x {len(df.columns)} cols, "
                f"{df.user_id.nunique()} users")
    return df


def fit_preprocessors(train_df: pd.DataFrame) -> tuple:
    """Fit the feature scaler, one-hot encoder and target scaler on the training split only."""
    features = train_df[cfg.NUMERICAL_COLUMNS + cfg.NON_SCALED_COLUMNS
                        + cfg.CATEGORICAL_COLUMNS].copy().fillna(0)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(features[cfg.CATEGORICAL_COLUMNS])
    encoded = list(encoder.get_feature_names_out(cfg.CATEGORICAL_COLUMNS))

    scaler = StandardScaler().fit(features[cfg.NUMERICAL_COLUMNS])
    order = cfg.NUMERICAL_COLUMNS + cfg.NON_SCALED_COLUMNS + encoded

    # Consumption on every row; production on prosumer rows only, so the all-zero consumers do
    # not collapse the production scale -- the same rule v1 used, and the reason the production
    # head is masked in the loss.
    prosumer = (train_df["user_type"] == "PROSUMER").to_numpy()
    target_scaler = {}
    for kind, spec in cfg.MODELS.items():
        cons_col, prod_col = spec["targets"]
        cons = train_df[cons_col].to_numpy()
        prod = train_df[prod_col].to_numpy()
        target_scaler[kind] = {
            "consumption": StandardScaler().fit(cons[np.isfinite(cons)].reshape(-1, 1)),
            "production": StandardScaler().fit(
                prod[prosumer & np.isfinite(prod)].reshape(-1, 1)),
            "targets": spec["targets"],
        }

    logger.info(f"fitted preprocessors -> {len(order)} processed features")
    return scaler, encoder, order, target_scaler


def build_matrix(df: pd.DataFrame, scaler, encoder, order: list[str]) -> np.ndarray:
    """Raw rows -> the model-ready ``(n_rows, n_features)`` float32 matrix.

    Written block-wise into a preallocated array. The obvious one-shot version builds two
    full-size float64 intermediates before casting, which for a 2 M-row split is ~3 GB of
    transient allocation on top of the frame -- enough to fail on a 32 GB box once DataLoader
    copies are added. Blocking changes nothing about the output, only its peak memory.

    ``order`` is ``numerical + non_scaled + one-hot``, and the layout below assumes exactly
    that. It is the model contract: a checkpoint expects its inputs in this order and will
    silently consume misaligned features if it changes.
    """
    encoded = list(encoder.get_feature_names_out(cfg.CATEGORICAL_COLUMNS))
    expected = cfg.NUMERICAL_COLUMNS + cfg.NON_SCALED_COLUMNS + encoded
    if list(order) != expected:
        raise ValueError("feature order does not match numerical + non_scaled + one-hot; "
                         "the checkpoint contract assumes that layout")

    n_rows = len(df)
    n_numerical = len(cfg.NUMERICAL_COLUMNS)
    n_flags = len(cfg.NON_SCALED_COLUMNS)
    result = np.empty((n_rows, len(order)), dtype=np.float32)

    numerical = df[cfg.NUMERICAL_COLUMNS]
    flags = df[cfg.NON_SCALED_COLUMNS]
    categorical = df[cfg.CATEGORICAL_COLUMNS]

    for start in range(0, n_rows, cfg.TRANSFORM_BLOCK_ROWS):
        stop = min(start + cfg.TRANSFORM_BLOCK_ROWS, n_rows)
        block = slice(start, stop)
        # Kept as a DataFrame (upcast to float64) so the scaler sees the feature names it was
        # fitted with -- a bare array works but warns once per block.
        result[block, :n_numerical] = scaler.transform(
            numerical.iloc[block].fillna(0).astype(np.float64))
        result[block, n_numerical:n_numerical + n_flags] = (
            flags.iloc[block].fillna(0).to_numpy(dtype=np.float32))
        result[block, n_numerical + n_flags:] = encoder.transform(
            categorical.iloc[block].fillna(0))

    return result


# =======================================================================================
# Window indexing
# =======================================================================================
def user_boundaries(user_ids: np.ndarray) -> list[tuple[int, int]]:
    changes = np.where(user_ids[:-1] != user_ids[1:])[0] + 1
    edges = [0, *changes.tolist(), len(user_ids)]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def window_index(valid: np.ndarray, user_ids: np.ndarray, seq_len: int, stride: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Start rows and target rows for every kept window.

    ``valid`` marks rows whose targets are all finite. A window is kept when its target row is
    valid; the stride then subsamples the survivors, matching v1's ``post_filter`` behaviour.
    """
    starts, target_rows = [], []
    kept = 0
    for begin, end in user_boundaries(user_ids):
        if end - begin <= seq_len:
            continue
        for offset in range(end - begin - seq_len):
            row = begin + offset + seq_len
            if row >= end or not valid[row]:
                continue
            if kept % stride == 0:
                starts.append(begin + offset)
                target_rows.append(row)
            kept += 1
    return np.asarray(starts, dtype=np.int64), np.asarray(target_rows, dtype=np.int64)


class WindowDataset(Dataset):
    """Slices windows on demand instead of holding every one in memory."""

    def __init__(self, features: np.ndarray, targets: np.ndarray, mask: np.ndarray,
                 starts: np.ndarray, target_rows: np.ndarray, seq_len: int,
                 forecast_columns: dict[int, list[int]] | None = None,
                 forecast_offsets: dict[int, np.ndarray] | None = None,
                 rng_seed: int = cfg.SEED) -> None:
        self.features = features
        self.targets = targets
        self.mask = mask
        self.starts = starts
        self.target_rows = target_rows
        self.seq_len = seq_len
        self.forecast_columns = forecast_columns or {}
        self.forecast_offsets = forecast_offsets or {}
        self.rng = np.random.default_rng(rng_seed)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int):
        start = self.starts[index]
        window = self.features[start: start + self.seq_len].copy()

        # Perfect-prog forecast columns get noise so the model does not learn to trust a
        # weather forecast more than a real one deserves. Noise grows with lead time, and one
        # draw covers the whole window because a forecast error persists -- it is not iid noise.
        #
        # The perturbation is defined on the RAW value, then expressed in standardised space.
        # Scaling the standardised value directly (the pre-2026-08-25 form, `z *= 1 + e`) is not
        # a 12% error on the forecast: it is 12% of z*sigma, which shrinks to nothing exactly at
        # the feature mean, where most rows sit. For fcst_ghi_mean_24h that turned a nominal 12%
        # into roughly 5% for a typical row and 0% for an average one. Adding e * mean/scale
        # restores the intended relative magnitude at every point in the distribution.
        for horizon, columns in self.forecast_columns.items():
            scale = cfg.FORECAST_NOISE[horizon]
            error = self.rng.normal(0, scale, size=(1, len(columns)))
            window[:, columns] = (window[:, columns] * (1.0 + error)
                                  + error * self.forecast_offsets[horizon])

        row = self.target_rows[index]
        return (torch.from_numpy(window),
                torch.from_numpy(self.targets[row]),
                torch.tensor(self.mask[row], dtype=torch.float32))


# =======================================================================================
# Assembly
# =======================================================================================
def prepare(kind: str, df: pd.DataFrame, scaler, encoder, order: list[str],
            target_scaler: dict, splits: tuple[str, ...] = ("train", "validation"),
            noise_splits: tuple[str, ...] = ("train",)) -> dict[str, WindowDataset]:
    """Build a WindowDataset per split for one model.

    ``noise_splits`` names the splits that get forecast-error injection. Training needs it, or
    the model learns to trust a weather forecast more than any weather forecast deserves.
    Evaluation deliberately does **not** by default, so reported metrics are comparable with
    v1 -- but that makes them optimistic relative to live serving, where the forecast columns
    carry real error. ``evaluate --realistic-forecasts`` turns it on to measure the gap.
    """
    spec = cfg.MODELS[kind]
    seq_len = spec["window"]
    cons_col, prod_col = spec["targets"]
    scalers = target_scaler[kind]

    # Forecast column positions, grouped by lead time, for the noise injection above, plus
    # each column's mean/scale so the perturbation can be defined on the raw quantity.
    forecast_columns: dict[int, list[int]] = {24: [], 168: []}
    for name in cfg.FORECAST:
        horizon = 24 if name.endswith("_24h") else 168
        forecast_columns[horizon].append(order.index(name))
    numerical_index = {name: i for i, name in enumerate(cfg.NUMERICAL_COLUMNS)}
    forecast_offsets = {
        horizon: np.array([[scaler.mean_[numerical_index[order[c]]]
                            / scaler.scale_[numerical_index[order[c]]] for c in columns]],
                          dtype=np.float32)
        for horizon, columns in forecast_columns.items()
    }

    prosumer_idx = order.index(cfg.PROSUMER_ONEHOT_COLUMN)
    datasets = {}

    for split in splits:
        part = df[df["split"] == split]
        features = build_matrix(part, scaler, encoder, order)

        cons = part[cons_col].to_numpy(dtype=np.float64)
        prod = part[prod_col].to_numpy(dtype=np.float64)
        targets = np.stack([
            (cons - scalers["consumption"].mean_[0]) / scalers["consumption"].scale_[0],
            (prod - scalers["production"].mean_[0]) / scalers["production"].scale_[0],
        ], axis=1).astype(np.float32)

        valid = np.isfinite(part[cfg.ALL_TARGET_COLUMNS].to_numpy()).all(axis=1)
        starts, rows = window_index(valid, part["user_id"].to_numpy(), seq_len, cfg.STRIDE)
        mask = (features[:, prosumer_idx] > 0.5).astype(np.float32)

        datasets[split] = WindowDataset(
            features, targets, mask, starts, rows, seq_len,
            forecast_columns if split in noise_splits else None,
            forecast_offsets if split in noise_splits else None,
        )
        logger.info(f"[{kind}/{split}] {len(starts):,} windows | "
                    f"matrix {features.nbytes/1e6:,.0f} MB | "
                    f"prosumer_fraction {mask[rows].mean():.3f}")

    return datasets


def save_preprocessors(scaler, encoder, order, target_scaler) -> None:
    cfg.ensure_dirs()
    joblib.dump(scaler, cfg.SCALER_PKL)
    joblib.dump(encoder, cfg.ENCODER_PKL)
    joblib.dump(target_scaler, cfg.TARGET_SCALER_PKL)
    joblib.dump({"final_feature_order": order,
                 "numerical_columns": cfg.NUMERICAL_COLUMNS,
                 "non_scaled_columns": cfg.NON_SCALED_COLUMNS,
                 "categorical_columns": cfg.CATEGORICAL_COLUMNS,
                 "processed_feature_count": len(order)}, cfg.FEATURE_CONFIG_PKL)
    logger.info(f"saved v2 preprocessors -> {cfg.V2_PREPROCESSING}")
