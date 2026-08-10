"""The forecasting network and its loss.

A single architecture serves all three horizons; the models differ only in their input window
(72 hours for day, 168 for week and month) and in what their two heads predict. Each model is
trained independently -- no weights are shared between them.

    Input (window x 47)
      -> LSTM(128) -> Dropout(0.2) -> LSTM(64) -> take last timestep
      -> Dense(64) + ReLU
      -> Linear(64 -> 2)   [consumption total, production total]

Linear outputs, because forecasting energy is continuous regression.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

DEFAULT_CONFIG: dict[str, Any] = {
    "input_dim": 47,
    "lstm1_units": 128,
    "lstm2_units": 64,
    "dense_units": 64,
    "dropout": 0.2,
    "n_targets": 2,
    "sequence_length": 168,
}


class EnergyLSTM(nn.Module):
    """Shared temporal encoder feeding a small multi-head regressor."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.config = cfg

        self.lstm1 = nn.LSTM(cfg["input_dim"], cfg["lstm1_units"], batch_first=True)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.lstm2 = nn.LSTM(cfg["lstm1_units"], cfg["lstm2_units"], batch_first=True)
        self.activation = nn.ReLU()
        self.dense = nn.Linear(cfg["lstm2_units"], cfg["dense_units"])
        self.heads = nn.Linear(cfg["dense_units"], cfg["n_targets"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, seq_len, input_dim)`` -> ``(batch, n_targets)``."""
        out, _ = self.lstm1(x)
        out = self.dropout(out)
        out, _ = self.lstm2(out)
        last = out[:, -1, :]                      # summary of the whole window
        return self.heads(self.activation(self.dense(last)))


def masked_multihead_mse(
    preds: torch.Tensor,
    targets: torch.Tensor,
    prosumer_mask: torch.Tensor,
    n_consumption: int = 1,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Per-head MSE, averaged across heads, with production masked to prosumers.

    Consumption heads (the first ``n_consumption``) train on every row. Production heads train
    on prosumer rows only: a consumer has no solar, so their production target is a constant
    zero that would otherwise dominate the head and teach it nothing.

    The masking is in the *loss*, not in the weights. The network will still emit some number
    for a consumer's production -- it is undefined, and callers must never surface it. See
    ``predict.py``, which substitutes 0.

    Returns:
        ``(total_loss, per_head_losses)``.
    """
    squared_error = (preds - targets) ** 2
    losses: list[torch.Tensor] = []

    for head in range(preds.shape[1]):
        if head < n_consumption:
            losses.append(squared_error[:, head].mean())
        else:
            denominator = prosumer_mask.sum().clamp(min=1.0)
            losses.append((squared_error[:, head] * prosumer_mask).sum() / denominator)

    return torch.stack(losses).mean(), losses


def count_parameters(model: nn.Module) -> int:
    """Trainable parameter count -- a cheap canary that the input/head shape is right."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
