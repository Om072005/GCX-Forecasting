"""Unit conversion and the consumer-production guard -- applied at every output boundary.

The v2 models are *trained* on kWh per kWp so that a roof size never seen in training is just
a multiplication away. But nothing outside this package should ever see a per-kWp number:
every prediction and every evaluation metric is reported in **kWh**, which is what the
stakeholder asked for and the only unit a bill or a dashboard can use.

Both conversions below are cheap. The reason they live in one module is that forgetting either
one produces a plausible-looking number rather than an error:

* forget :func:`production_to_kwh` and a 5 kWp roof is under-reported roughly five-fold;
* forget the consumer guard and the model emits undefined garbage for a household with no
  panels. v1 saw exactly this -- ``USR_C_035`` was once reported as generating 94.959 kWh.
"""

from __future__ import annotations

import numpy as np

CONSUMER_PRODUCTION_KWH = 0.0


def inverse_scale(values: np.ndarray, scaler) -> np.ndarray:
    """Undo a fitted StandardScaler on a 1-D array of predictions or targets."""
    return np.asarray(values, dtype=np.float64) * scaler.scale_[0] + scaler.mean_[0]


def clip_non_negative(values: np.ndarray) -> np.ndarray:
    """Floor predictions at zero. A meter never reads negative and a panel never consumes.

    The output layer is an unbounded ``nn.Linear`` on standardised targets, so a low-demand window
    can produce a small negative prediction. Serving already floored these inline; evaluation did
    not, which meant the reported MAE was computed on values the API would never return. Both
    paths now share this, so the metrics describe what is actually served.
    """
    return np.maximum(np.asarray(values, dtype=np.float64), 0.0)


def production_to_kwh(per_kwp: np.ndarray, panel_capacity_kw: np.ndarray) -> np.ndarray:
    """Convert a per-kWp production forecast to kWh for a given installed capacity.

    A zero or missing capacity yields zero, which is correct for a consumer and is the safe
    reading of "we do not know this roof" for anyone else.
    """
    capacity = np.nan_to_num(np.asarray(panel_capacity_kw, dtype=np.float64), nan=0.0)
    return np.asarray(per_kwp, dtype=np.float64) * np.maximum(capacity, 0.0)


def apply_consumer_guard(production_kwh: np.ndarray, is_prosumer: np.ndarray) -> np.ndarray:
    """Force production to zero wherever the user has no solar installation.

    The masking in ``masked_multihead_mse`` keeps consumer rows out of the *gradient*; it does
    not put anything meaningful in the *weights*. The network still emits a number for a
    consumer, and that number is undefined. Every serving path must re-apply this guard --
    it does not travel with the checkpoint.
    """
    return np.where(np.asarray(is_prosumer, dtype=bool),
                    np.asarray(production_kwh, dtype=np.float64),
                    CONSUMER_PRODUCTION_KWH)


def production_kwh_from_prediction(per_kwp: np.ndarray, panel_capacity_kw: np.ndarray,
                                   is_prosumer: np.ndarray) -> np.ndarray:
    """The full output path for a production head: per-kWp -> kWh -> consumer guard.

    Prefer this over calling the two steps separately; it is the reason they cannot be
    accidentally applied in the wrong order or one without the other.
    """
    return apply_consumer_guard(
        clip_non_negative(production_to_kwh(per_kwp, panel_capacity_kw)), is_prosumer)
