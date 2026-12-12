"""Window labelling of sensor rows against a failure log.

A row at hour ``t`` is *positive* when a failure occurs at ``F`` with
``lead_min <= F - t <= lead_max``: far enough ahead to schedule a crew and order parts, close
enough to be a precursor. Rows with ``0 < F - t < lead_min`` are ``too_late``: an alert there
cannot be acted on, so they are neither positives nor negatives in training. Rows while the
machine is down and during the first 24 h after the repair are excluded altogether.

The naive label used for comparison is ``fails_within_24h``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

POSITIVE = "positive"
NEGATIVE = "negative"
TOO_LATE = "too_late"
DOWNTIME = "downtime"
POST_REPAIR = "post_repair"

TRAINABLE_WINDOW = (POSITIVE, NEGATIVE)
INELIGIBLE = (DOWNTIME, POST_REPAIR)


@dataclass(frozen=True)
class LabelConfig:
    lead_min: int = 48
    lead_max: int = 14 * 24
    naive_horizon: int = 24
    post_repair_hours: int = 24


def label_rows(
    readings: pd.DataFrame, failures: pd.DataFrame, config: LabelConfig | None = None
) -> pd.DataFrame:
    """Return one row per reading with its status and both labels.

    Columns: ``asset_id``, ``hour``, ``hours_to_failure`` (NaN when no later failure),
    ``status``, ``label_window`` and ``fails_within_24h`` (both 0/1, 0 on ineligible rows).
    """
    cfg = config or LabelConfig()
    n = len(readings)
    asset_col = readings["asset_id"].to_numpy()
    hour_col = readings["hour"].to_numpy().astype(np.int64)
    ttf = np.full(n, np.inf)
    status = np.full(n, NEGATIVE, dtype=object)
    by_asset = {a: g.sort_values("hour") for a, g in failures.groupby("asset_id")}

    for asset, idx in readings.groupby("asset_id", sort=False).indices.items():
        fails = by_asset.get(asset)
        if fails is None or fails.empty:
            continue
        f = fails["hour"].to_numpy().astype(np.int64)
        dt = fails["downtime_hours"].to_numpy().astype(np.int64)
        t = hour_col[idx]
        after = np.searchsorted(f, t, side="right")  # failures with F <= t
        nxt = f[np.minimum(after, len(f) - 1)]
        ahead = np.where(after < len(f), nxt - t, np.inf)
        prev = after - 1
        has_prev = prev >= 0
        prev_c = np.maximum(prev, 0)
        since = np.where(has_prev, t - f[prev_c], np.inf)
        down = has_prev & (since < dt[prev_c])
        post = has_prev & ~down & (since < dt[prev_c] + cfg.post_repair_hours)
        st = np.select(
            [
                down,
                post,
                ahead < cfg.lead_min,
                (ahead >= cfg.lead_min) & (ahead <= cfg.lead_max),
            ],
            [DOWNTIME, POST_REPAIR, TOO_LATE, POSITIVE],
            default=NEGATIVE,
        )
        ttf[idx] = ahead
        status[idx] = st

    eligible = ~np.isin(status, INELIGIBLE)
    out = pd.DataFrame(
        {
            "asset_id": asset_col,
            "hour": hour_col,
            "hours_to_failure": np.where(np.isfinite(ttf), ttf, np.nan),
            "status": status,
            "label_window": (status == POSITIVE).astype(np.int8),
            "fails_within_24h": (eligible & (ttf <= cfg.naive_horizon)).astype(np.int8),
        },
        index=readings.index,
    )
    return out


def eligible_mask(labels: pd.DataFrame) -> np.ndarray:
    """Rows that may raise an alert: the machine is running and past the post-repair hold."""
    return ~labels["status"].isin(INELIGIBLE).to_numpy()


def window_train_mask(labels: pd.DataFrame) -> np.ndarray:
    """Rows usable to train the window model: positives and negatives only."""
    return labels["status"].isin(TRAINABLE_WINDOW).to_numpy()
