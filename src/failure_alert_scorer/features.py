"""Per-asset rolling features computed from past rows only.

For each sensor: mean, standard deviation and least-squares slope (per day) over the trailing
24 h and 7 d windows, each *including* the current row; plus the deviation of the 24 h mean from
the asset's own baseline, the mean of the 30 days that ended 7 days earlier (so a slow drift does
not pull its own baseline along). Also hours since the last service and the instantaneous
``motor_current_spike`` (current now minus the mean of the previous 24 h).

Every feature at hour ``t`` is a function of rows with hour <= ``t`` (and of services logged at
or before ``t``); ``tests/test_features.py`` proves that by perturbing the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from failure_alert_scorer.simulate import SENSORS, STEP_HOURS

WINDOWS = {"24h": 24, "7d": 7 * 24}
BASELINE_HOURS = 30 * 24
BASELINE_LAG_HOURS = 7 * 24
SPIKE_REFERENCE_HOURS = 24


def _feature_names() -> list[str]:
    names = []
    for s in SENSORS:
        for w in WINDOWS:
            names += [f"{s}_mean_{w}", f"{s}_std_{w}", f"{s}_slope_{w}"]
        names.append(f"{s}_dev_baseline")
    return names + ["hours_since_service", "motor_current_spike"]


FEATURE_NAMES = _feature_names()


def _slope(y: pd.DataFrame, x: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    """Rolling least-squares slope of y against x (NaN rows skipped)."""
    mask = y.notna()
    xm = x.where(mask)
    n = mask.astype(float).rolling(window, min_periods=1).sum()
    sx = xm.rolling(window, min_periods=min_periods).sum()
    sy = y.rolling(window, min_periods=min_periods).sum()
    sxy = (xm * y).rolling(window, min_periods=min_periods).sum()
    sxx = (xm * xm).rolling(window, min_periods=min_periods).sum()
    den = n * sxx - sx * sx
    slope = (n * sxy - sx * sy) / den
    return slope.where(den > 1e-9)


def _steps(hours: int) -> int:
    return hours // STEP_HOURS


def _flatten(wide: pd.DataFrame) -> np.ndarray:
    """Wide (hour x asset) frame to asset-major order."""
    return wide.to_numpy().T.ravel()


def build_features(readings: pd.DataFrame, services: pd.DataFrame) -> pd.DataFrame:
    """Return the feature frame aligned (same index) with ``readings``.

    ``readings`` must hold every asset on the same regular grid of hours.
    """
    order = readings.sort_values(["asset_id", "hour"], kind="stable")
    n_assets = order["asset_id"].nunique()
    n_hours = order["hour"].nunique()
    if len(order) != n_assets * n_hours or order.duplicated(["asset_id", "hour"]).any():
        raise ValueError("readings must cover every asset at every hour exactly once")

    cols: dict[str, np.ndarray] = {}
    wide_all = {s: order.pivot(index="hour", columns="asset_id", values=s) for s in SENSORS}
    any_wide = next(iter(wide_all.values()))
    days = pd.DataFrame(
        np.repeat((any_wide.index.to_numpy() / 24.0)[:, None], n_assets, axis=1),
        index=any_wide.index,
        columns=any_wide.columns,
    )
    baseline_rows, lag_rows = _steps(BASELINE_HOURS), _steps(BASELINE_LAG_HOURS)
    for s, y in wide_all.items():
        means = {}
        for label, hours in WINDOWS.items():
            w = _steps(hours)
            mp = max(3, w // 2)
            means[label] = y.rolling(w, min_periods=mp).mean()
            cols[f"{s}_mean_{label}"] = _flatten(means[label])
            cols[f"{s}_std_{label}"] = _flatten(y.rolling(w, min_periods=mp).std())
            cols[f"{s}_slope_{label}"] = _flatten(_slope(y, days, w, mp))
        baseline = y.rolling(baseline_rows, min_periods=baseline_rows // 3).mean().shift(lag_rows)
        cols[f"{s}_dev_baseline"] = _flatten(means["24h"] - baseline)

    current = wide_all["motor_current"]
    ref = _steps(SPIKE_REFERENCE_HOURS)
    previous = current.rolling(ref, min_periods=ref // 2).mean().shift(1)
    cols["motor_current_spike"] = _flatten(current - previous)

    hours = any_wide.index.to_numpy().astype(np.int64)
    since = np.full((n_assets, len(hours)), np.nan)
    svc_by_asset = {a: g["hour"].to_numpy() for a, g in services.groupby("asset_id")}
    for i, asset in enumerate(any_wide.columns):
        svc = np.sort(svc_by_asset.get(asset, np.array([], dtype=np.int64)))
        pos = np.searchsorted(svc, hours, side="right") - 1
        valid = pos >= 0
        since[i, valid] = hours[valid] - svc[pos[valid]]
    cols["hours_since_service"] = since.ravel()

    feats = pd.DataFrame({name: cols[name] for name in FEATURE_NAMES}, index=order.index)
    return feats.reindex(readings.index)
