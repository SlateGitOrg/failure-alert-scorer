"""Seeded synthetic fleet of industrial air compressors.

Every asset reports six sensors every 4 hours. Wear grows between planned services and resets at
each service. Three failure modes are injected with known precursors:

* BEARING: vibration and bearing temperature drift upward for 8-20 days before the failure,
  then run away during the last 24 hours.
* SEAL: discharge pressure decays for 3-6 days before the failure, then drops sharply in the
  last 24 hours.
* ELECTRICAL: no precursor at all; the motor current spikes only in the final 8 hours.

After a failure the machine is down for 2-4 days (sensors read NaN) and a repair service resets
the wear. The failure log is complete over the simulated horizon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STEP_HOURS = 4
SENSORS = (
    "vibration_rms",
    "bearing_temp",
    "discharge_pressure",
    "motor_current",
    "ambient_temp",
    "load",
)
FAILURE_CODES = ("BEARING", "SEAL", "ELECTRICAL")
WEAR_HORIZON_HOURS = 90 * 24


@dataclass(frozen=True)
class FleetConfig:
    n_assets: int = 80
    days: int = 300
    seed: int = 11
    n_bearing: int = 35
    n_seal: int = 20
    n_electrical: int = 15
    first_failure_day: int = 12
    last_failure_day: int = 292
    min_failure_gap_days: int = 40


@dataclass(frozen=True)
class Fleet:
    config: FleetConfig
    readings: pd.DataFrame
    failures: pd.DataFrame
    services: pd.DataFrame


def asset_ids(n_assets: int) -> list[str]:
    return [f"C{i + 1:03d}" for i in range(n_assets)]


def _draw_failures(rng: np.random.Generator, cfg: FleetConfig) -> list[dict]:
    """Draw failure events; failures on one asset are at least `min_failure_gap_days` apart."""
    lo = cfg.first_failure_day * 24 // STEP_HOURS
    hi = cfg.last_failure_day * 24 // STEP_HOURS
    gap = cfg.min_failure_gap_days * 24
    events: list[dict] = []
    by_asset: dict[int, list[int]] = {}
    plan = ["BEARING"] * cfg.n_bearing + ["SEAL"] * cfg.n_seal + ["ELECTRICAL"] * cfg.n_electrical
    for code in plan:
        for _ in range(2000):
            asset = int(rng.integers(0, cfg.n_assets))
            hour = int(rng.integers(lo, hi)) * STEP_HOURS
            if all(abs(hour - other) >= gap for other in by_asset.get(asset, [])):
                by_asset.setdefault(asset, []).append(hour)
                downtime = int(rng.integers(2, 5)) * 24
                events.append({"asset": asset, "hour": hour, "code": code, "downtime": downtime})
                break
        else:  # pragma: no cover - only reachable with an overfull fleet
            raise ValueError("could not place failures; use more assets or fewer failures")
    return events


def _draw_services(
    rng: np.random.Generator, cfg: FleetConfig, events: list[dict]
) -> list[tuple[np.ndarray, list[str]]]:
    """Per asset ``(service hours, kinds)``: planned every 60-90 days, repair after each failure."""
    horizon = cfg.days * 24
    out: list[tuple[np.ndarray, list[str]]] = []
    for asset in range(cfg.n_assets):
        fails = sorted((e["hour"], e["downtime"]) for e in events if e["asset"] == asset)
        last = -int(rng.integers(0, 90)) * 24
        hours, kinds = [last], ["initial"]
        pending = list(fails)
        while True:
            nxt = last + int(rng.integers(60, 91)) * 24
            if pending and pending[0][0] <= nxt:
                fail_hour, downtime = pending.pop(0)
                last = fail_hour + downtime
                kind = "repair"
            else:
                last = nxt
                kind = "planned"
            if last > horizon:
                break
            hours.append(last)
            kinds.append(kind)
        out.append((np.asarray(hours, dtype=np.int64), kinds))
    return out


def _ar1(rng: np.random.Generator, n: int, steps: int, phi: float, sigma: float) -> np.ndarray:
    out = np.empty((n, steps))
    eps = rng.normal(0.0, sigma * np.sqrt(1.0 - phi**2), (n, steps))
    state = rng.normal(0.0, sigma, n)
    for t in range(steps):
        state = phi * state + eps[:, t]
        out[:, t] = state
    return out


def simulate_fleet(config: FleetConfig | None = None) -> Fleet:
    cfg = config or FleetConfig()
    rng = np.random.default_rng(cfg.seed)
    n, steps = cfg.n_assets, cfg.days * 24 // STEP_HOURS
    hours = np.arange(steps, dtype=np.int64) * STEP_HOURS
    hod = (hours % 24).astype(float)

    events = _draw_failures(rng, cfg)
    service_plans = _draw_services(rng, cfg, events)

    wear = np.empty((n, steps))
    for a, (svc_hours, _) in enumerate(service_plans):
        last = svc_hours[np.searchsorted(svc_hours, hours, side="right") - 1]
        wear[a] = np.clip((hours - last) / WEAR_HORIZON_HOURS, 0.0, 1.3)

    season = rng.uniform(0, 2 * np.pi)
    ambient = (
        14.0
        + rng.normal(0, 1.5, (n, 1))
        + 9.0 * np.sin(2 * np.pi * hours / (365 * 24) + season)[None, :]
        + 3.0 * np.sin(2 * np.pi * (hod - 9.0) / 24.0)[None, :]
        + rng.normal(0, 0.8, (n, steps))
    )
    load = (
        rng.uniform(0.55, 0.8, (n, 1))
        + 0.12 * np.sin(2 * np.pi * (hod - 14.0) / 24.0)[None, :]
        + _ar1(rng, n, steps, 0.9, 0.05)
    )
    load = np.clip(load, 0.1, 1.0)
    dl = load - 0.65
    current = (
        rng.normal(42.0, 3.0, (n, 1)) * (1.0 + 0.6 * dl)
        + 0.15 * (ambient - 14.0)
        + rng.normal(0, 0.7, (n, steps))
    )
    pressure = (
        rng.normal(7.5, 0.15, (n, 1))
        + 0.4 * dl
        - 0.01 * (ambient - 14.0)
        + _ar1(rng, n, steps, 0.95, 0.04)
        + rng.normal(0, 0.05, (n, steps))
    )
    temp = (
        rng.normal(62.0, 3.0, (n, 1))
        + 0.5 * (ambient - 14.0)
        + 12.0 * dl
        + 3.0 * wear
        + _ar1(rng, n, steps, 0.95, 0.6)
        + rng.normal(0, 0.6, (n, steps))
    )
    vib = (
        rng.normal(2.0, 0.15, (n, 1))
        + 0.35 * wear
        + 0.4 * dl
        + _ar1(rng, n, steps, 0.97, 0.07)
        + rng.normal(0, 0.09, (n, steps))
    )

    in_downtime = np.zeros((n, steps), dtype=bool)
    for ev in events:
        a, fail, code = ev["asset"], ev["hour"], ev["code"]
        if code == "BEARING":
            start = fail - int(rng.integers(8, 21)) * 24
            amp_v, amp_t = rng.uniform(1.5, 2.5), rng.uniform(10.0, 18.0)
            sel = (hours >= start) & (hours < fail)
            frac = ((hours[sel] - start) / (fail - start)) ** 2.5
            vib[a, sel] += amp_v * frac
            temp[a, sel] += amp_t * frac
            run = np.clip((hours - (fail - 24)) / 24.0, 0.0, None) * (hours < fail)
            vib[a] += 2.5 * amp_v * run
            temp[a] += 1.5 * amp_t * run
        elif code == "SEAL":
            start = fail - int(rng.integers(3, 7)) * 24
            amp_p = rng.uniform(2.0, 3.0)
            sel = (hours >= start) & (hours < fail)
            frac = ((hours[sel] - start) / (fail - start)) ** 0.5  # front-loaded: a leak opens fast
            pressure[a, sel] -= amp_p * frac
            temp[a, sel] += 1.5 * frac
            run = np.clip((hours - (fail - 24)) / 24.0, 0.0, None) * (hours < fail)
            pressure[a] -= 1.5 * amp_p * run
        else:
            sel = (hours >= fail - 8) & (hours < fail)
            current[a, sel] *= rng.uniform(1.3, 1.5)
        in_downtime[a, (hours >= fail) & (hours < fail + ev["downtime"])] = True

    sensors = {
        "vibration_rms": vib,
        "bearing_temp": temp,
        "discharge_pressure": pressure,
        "motor_current": current,
        "ambient_temp": ambient,
        "load": load,
    }
    columns: dict[str, np.ndarray] = {
        "asset_id": np.repeat(np.asarray(asset_ids(n)), steps),
        "hour": np.tile(hours, n),
    }
    for name, values in sensors.items():
        columns[name] = np.where(in_downtime, np.nan, values).ravel()
    columns["in_downtime"] = in_downtime.ravel()
    readings = pd.DataFrame(columns)

    ids = asset_ids(n)
    failures = pd.DataFrame(
        {
            "asset_id": [ids[e["asset"]] for e in events],
            "hour": [e["hour"] for e in events],
            "code": [e["code"] for e in events],
            "downtime_hours": [e["downtime"] for e in events],
        }
    )
    failures = failures.sort_values(["hour", "asset_id"], kind="stable").reset_index(drop=True)

    rows = []
    for a, (svc_hours, kinds) in enumerate(service_plans):
        rows.extend((ids[a], int(h), k) for h, k in zip(svc_hours, kinds, strict=True))
    services = pd.DataFrame(rows, columns=["asset_id", "hour", "kind"])
    services = services.sort_values(["asset_id", "hour"], kind="stable").reset_index(drop=True)
    return Fleet(cfg, readings, failures, services)
