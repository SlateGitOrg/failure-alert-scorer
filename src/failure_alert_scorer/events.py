"""Alert episodes and event-level metrics.

An *episode* groups the alerts of one asset: an alert within ``refractory`` hours of the
episode's last alert extends it, a later alert opens a new one. For a failure at hour ``F``:

* **caught**: an episode starts in the actionable window ``[F - lead_max, F - lead_min]``;
  the lead time is ``F - start`` of the earliest such episode.
* **late**: no catch, but an episode starts in ``(F - lead_min, F)``: the alert came too late.
* **missed**: neither.

An episode that starts in ``[F - lead_max, F)`` of some failure is explained by that failure.
Every other episode is a **false episode**: a dispatch with nothing behind it. An episode that
started before the window and runs into it is false by this definition.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from failure_alert_scorer.simulate import FAILURE_CODES

HOURS_PER_MONTH = 30 * 24

EPISODE_COLUMNS = ["asset_id", "start", "end", "n_alerts"]


@dataclass(frozen=True)
class EventConfig:
    lead_min: int = 48
    lead_max: int = 14 * 24
    refractory: int = 72


@dataclass(frozen=True)
class CodeMetrics:
    n: int
    caught: int
    late: int
    missed: int

    @property
    def recall(self) -> float:
        return self.caught / self.n if self.n else float("nan")


@dataclass(frozen=True)
class EventMetrics:
    n_failures: int
    caught: int
    late: int
    missed: int
    false_episodes: int
    asset_months: float
    lead_median_hours: float
    lead_p10_hours: float
    by_code: dict[str, CodeMetrics] = field(default_factory=dict)

    @property
    def recall(self) -> float:
        return self.caught / self.n_failures if self.n_failures else float("nan")

    @property
    def late_rate(self) -> float:
        return self.late / self.n_failures if self.n_failures else float("nan")

    @property
    def miss_rate(self) -> float:
        return self.missed / self.n_failures if self.n_failures else float("nan")

    @property
    def false_per_100_asset_months(self) -> float:
        return 100.0 * self.false_episodes / self.asset_months if self.asset_months else 0.0


def group_episodes(alert_hours: Sequence[int], refractory: int = 72) -> list[tuple[int, int, int]]:
    """Group one asset's alert hours into ``(start, end, n_alerts)`` episodes."""
    episodes: list[list[int]] = []
    for h in sorted(alert_hours):
        if episodes and h - episodes[-1][1] <= refractory:
            episodes[-1][1] = h
            episodes[-1][2] += 1
        else:
            episodes.append([h, h, 1])
    return [(s, e, c) for s, e, c in episodes]


def episodes_from_alerts(alerts: pd.DataFrame, refractory: int = 72) -> pd.DataFrame:
    """Vectorised grouping of an ``asset_id``/``hour`` alert table into episodes."""
    if alerts.empty:
        return pd.DataFrame(
            {
                "asset_id": pd.Series([], dtype=object),
                "start": pd.Series([], dtype=np.int64),
                "end": pd.Series([], dtype=np.int64),
                "n_alerts": pd.Series([], dtype=np.int64),
            }
        )
    a = alerts.sort_values(["asset_id", "hour"], kind="stable")
    asset = a["asset_id"].to_numpy()
    hour = a["hour"].to_numpy().astype(np.int64)
    new = np.ones(len(a), dtype=bool)
    new[1:] = (asset[1:] != asset[:-1]) | (hour[1:] - hour[:-1] > refractory)
    starts_idx = np.flatnonzero(new)
    ends_idx = np.append(starts_idx[1:] - 1, len(a) - 1)
    return pd.DataFrame(
        {
            "asset_id": asset[starts_idx],
            "start": hour[starts_idx],
            "end": hour[ends_idx],
            "n_alerts": ends_idx - starts_idx + 1,
        }
    )


def classify_episodes(
    episodes: pd.DataFrame, failures: pd.DataFrame, config: EventConfig | None = None
) -> pd.DataFrame:
    """Add ``failure_hour`` (NaN for false episodes) and ``kind`` (caught/late/false)."""
    cfg = config or EventConfig()
    kinds = np.full(len(episodes), "false", dtype=object)
    target = np.full(len(episodes), np.nan)
    fails_by_asset = {a: g["hour"].to_numpy() for a, g in failures.groupby("asset_id")}
    starts_all = episodes["start"].to_numpy()
    for asset, idx in episodes.groupby("asset_id", sort=False).indices.items():
        f = fails_by_asset.get(asset)
        if f is None:
            continue
        gap = f[None, :] - starts_all[idx][:, None]  # (episodes, failures)
        in_window = (gap >= cfg.lead_min) & (gap <= cfg.lead_max)
        too_late = (gap > 0) & (gap < cfg.lead_min)
        has = (in_window | too_late).any(axis=1)
        # argmax picks the first (earliest) matching failure. Two failures of one asset within
        # lead_max of each other cannot occur in the simulator (the gap is at least 40 days), but
        # hand-built input can: an episode is then attributed to the earlier failure only, while
        # event_metrics still lets it catch both.
        which = (in_window | too_late).argmax(axis=1)
        caught = in_window[np.arange(len(idx)), which]
        kinds[idx[has]] = np.where(caught[has], "caught", "late")
        target[idx[has]] = f[which[has]]
    out = episodes.copy()
    out["failure_hour"] = target
    out["kind"] = kinds
    return out


def event_metrics(
    episodes: pd.DataFrame,
    failures: pd.DataFrame,
    asset_months: float,
    config: EventConfig | None = None,
    period: tuple[int, int] | None = None,
) -> EventMetrics:
    """Score episodes against failures.

    With ``period=(a, b)`` only failures with ``a <= F < b`` and episodes that start in
    ``[a, b)`` are scored; earlier episodes still count as catches for failures inside.
    """
    cfg = config or EventConfig()
    lo, hi = period if period is not None else (-np.inf, np.inf)
    in_period = failures[(failures["hour"] >= lo) & (failures["hour"] < hi)]
    starts_by_asset = {a: g["start"].to_numpy() for a, g in episodes.groupby("asset_id")}

    leads: list[float] = []
    outcome: list[str] = []
    for row in in_period.itertuples(index=False):
        starts = starts_by_asset.get(row.asset_id, np.array([], dtype=np.int64))
        gap = row.hour - starts
        caught = gap[(gap >= cfg.lead_min) & (gap <= cfg.lead_max)]
        if caught.size:
            outcome.append("caught")
            leads.append(float(caught.max()))
        elif ((gap > 0) & (gap < cfg.lead_min)).any():
            outcome.append("late")
        else:
            outcome.append("missed")

    classified = classify_episodes(episodes, failures, cfg)
    scored = classified[(classified["start"] >= lo) & (classified["start"] < hi)]
    false_episodes = int((scored["kind"] == "false").sum())

    codes = list(in_period["code"])
    by_code: dict[str, CodeMetrics] = {}
    for code in FAILURE_CODES:
        picks = [o for o, c in zip(outcome, codes, strict=True) if c == code]
        by_code[code] = CodeMetrics(
            n=len(picks),
            caught=picks.count("caught"),
            late=picks.count("late"),
            missed=picks.count("missed"),
        )
    return EventMetrics(
        n_failures=len(outcome),
        caught=outcome.count("caught"),
        late=outcome.count("late"),
        missed=outcome.count("missed"),
        false_episodes=false_episodes,
        asset_months=float(asset_months),
        lead_median_hours=float(np.median(leads)) if leads else float("nan"),
        lead_p10_hours=float(np.percentile(leads, 10)) if leads else float("nan"),
        by_code=by_code,
    )
