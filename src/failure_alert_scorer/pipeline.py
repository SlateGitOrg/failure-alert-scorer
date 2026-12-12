"""Orchestration: simulate, label, featurise, train both models, evaluate on events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from failure_alert_scorer import model as model_mod
from failure_alert_scorer.cost import (
    CostModel,
    CurvePoint,
    choose_threshold,
    cost_curve,
    default_grid,
)
from failure_alert_scorer.events import (
    HOURS_PER_MONTH,
    EventConfig,
    EventMetrics,
    episodes_from_alerts,
    event_metrics,
)
from failure_alert_scorer.features import build_features
from failure_alert_scorer.labels import (
    LabelConfig,
    eligible_mask,
    label_rows,
    window_train_mask,
)
from failure_alert_scorer.model import MODEL_NAMES, Split
from failure_alert_scorer.simulate import STEP_HOURS, Fleet, FleetConfig, simulate_fleet

LABEL_FOR_MODEL = {"window": "label_window", "next24h": "fails_within_24h"}
AUC_LABELS = ("24h", "window")


@dataclass
class Run:
    """A trained pipeline with scored rows, ready for event-level evaluation."""

    fleet: Fleet
    labels: pd.DataFrame
    features: pd.DataFrame
    split: Split
    label_config: LabelConfig
    event_config: EventConfig
    models: dict
    scored: pd.DataFrame
    train_rows: dict[str, int]
    train_positives: dict[str, int]

    # ---- row-level -------------------------------------------------------------------------
    def period_mask(self, period: str) -> np.ndarray:
        lo, hi = self.split.bounds(period)
        hour = self.scored["hour"].to_numpy()
        return (hour >= lo) & (hour < hi)

    def row_auc(self, model: str, label: str, period: str = "test") -> float:
        """Row-level ROC AUC of ``model`` on the ``"24h"`` or ``"window"`` label."""
        keep = self.period_mask(period) & self.scored["eligible"].to_numpy()
        if label == "window":
            keep &= window_train_mask(self.scored)
            y = self.scored["label_window"].to_numpy()
        elif label == "24h":
            y = self.scored["fails_within_24h"].to_numpy()
        else:
            raise ValueError(f"unknown label {label!r}")
        return float(roc_auc_score(y[keep], self.scored[f"score_{model}"].to_numpy()[keep]))

    # ---- event-level -----------------------------------------------------------------------
    def evaluate(self, model: str, threshold: float, period: str = "test") -> EventMetrics:
        """Event metrics for ``period`` at ``threshold``.

        The test period also looks back ``lead_max`` into validation rows (never trained on) so
        failures just after the boundary keep their whole actionable window. The validation
        period has no look-back because the rows before it were trained on.
        """
        lo, hi = self.split.bounds(period)
        ctx = lo - self.event_config.lead_max if period == "test" else lo
        hour = self.scored["hour"].to_numpy()
        eligible = self.scored["eligible"].to_numpy()
        score = self.scored[f"score_{model}"].to_numpy()
        pick = (hour >= ctx) & (hour < hi) & eligible & (score >= threshold)
        alerts = pd.DataFrame(
            {
                "asset_id": self.scored["asset_id"].to_numpy()[pick],
                "hour": hour[pick],
            }
        )
        episodes = episodes_from_alerts(alerts, self.event_config.refractory)
        months = float(((hour >= lo) & (hour < hi) & eligible).sum()) * STEP_HOURS
        months /= HOURS_PER_MONTH
        return event_metrics(
            episodes, self.fleet.failures, months, self.event_config, period=(lo, hi)
        )

    def budget_threshold(
        self, model: str, budget: float, period: str = "test", grid: np.ndarray | None = None
    ) -> float:
        """Lowest grid threshold whose false episodes per 100 asset-months are <= ``budget``."""
        for t in default_grid() if grid is None else grid:
            if self.evaluate(model, float(t), period).false_per_100_asset_months <= budget:
                return float(t)
        return float(default_grid()[-1])

    def cost_curve(
        self, model: str, period: str = "valid", costs: CostModel | None = None
    ) -> list[CurvePoint]:
        return cost_curve(lambda t: self.evaluate(model, t, period), default_grid(), costs)

    def optimal_threshold(self, model: str, costs: CostModel | None = None) -> CurvePoint:
        """Cost-minimising threshold chosen on validation."""
        return choose_threshold(self.cost_curve(model, "valid", costs))


def run_pipeline(
    config: FleetConfig | None = None,
    label_config: LabelConfig | None = None,
    event_config: EventConfig | None = None,
) -> Run:
    cfg = config or FleetConfig()
    lcfg = label_config or LabelConfig()
    ecfg = event_config or EventConfig(lead_min=lcfg.lead_min, lead_max=lcfg.lead_max)
    fleet = simulate_fleet(cfg)
    labels = label_rows(fleet.readings, fleet.failures, lcfg)
    features = build_features(fleet.readings, fleet.services)
    split = Split.for_days(cfg.days)

    period = split.period_of(labels["hour"].to_numpy())
    is_train = period == "train"
    eligible = eligible_mask(labels)
    masks = {"window": is_train & window_train_mask(labels), "next24h": is_train & eligible}

    models, scores = {}, {}
    rows, positives = {}, {}
    for name in MODEL_NAMES:
        y = labels[LABEL_FOR_MODEL[name]].to_numpy()
        keep = masks[name]
        models[name] = model_mod.fit(features[keep], y[keep])
        scores[name] = model_mod.score(models[name], features)
        rows[name], positives[name] = int(keep.sum()), int(y[keep].sum())

    scored = labels.copy()
    scored["period"] = period
    scored["eligible"] = eligible
    for name in MODEL_NAMES:
        scored[f"score_{name}"] = scores[name]
    return Run(fleet, labels, features, split, lcfg, ecfg, models, scored, rows, positives)
