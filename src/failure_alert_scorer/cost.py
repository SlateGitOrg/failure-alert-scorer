"""Expected cost per alert threshold and threshold selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from failure_alert_scorer.events import EventMetrics


@dataclass(frozen=True)
class CostModel:
    missed: float = 40_000.0
    late: float = 25_000.0
    false_dispatch: float = 1_200.0
    caught: float = 6_000.0


@dataclass(frozen=True)
class CurvePoint:
    threshold: float
    cost: float


def total_cost(metrics: EventMetrics, costs: CostModel | None = None) -> float:
    c = costs or CostModel()
    return (
        metrics.caught * c.caught
        + metrics.late * c.late
        + metrics.missed * c.missed
        + metrics.false_episodes * c.false_dispatch
    )


GRID_MIN, GRID_MAX = 0.0005, 0.9995


def default_grid() -> np.ndarray:
    """Logit-spaced threshold grid from 0.0005 to 0.9995.

    Scores of a rare event pile up near 0 and a confident model's near 1, so equal steps in
    log-odds resolve both ends, and the cap sits at 0.9995 rather than at a threshold that could
    pass for a tuned optimum.
    """
    logit = np.log(np.array([GRID_MIN, GRID_MAX]) / (1.0 - np.array([GRID_MIN, GRID_MAX])))
    z = np.linspace(logit[0], logit[1], 160)
    return np.unique(np.round(1.0 / (1.0 + np.exp(-z)), 5))


def cost_curve(
    evaluate: Callable[[float], EventMetrics],
    thresholds: Sequence[float],
    costs: CostModel | None = None,
) -> list[CurvePoint]:
    return [CurvePoint(float(t), total_cost(evaluate(float(t)), costs)) for t in thresholds]


def choose_threshold(curve: Sequence[CurvePoint]) -> CurvePoint:
    """Argmin of the cost curve; ties go to the higher threshold (fewer dispatches)."""
    if not curve:
        raise ValueError("empty cost curve")
    return min(curve, key=lambda p: (p.cost, -p.threshold))
