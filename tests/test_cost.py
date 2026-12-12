import numpy as np
import pytest

from failure_alert_scorer.cost import (
    CostModel,
    CurvePoint,
    choose_threshold,
    cost_curve,
    default_grid,
    total_cost,
)
from failure_alert_scorer.events import EventMetrics


def metrics(caught=0, late=0, missed=0, false=0):
    return EventMetrics(
        n_failures=caught + late + missed,
        caught=caught,
        late=late,
        missed=missed,
        false_episodes=false,
        asset_months=10.0,
        lead_median_hours=float("nan"),
        lead_p10_hours=float("nan"),
    )


def test_total_cost_uses_the_documented_prices():
    m = metrics(caught=2, late=1, missed=1, false=5)
    assert total_cost(m) == 2 * 6_000 + 25_000 + 40_000 + 5 * 1_200
    assert total_cost(m, CostModel(missed=0, late=0, false_dispatch=0, caught=1)) == 2


def test_choose_threshold_is_the_argmin_and_ties_go_higher():
    curve = [CurvePoint(0.1, 9.0), CurvePoint(0.2, 5.0), CurvePoint(0.3, 5.0), CurvePoint(0.4, 7.0)]
    assert choose_threshold(curve) == CurvePoint(0.3, 5.0)
    assert choose_threshold(curve[:2]) == CurvePoint(0.2, 5.0)
    assert choose_threshold([CurvePoint(0.5, 1.0)]).threshold == 0.5


def test_cost_curve_evaluates_every_grid_point_in_order():
    seen = []

    def evaluate(t):
        seen.append(t)
        return metrics(missed=int(round(10 * (1 - t))))

    curve = cost_curve(evaluate, [0.1, 0.5, 0.9])
    assert seen == [0.1, 0.5, 0.9]
    assert [p.cost for p in curve] == [9 * 40_000, 5 * 40_000, 1 * 40_000]


def test_default_grid_is_sorted_unique_and_inside_the_unit_interval():
    g = default_grid()
    assert (np.diff(g) > 0).all() and g.min() > 0 and g.max() < 1


def test_default_grid_resolves_both_ends_of_the_score_range():
    g = default_grid()
    assert g.max() >= 0.999
    assert (g > 0.9).sum() >= 15  # a confident model's thresholds are not squeezed into a cap
    assert (g < 0.01).sum() >= 15


@pytest.mark.parametrize("model", ["window", "next24h"])
def test_chosen_threshold_is_the_validation_argmin(run11, model):
    curve = run11.cost_curve(model, "valid")
    best = run11.optimal_threshold(model)
    assert best.cost == min(p.cost for p in curve)
    higher = [p.threshold for p in curve if p.cost == best.cost]
    assert best.threshold == max(higher)


def test_next24h_chosen_threshold_beats_half_on_test(run11):
    # The window model's validation period holds only 6 failures, so its argmin is a noisy
    # choice that need not transfer to test; the claim is asserted for next24h only (see README).
    best = run11.optimal_threshold("next24h")
    test_cost = total_cost(run11.evaluate("next24h", best.threshold, "test"))
    assert test_cost <= total_cost(run11.evaluate("next24h", 0.5, "test"))
