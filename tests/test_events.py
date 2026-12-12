import numpy as np
import pandas as pd

from failure_alert_scorer.events import (
    EventConfig,
    classify_episodes,
    episodes_from_alerts,
    event_metrics,
    group_episodes,
)


def test_episode_fixture_three_episodes():
    eps = group_episodes([0, 4, 8, 100, 104, 300], refractory=72)
    assert [(s, e) for s, e, _ in eps] == [(0, 8), (100, 104), (300, 300)]
    assert [c for *_, c in eps] == [3, 2, 1]


def test_refractory_boundary_is_inclusive():
    assert len(group_episodes([0, 72], 72)) == 1  # exactly 72 h later extends
    assert len(group_episodes([0, 76], 72)) == 2
    assert len(group_episodes([0, 72, 144, 216], 72)) == 1  # chains keep extending


def test_unsorted_alerts_and_empty_input():
    assert group_episodes([300, 0, 8, 4], 72)[0][:2] == (0, 8)
    assert group_episodes([], 72) == []


def test_vectorised_grouping_matches_reference_and_splits_by_asset():
    alerts = pd.DataFrame(
        {"asset_id": ["B", "A", "A", "A", "B", "A"], "hour": [0, 0, 4, 8, 4, 300]}
    )
    eps = episodes_from_alerts(alerts, 72)
    assert eps.to_dict("records") == [
        {"asset_id": "A", "start": 0, "end": 8, "n_alerts": 3},
        {"asset_id": "A", "start": 300, "end": 300, "n_alerts": 1},
        {"asset_id": "B", "start": 0, "end": 4, "n_alerts": 2},
    ]
    assert len(episodes_from_alerts(alerts.iloc[:0])) == 0


FAILS = pd.DataFrame(
    {
        "asset_id": ["A", "B", "C"],
        "hour": [1000, 2000, 3000],
        "code": ["BEARING", "SEAL", "ELECTRICAL"],
        "downtime_hours": [48, 48, 48],
    }
)


def episodes(rows):
    return pd.DataFrame(rows, columns=["asset_id", "start", "end", "n_alerts"])


def test_event_metric_fixture():
    eps = episodes(
        [
            ("A", 1000 - 120, 1000 - 100, 5),  # caught 5 days ahead
            ("B", 2000 - 20, 2000 - 8, 4),  # caught 20 h ahead: late
            ("D", 500, 520, 3),  # false
            ("A", 5000, 5004, 2),  # false (A's next failure is not in the log)
        ]
    )
    m = event_metrics(eps, FAILS, asset_months=10.0)
    assert (m.n_failures, m.caught, m.late, m.missed) == (3, 1, 1, 1)
    assert m.recall == m.late_rate == m.miss_rate == 1 / 3
    assert m.false_episodes == 2
    assert m.false_per_100_asset_months == 20.0
    assert m.lead_median_hours == 120.0 and m.lead_p10_hours == 120.0


def test_window_edges_catch_at_exactly_48_h_but_not_44_h():
    eps = episodes(
        [
            ("A", 1000 - 48, 1000 - 48, 1),
            ("B", 2000 - 44, 2000 - 44, 1),
            ("C", 3000 - 336, 3000 - 336, 1),
        ]
    )
    m = event_metrics(eps, FAILS, 1.0)
    assert (m.caught, m.late, m.missed) == (2, 1, 0)
    assert m.false_episodes == 0


def test_episode_before_the_window_is_false_and_the_failure_missed():
    eps = episodes([("A", 1000 - 340, 1000 - 10, 80)])
    m = event_metrics(eps, FAILS, 1.0)
    assert (m.caught, m.late, m.missed) == (0, 0, 3)
    assert m.false_episodes == 1


def test_caught_episode_wins_over_a_later_late_one_and_lead_uses_the_earliest():
    eps = episodes([("A", 1000 - 200, 1000 - 190, 3), ("A", 1000 - 20, 1000 - 12, 3)])
    m = event_metrics(eps, FAILS, 1.0)
    assert (m.caught, m.late) == (1, 0)
    assert m.lead_median_hours == 200.0
    assert m.false_episodes == 0  # both episodes are explained by the failure


def test_lead_time_median_and_p10():
    fails = pd.DataFrame(
        {
            "asset_id": [f"A{i}" for i in range(5)],
            "hour": [1000] * 5,
            "code": ["BEARING"] * 5,
            "downtime_hours": [48] * 5,
        }
    )
    leads = [60, 100, 140, 180, 300]
    eps = episodes([(f"A{i}", 1000 - lead, 1000 - lead, 1) for i, lead in enumerate(leads)])
    m = event_metrics(eps, fails, 1.0)
    assert m.lead_median_hours == 140.0
    assert m.lead_p10_hours == float(np.percentile(leads, 10))


def test_recall_by_failure_code():
    eps = episodes([("A", 1000 - 100, 1000 - 90, 2), ("C", 3000 - 10, 3000 - 4, 2)])
    m = event_metrics(eps, FAILS, 1.0)
    assert (m.by_code["BEARING"].caught, m.by_code["BEARING"].recall) == (1, 1.0)
    assert (m.by_code["SEAL"].missed, m.by_code["SEAL"].recall) == (1, 0.0)
    assert (m.by_code["ELECTRICAL"].late, m.by_code["ELECTRICAL"].recall) == (1, 0.0)


def test_period_scoring_only_counts_failures_and_false_episodes_inside():
    eps = episodes(
        [
            ("A", 800, 810, 2),  # catches A's failure at 1000 (inside period)
            ("D", 100, 110, 1),  # false, before the period
            ("D", 1500, 1510, 1),
        ]  # false, inside the period
    )
    m = event_metrics(eps, FAILS, 1.0, period=(900, 2500))
    assert m.n_failures == 2  # A (1000) and B (2000)
    assert (m.caught, m.missed) == (1, 1)
    assert m.false_episodes == 1


def test_no_failures_gives_nan_rates_and_zero_exposure_safe():
    m = event_metrics(episodes([]), FAILS.iloc[:0], 0.0)
    assert m.n_failures == 0 and np.isnan(m.recall) and m.false_per_100_asset_months == 0.0


def test_classify_marks_kind_and_target():
    eps = episodes([("A", 880, 890, 2), ("B", 1990, 1996, 2), ("C", 10, 20, 1)])
    out = classify_episodes(eps, FAILS, EventConfig())
    assert list(out["kind"]) == ["caught", "late", "false"]
    assert out["failure_hour"].iloc[0] == 1000 and np.isnan(out["failure_hour"].iloc[2])


def test_episode_matching_two_failures_is_attributed_to_the_earlier_one():
    # Hand-built only: the simulator keeps failures of one asset at least 40 days apart.
    fails = pd.DataFrame({"asset_id": ["A", "A"], "hour": [1000, 1100], "code": ["SEAL", "SEAL"]})
    eps = episodes([("A", 880, 890, 2)])
    out = classify_episodes(eps, fails, EventConfig())
    assert out["failure_hour"].iloc[0] == 1000 and out["kind"].iloc[0] == "caught"
    m = event_metrics(eps, fails, 10.0, EventConfig())
    assert (m.caught, m.late, m.missed, m.false_episodes) == (2, 0, 0, 0)
