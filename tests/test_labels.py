import numpy as np
import pandas as pd

from failure_alert_scorer.labels import (
    DOWNTIME,
    NEGATIVE,
    POSITIVE,
    POST_REPAIR,
    TOO_LATE,
    LabelConfig,
    eligible_mask,
    label_rows,
    window_train_mask,
)


def one_asset(failure_hour=720, downtime=72, horizon=1200):
    hours = np.arange(0, horizon, 4)
    readings = pd.DataFrame({"asset_id": "A1", "hour": hours})
    failures = pd.DataFrame(
        {
            "asset_id": ["A1"],
            "hour": [failure_hour],
            "code": ["BEARING"],
            "downtime_hours": [downtime],
        }
    )
    return readings, failures


def hours_with(labels, status):
    return labels.loc[labels["status"] == status, "hour"].to_numpy()


def test_failure_at_720_positive_window_is_384_to_672():
    labels = label_rows(*one_asset())
    pos = hours_with(labels, POSITIVE)
    assert len(pos) == 73
    assert pos.min() == 384 and pos.max() == 672
    assert (np.diff(pos) == 4).all()
    assert labels["label_window"].sum() == 73


def test_rows_inside_lead_min_are_too_late_and_not_trainable():
    labels = label_rows(*one_asset())
    late = hours_with(labels, TOO_LATE)
    assert list(late) == list(range(676, 720, 4))
    assert len(late) == 11
    train = labels[window_train_mask(labels)]
    assert not train["hour"].isin(late).any()
    assert (labels.loc[labels["status"] == TOO_LATE, "label_window"] == 0).all()


def test_downtime_and_24h_after_repair_are_excluded():
    labels = label_rows(*one_asset(downtime=72))
    assert list(hours_with(labels, DOWNTIME)) == list(range(720, 792, 4))
    assert list(hours_with(labels, POST_REPAIR)) == list(range(792, 816, 4))
    eligible = eligible_mask(labels)
    assert not eligible[labels["hour"].between(720, 815)].any()
    assert eligible[labels["hour"] == 816].all()
    assert not window_train_mask(labels)[labels["hour"].between(720, 815).to_numpy()].any()


def test_everything_else_is_negative():
    labels = label_rows(*one_asset())
    neg = hours_with(labels, NEGATIVE)
    assert len(neg) == 300 - 73 - 11 - 18 - 6
    assert neg.min() == 0 and 380 in neg and 816 in neg


def test_boundary_rows_are_inclusive():
    labels = label_rows(*one_asset()).set_index("hour")
    assert labels.loc[672, "status"] == POSITIVE  # exactly lead_min ahead
    assert labels.loc[676, "status"] == TOO_LATE
    assert labels.loc[384, "status"] == POSITIVE  # exactly lead_max ahead
    assert labels.loc[380, "status"] == NEGATIVE
    assert labels.loc[672, "hours_to_failure"] == 48


def test_naive_label_is_the_last_24_hours_before_the_failure():
    labels = label_rows(*one_asset()).set_index("hour")
    naive = labels.index[labels["fails_within_24h"] == 1]
    assert list(naive) == list(range(696, 720, 4))
    assert labels.loc[720:815, "fails_within_24h"].sum() == 0  # downtime rows never positive


def test_asset_without_failures_is_all_negative_and_other_assets_do_not_leak():
    readings, failures = one_asset()
    other = readings.assign(asset_id="A2")
    labels = label_rows(pd.concat([readings, other], ignore_index=True), failures)
    assert (labels.loc[labels["asset_id"] == "A2", "status"] == NEGATIVE).all()
    assert labels.loc[labels["asset_id"] == "A1", "label_window"].sum() == 73


def test_two_failures_on_one_asset():
    readings = pd.DataFrame({"asset_id": "A1", "hour": np.arange(0, 3000, 4)})
    failures = pd.DataFrame(
        {
            "asset_id": ["A1", "A1"],
            "hour": [800, 2000],
            "code": ["SEAL", "BEARING"],
            "downtime_hours": [48, 48],
        }
    )
    labels = label_rows(readings, failures)
    assert labels["label_window"].sum() == 146
    pos = labels.loc[labels["label_window"] == 1, "hour"]
    assert pos.min() == 800 - 336 and pos.max() == 2000 - 48


def test_custom_window_config():
    cfg = LabelConfig(lead_min=24, lead_max=96)
    labels = label_rows(*one_asset(), config=cfg).set_index("hour")
    assert labels.loc[624:696, "status"].eq(POSITIVE).all()
    assert labels.loc[700:716, "status"].eq(TOO_LATE).all()
