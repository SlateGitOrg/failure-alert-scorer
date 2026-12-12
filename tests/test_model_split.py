import numpy as np

from failure_alert_scorer.labels import INELIGIBLE, POSITIVE
from failure_alert_scorer.model import Split


def test_split_bounds_are_200_240_300_days():
    s = Split()
    assert s.bounds("train") == (0, 4800)
    assert s.bounds("valid") == (4800, 5760)
    assert s.bounds("test") == (5760, 7200)


def test_split_scales_for_shorter_runs():
    s = Split.for_days(120)
    assert (s.train_end, s.valid_end, s.test_end) == (80, 96, 120)
    assert Split.for_days(300) == Split()


def test_period_of_assigns_each_hour_to_one_period():
    hours = np.array([0, 4796, 4800, 5756, 5760, 7196])
    assert list(Split().period_of(hours)) == ["train", "train", "valid", "valid", "test", "test"]


def test_every_test_row_is_later_than_every_training_row(run11):
    s = run11.scored
    assert s.loc[s["period"] == "test", "hour"].min() > s.loc[s["period"] == "train", "hour"].max()


def test_no_window_label_in_training_reaches_into_the_test_period(run11):
    s = run11.scored
    test_start = run11.split.bounds("test")[0]
    train_pos = s[(s["period"] == "train") & (s["status"] == POSITIVE)]
    failure_hour = train_pos["hour"] + train_pos["hours_to_failure"]
    assert len(train_pos) > 1000
    assert failure_hour.max() < test_start
    # and the too_late rows are not what the window model learned from
    assert run11.train_rows["window"] == int(
        ((s["period"] == "train") & s["status"].isin([POSITIVE, "negative"])).sum()
    )


def test_training_window_labels_reach_into_validation_but_by_at_most_lead_max(run11):
    # Known limit (README): a window label in training looks up to lead_max (14 d) ahead, so
    # positives from the last 14 days of training point at failures inside the validation period
    # that picks the threshold. Validation is mildly optimistic; test is untouched (test above).
    s = run11.scored
    train_end = run11.split.bounds("valid")[0]
    train_pos = s[(s["period"] == "train") & (s["status"] == POSITIVE)]
    failure_hour = train_pos["hour"] + train_pos["hours_to_failure"]
    assert failure_hour.max() >= train_end
    assert failure_hour.max() <= train_end + run11.label_config.lead_max


def test_models_train_on_the_right_rows_and_labels(run11):
    s = run11.scored
    train = s["period"] == "train"
    assert run11.train_positives["window"] == int(s.loc[train, "label_window"].sum())
    next_rows = train & ~s["status"].isin(INELIGIBLE)
    assert run11.train_rows["next24h"] == int(next_rows.sum())
    assert run11.train_positives["next24h"] == int(s.loc[next_rows, "fails_within_24h"].sum())
    assert run11.train_positives["next24h"] < run11.train_positives["window"] / 5


def test_scores_are_probabilities(run11):
    for name in ("window", "next24h"):
        col = run11.scored[f"score_{name}"]
        assert col.between(0, 1).all() and col.notna().all()
