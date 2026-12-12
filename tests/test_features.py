import numpy as np
import pandas as pd
import pytest

from failure_alert_scorer.features import FEATURE_NAMES, build_features
from failure_alert_scorer.simulate import SENSORS


def ramp_frame(n_hours=400, slope_per_day=0.6, asset="A1"):
    hours = np.arange(0, n_hours * 4, 4)
    frame = pd.DataFrame({"asset_id": asset, "hour": hours})
    for s in SENSORS:
        frame[s] = 10.0
    frame["vibration_rms"] = 2.0 + slope_per_day * hours / 24.0
    return frame


NO_SERVICES = pd.DataFrame({"asset_id": ["A1"], "hour": [-100], "kind": ["initial"]})


def test_feature_count_and_names_are_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 44
    assert "motor_current_spike" in FEATURE_NAMES and "hours_since_service" in FEATURE_NAMES


def test_slope_recovers_a_linear_ramp_in_units_per_day():
    feats = build_features(ramp_frame(), NO_SERVICES)
    last = feats.iloc[-1]
    assert last["vibration_rms_slope_24h"] == pytest.approx(0.6, abs=1e-6)
    assert last["vibration_rms_slope_7d"] == pytest.approx(0.6, abs=1e-6)
    assert last["bearing_temp_slope_7d"] == pytest.approx(0.0, abs=1e-6)


def test_mean_and_std_use_the_trailing_window_including_the_current_row():
    frame = ramp_frame(n_hours=100, slope_per_day=0.0)
    frame["vibration_rms"] = np.arange(100, dtype=float)
    feats = build_features(frame, NO_SERVICES)
    window = np.arange(94, 100, dtype=float)  # last 6 rows = 24 h
    assert feats["vibration_rms_mean_24h"].iloc[-1] == pytest.approx(window.mean())
    assert feats["vibration_rms_std_24h"].iloc[-1] == pytest.approx(window.std(ddof=1))
    assert np.isnan(feats["vibration_rms_mean_7d"].iloc[10])  # too little history


def test_baseline_deviation_uses_the_30_days_ending_7_days_earlier():
    frame = ramp_frame(n_hours=400, slope_per_day=0.0)
    frame["vibration_rms"] = 5.0
    frame.loc[frame.index >= 370, "vibration_rms"] = 8.0  # step 5 days before the end
    feats = build_features(frame, NO_SERVICES)
    # the baseline window ends 7 days before the last row, so it never sees the step
    assert feats["vibration_rms_dev_baseline"].iloc[-1] == pytest.approx(3.0)
    # right after the step the baseline has not moved yet: the whole step shows as deviation
    assert feats["vibration_rms_dev_baseline"].iloc[370 + 6] == pytest.approx(3.0)
    # and before the 24 h mean has fully stepped, only part of it does
    assert feats["vibration_rms_dev_baseline"].iloc[370 + 2] == pytest.approx(3.0 * 3 / 6)


def test_motor_current_spike_is_current_minus_previous_24h_mean():
    frame = ramp_frame(n_hours=60, slope_per_day=0.0)
    frame["motor_current"] = 40.0
    frame.loc[frame.index[-1], "motor_current"] = 55.0
    feats = build_features(frame, NO_SERVICES)
    assert feats["motor_current_spike"].iloc[-1] == pytest.approx(15.0)
    assert feats["motor_current_spike"].iloc[-2] == pytest.approx(0.0)


def test_hours_since_service_counts_from_the_latest_logged_service():
    frame = ramp_frame(n_hours=100)
    services = pd.DataFrame(
        {"asset_id": ["A1", "A1"], "hour": [-40, 200], "kind": ["initial", "planned"]}
    )
    feats = build_features(frame, services).set_index(frame["hour"])
    assert feats.loc[0, "hours_since_service"] == 40
    assert feats.loc[196, "hours_since_service"] == 236
    assert feats.loc[200, "hours_since_service"] == 0
    assert feats.loc[300, "hours_since_service"] == 100


def test_nan_readings_are_skipped_not_propagated():
    frame = ramp_frame(n_hours=100)
    frame.loc[40:60, SENSORS] = np.nan  # a downtime gap
    feats = build_features(frame, NO_SERVICES)
    assert np.isfinite(feats["vibration_rms_mean_7d"].iloc[-1])
    assert np.isnan(feats["vibration_rms_mean_24h"].iloc[55])


def test_features_align_with_the_input_index_whatever_the_row_order(small_fleet):
    r = small_fleet.readings
    shuffled = r.sample(frac=1.0, random_state=1)
    a = build_features(r, small_fleet.services)
    b = build_features(shuffled, small_fleet.services)
    pd.testing.assert_frame_equal(a.loc[b.index], b, check_exact=True)


def test_irregular_grid_is_rejected():
    frame = pd.concat([ramp_frame(n_hours=50, asset="A1"), ramp_frame(n_hours=50, asset="A2")])
    frame = frame.reset_index(drop=True).drop(index=7)
    with pytest.raises(ValueError, match="every asset at every hour"):
        build_features(frame, NO_SERVICES)


def test_features_use_only_past_rows(small_fleet):
    """Perturb every sensor value after t: all features at hours <= t stay bit-identical."""
    readings, services = small_fleet.readings, small_fleet.services
    base = build_features(readings, services)
    rng = np.random.default_rng(0)
    hours = readings["hour"].to_numpy()
    for t in rng.choice(np.unique(hours)[:-1], size=50, replace=False):
        noisy = readings.copy()
        future = hours > t
        for s in SENSORS:
            noisy.loc[future, s] = rng.normal(100.0, 50.0, int(future.sum()))
        feats = build_features(noisy, services)
        past = hours <= t
        pd.testing.assert_frame_equal(base[past], feats[past], check_exact=True)
        assert not base[~past].equals(feats[~past])  # the perturbation did change the future
