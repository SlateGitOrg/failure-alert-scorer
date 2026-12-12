import numpy as np
import pandas as pd

from failure_alert_scorer.simulate import (
    FAILURE_CODES,
    SENSORS,
    FleetConfig,
    asset_ids,
    simulate_fleet,
)


def test_default_fleet_shape_and_ids(run11):
    readings = run11.fleet.readings
    assert len(readings) == 80 * 1800 == 144_000
    assert asset_ids(80)[0] == "C001" and asset_ids(80)[-1] == "C080"
    assert set(readings["asset_id"]) == set(asset_ids(80))
    assert readings["hour"].max() == 7196 and readings["hour"].diff().max() > 0


def test_failure_counts_and_codes(run11):
    failures = run11.fleet.failures
    counts = failures["code"].value_counts().to_dict()
    assert counts == {"BEARING": 35, "SEAL": 20, "ELECTRICAL": 15}
    assert set(failures["code"]) <= set(FAILURE_CODES)
    assert failures["downtime_hours"].between(48, 96).all()


def test_same_seed_same_fleet():
    cfg = FleetConfig(n_assets=6, days=90, n_bearing=2, n_seal=1, n_electrical=1, seed=3)
    a, b = simulate_fleet(cfg), simulate_fleet(cfg)
    pd.testing.assert_frame_equal(a.readings, b.readings)
    pd.testing.assert_frame_equal(a.failures, b.failures)
    other = simulate_fleet(FleetConfig(**{**cfg.__dict__, "seed": 4}))
    assert not a.failures.equals(other.failures)


def test_failures_on_one_asset_are_far_apart(run11):
    for _, g in run11.fleet.failures.groupby("asset_id"):
        gaps = np.diff(np.sort(g["hour"].to_numpy()))
        assert (gaps >= 40 * 24).all()


def test_downtime_rows_have_no_sensor_values(small_fleet):
    r = small_fleet.readings
    down = r[r["in_downtime"]]
    assert len(down) > 0
    assert down[list(SENSORS)].isna().all().all()
    assert r.loc[~r["in_downtime"], list(SENSORS)].notna().all().all()


def test_downtime_matches_failure_log(small_fleet):
    r = small_fleet.readings
    for f in small_fleet.failures.itertuples():
        rows = r[(r["asset_id"] == f.asset_id) & r["in_downtime"] & (r["hour"] >= f.hour)]
        rows = rows[rows["hour"] < f.hour + f.downtime_hours]
        assert len(rows) == f.downtime_hours // 4
        assert rows["hour"].min() == f.hour


def test_services_are_60_to_90_days_apart_or_follow_a_repair(run11):
    services = run11.fleet.services
    for _, g in services.groupby("asset_id"):
        g = g.sort_values("hour")
        gaps = np.diff(g["hour"].to_numpy()) / 24
        kinds = g["kind"].to_numpy()[1:]
        assert (gaps[kinds == "planned"] >= 60).all()
        assert (gaps[kinds == "planned"] <= 90).all()
        assert (gaps[kinds == "repair"] <= 90).all()


def test_every_failure_is_followed_by_a_repair_service(run11):
    services = run11.fleet.services
    repairs = services[services["kind"] == "repair"]
    done = set(zip(repairs["asset_id"], repairs["hour"], strict=True))
    for f in run11.fleet.failures.itertuples():
        end = f.hour + f.downtime_hours
        if end <= 7200:
            assert (f.asset_id, end) in done


def _mean_before(readings, failures, code, column, lo_h, hi_h):
    vals = []
    for f in failures[failures["code"] == code].itertuples():
        rows = readings[(readings["asset_id"] == f.asset_id)]
        rows = rows[(rows["hour"] >= f.hour - lo_h) & (rows["hour"] < f.hour - hi_h)]
        vals.append(rows[column].mean())
    return float(np.nanmean(vals))


def test_bearing_precursor_drifts_vibration_and_temperature(run11):
    r, f = run11.fleet.readings, run11.fleet.failures
    assert (
        _mean_before(r, f, "BEARING", "vibration_rms", 48, 0)
        > _mean_before(r, f, "BEARING", "vibration_rms", 24 * 40, 24 * 30) + 0.4
    )
    assert (
        _mean_before(r, f, "BEARING", "bearing_temp", 48, 0)
        > _mean_before(r, f, "BEARING", "bearing_temp", 24 * 40, 24 * 30) + 2.0
    )


def test_seal_precursor_lowers_pressure(run11):
    r, f = run11.fleet.readings, run11.fleet.failures
    near = _mean_before(r, f, "SEAL", "discharge_pressure", 24, 0)
    far = _mean_before(r, f, "SEAL", "discharge_pressure", 24 * 40, 24 * 30)
    assert near < far - 0.2


def test_electrical_has_current_spike_only_in_last_eight_hours(run11):
    r, f = run11.fleet.readings, run11.fleet.failures
    ratios_last, ratios_before = [], []
    for e in f[f["code"] == "ELECTRICAL"].itertuples():
        rows = r[r["asset_id"] == e.asset_id].set_index("hour")["motor_current"]
        base = rows.loc[e.hour - 24 * 10 : e.hour - 24].mean()
        ratios_last.append(rows.loc[e.hour - 8 : e.hour - 4].min() / base)
        ratios_before.append(rows.loc[e.hour - 24 * 5 : e.hour - 12].mean() / base)
    assert min(ratios_last) > 1.15
    assert 0.95 < min(ratios_before) and max(ratios_before) < 1.1  # no ramp before the spike
    vib = _mean_before(r, f, "ELECTRICAL", "vibration_rms", 24 * 7, 24 * 3)
    base = _mean_before(r, f, "ELECTRICAL", "vibration_rms", 24 * 40, 24 * 30)
    assert abs(vib - base) < 0.3


def test_wear_resets_at_service(small_fleet):
    """Vibration has a wear term, so it averages lower just after a service than just before."""
    r = small_fleet.readings
    s = small_fleet.services
    before, after = [], []
    for row in s[(s["kind"] == "planned")].itertuples():
        g = r[(r["asset_id"] == row.asset_id) & ~r["in_downtime"]].set_index("hour")
        if row.hour - 24 * 5 < 0 or row.hour + 24 * 5 > 120 * 24:
            continue
        before.append(g.loc[row.hour - 24 * 5 : row.hour - 4, "vibration_rms"].mean())
        after.append(g.loc[row.hour : row.hour + 24 * 5, "vibration_rms"].mean())
    assert before and np.mean(before) > np.mean(after)
