"""Injected patterns the analysis must recover, and the ranking flip that motivates the tool."""

import numpy as np
from conftest import clean

from failure_alert_scorer.pipeline import run_pipeline
from failure_alert_scorer.report import format_compare, format_evaluate, format_timeline
from failure_alert_scorer.simulate import FleetConfig

BUDGET = 3.0


def test_bearing_failures_get_usable_warning_on_seed_11(run11):
    m = run11.evaluate("window", run11.budget_threshold("window", BUDGET))
    bearing = m.by_code["BEARING"]
    assert bearing.n >= 5
    assert bearing.recall >= 0.7
    # median lead of the caught BEARING failures, from the classified episodes
    leads = _caught_leads(run11, "window", "BEARING")
    assert len(leads) == bearing.caught
    assert np.median(leads) >= 4 * 24


def test_electrical_failures_are_not_predictable_on_seed_11(run11):
    # Only 2 ELECTRICAL failures fall in the test period, so a recall of 0 there is weak
    # evidence on its own (and its budget threshold is tuned on those same test rows). The
    # check is therefore pooled over the validation and test periods, with the threshold chosen
    # on validation alone and applied unchanged to test.
    for model in ("window", "next24h"):
        thr = run11.budget_threshold(model, BUDGET, "valid")
        pooled = [
            run11.evaluate(model, thr, period).by_code["ELECTRICAL"] for period in ("valid", "test")
        ]
        n = sum(c.n for c in pooled)
        caught = sum(c.caught for c in pooled)
        assert n >= 4
        assert caught / n <= 0.15
    # and the original matched-budget reading on the test period alone
    for model in ("window", "next24h"):
        m = run11.evaluate(model, run11.budget_threshold(model, BUDGET))
        assert m.by_code["ELECTRICAL"].n >= 1
        assert m.by_code["ELECTRICAL"].recall <= 0.15


def test_row_auc_and_event_recall_rank_the_models_oppositely(flip_run):
    auc = {m: flip_run.row_auc(m, "24h") for m in ("window", "next24h")}
    assert auc["next24h"] > auc["window"]
    caught, bearing = {}, {}
    for model in ("window", "next24h"):
        m = flip_run.evaluate(model, flip_run.budget_threshold(model, BUDGET))
        assert m.false_per_100_asset_months <= BUDGET
        caught[model], bearing[model] = m.caught, m.by_code["BEARING"].caught
    # BEARING has an 8-20 day precursor and SEAL a 3-6 day one, both reaching back past the 48 h
    # lead, so the window model catches strictly more on every seed, in total and for BEARING.
    assert bearing["window"] > bearing["next24h"]
    assert caught["window"] > caught["next24h"]


def test_next24h_alerts_mostly_come_too_late_at_the_same_budget(flip_run):
    m = flip_run.evaluate("next24h", flip_run.budget_threshold("next24h", BUDGET))
    assert m.late > m.caught


def test_same_seed_gives_identical_metrics_and_output():
    cfg = FleetConfig(n_assets=24, seed=7, n_bearing=10, n_seal=6, n_electrical=5)
    a, b = run_pipeline(cfg), run_pipeline(cfg)
    for model in ("window", "next24h"):
        thr = a.budget_threshold(model, BUDGET)
        assert thr == b.budget_threshold(model, BUDGET)
        assert repr(a.evaluate(model, thr)) == repr(b.evaluate(model, thr))  # repr: NaN-safe
        assert a.row_auc(model, "24h") == b.row_auc(model, "24h")
    assert format_compare(a) == format_compare(b)
    assert clean(format_timeline(a, "C017")) == clean(format_timeline(b, "C017"))


def test_evaluate_report_lists_every_failure_code(run11):
    text = clean(format_evaluate(run11, "window"))
    for word in ("cost-optimal threshold", "budget threshold", "BEARING", "ELECTRICAL", "SEAL"):
        assert word in text


def _caught_leads(run, model, code):
    from failure_alert_scorer.events import classify_episodes, episodes_from_alerts

    s = run.scored
    lo, hi = run.split.bounds("test")
    thr = run.budget_threshold(model, BUDGET)
    pick = (
        (s["hour"] >= lo - run.event_config.lead_max)
        & (s["hour"] < hi)
        & s["eligible"]
        & (s[f"score_{model}"] >= thr)
    )
    eps = episodes_from_alerts(
        s.loc[pick, ["asset_id", "hour"]].reset_index(drop=True), run.event_config.refractory
    )
    fails = run.fleet.failures
    fails = fails[(fails["code"] == code) & (fails["hour"] >= lo) & (fails["hour"] < hi)]
    out = classify_episodes(eps, fails, run.event_config)
    out = out[out["kind"] == "caught"]
    return (out["failure_hour"] - out["start"]).to_numpy()


def test_evaluate_computes_the_budget_threshold_once(run11, monkeypatch):
    calls = []
    original = type(run11).budget_threshold

    def counting(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(run11), "budget_threshold", counting)
    format_evaluate(run11, "window")
    assert len(calls) == 1
