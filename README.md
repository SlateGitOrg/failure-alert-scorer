# failure-alert-scorer

[![CI](https://github.com/SlateGitOrg/failure-alert-scorer/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/failure-alert-scorer/actions/workflows/ci.yml)

![failure-alert-scorer](assets/hero.png)

A scorer for compressor failure alerts. It simulates a fleet of 80 industrial air compressors, trains two gradient-boosting models, and ranks them on what a maintenance planner needs: failures caught with at least 48 hours of warning, late catches, misses, and false dispatches per 100 asset-months, with a cost per threshold and recall by failure mode. All data is synthetic.

## The problem

Failure-prediction models are usually ranked by row-level AUC. That metric rewards a model that lights up a few hours before a breakdown, too late to schedule a crew or order a bearing, and it counts fifty consecutive alert rows before one failure as fifty hits. A planner needs to know how many failures get usable warning, how many wasted dispatches to expect, what each threshold costs, and which failure modes no model can warn about.

## How it works

```mermaid
flowchart LR
    A[Simulated sensor histories<br/>and maintenance logs] --> B[Window labels<br/>48 h to 14 d]
    A --> C[Past-only rolling features]
    B --> D[window model<br/>HistGradientBoosting]
    B --> E[next24h model<br/>naive 24 h label]
    C --> D
    C --> E
    D --> F[Alert episodes<br/>72 h refractory period]
    E --> F
    F --> G[Event metrics<br/>by failure mode]
    F --> H[Cost-optimal threshold<br/>chosen on validation]
```

- `simulate`: 80 compressors x 300 days at 4-hour resolution, failures coded BEARING, SEAL and ELECTRICAL (ELECTRICAL has no precursor by construction), planned services and downtime.
- `labels`: a row is positive if a failure follows within 48 h to 14 days; rows closer than 48 h are `too_late` and excluded from training, as are downtime rows and the 24 h after repair.
- `features`: rolling mean, std and slope over 24 h and 7 d, deviation from the asset's trailing 30-day baseline, hours since service, motor current spike. Only past rows are used.
- `model`: `HistGradientBoostingClassifier`, time split train days 0-199, validate 200-239, test 240-299.
- `events`: alerts are grouped into episodes; an episode that starts 48 h to 14 d before a failure is a catch.
- `cost`: missed 40,000, late catch 25,000, false dispatch 1,200, early catch 6,000.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
failure-alert-scorer simulate
failure-alert-scorer train
failure-alert-scorer evaluate --model window
failure-alert-scorer compare
failure-alert-scorer timeline --asset C037
pytest -q
```

`timeline --asset C017` is valid but short: C017 has no failure in the seed 11 fleet and raises no false alert at the budget threshold, so it prints `(no alert episodes and no failures)`. `train`, `evaluate`, `compare` and `timeline` each simulate and train from the seed (default 11), so each takes a minute or more.

## Example output

`failure-alert-scorer compare`:

```text
Fleet: seed 11, 80 assets, 300 days, 70 failures.
Test period: days 240-299, 18 failures, 157.5 asset-months.

Same false-dispatch budget: threshold set so each model raises at most 3 false episodes per 100 asset-months on the test rows.
model    row AUC (24h)  threshold  caught >=48h  late  missed  false/100 am     cost
-------  -------------  ---------  ------------  ----  ------  ------------  -------
window           0.931     0.7843         16/18     0       2           1.9  179,600
next24h          0.966     0.0154         11/18     7       0           1.9  244,600

Row AUC on the 24 h label ranks the models; event metrics rank them the other way.

Recall by failure code at that operating point:
model          code  failures  caught >=48h  late  missed  recall
-------  ----------  --------  ------------  ----  ------  ------
window      BEARING         8             8     0       0    100%
window         SEAL         8             8     0       0    100%
window   ELECTRICAL         2             0     0       2      0%
next24h     BEARING         8             4     4       0     50%
next24h        SEAL         8             7     1       0     88%
next24h  ELECTRICAL         2             0     2       0      0%

Cost-optimal threshold (chosen on validation, reported on test):
model    threshold  caught >=48h  late  missed  false/100 am     cost
-------  ---------  ------------  ----  ------  ------------  -------
window      0.9959          7/18     1      10           0.0  467,000
next24h     0.0204         11/18     7       0           1.9  244,600
```

`failure-alert-scorer timeline --asset C037` (the default threshold is the budget threshold `compare` reports, 0.7843 here; `--threshold` overrides it):

```text
Timeline for C037: window model, threshold 0.7843
d236 08:00  alert episode to d241 08:00, 29 alerts [valid]  caught: 124 h (5.2 d) before the failure on d241 12:00
d241 12:00  FAILURE BEARING, down 4 days
```

The next24h model has the higher row AUC, yet at the same false-dispatch budget the window model catches 16 failures with usable warning against 11, and next24h's alerts mostly arrive late (7 late catches against 0). On this fleet the window model is also cheaper at the matched budget (179,600 against 244,600), but cost is not the claim: it depends on the price list, and a late catch (25,000) costs less than a miss (40,000). At each model's own validation-optimal threshold next24h is cheaper on test (244,600 against 467,000), see below. ELECTRICAL failures are caught by neither model, but only 2 of the 18 test failures are ELECTRICAL, so that row of the table is a small sample; the tests also pool the validation period (see Testing).

The window model's validation-chosen threshold (0.9959) is a high-confidence operating point, not a no-alert one: on test it still catches 7 of 18 failures with 0 false episodes (cost 467,000 = 7 x 6,000 + 1 x 25,000 + 10 x 40,000). It is chosen from only 6 validation failures, and on the validation cost curve every threshold above it costs more, so a handful of rows decide it. It does not transfer to test: the budget threshold above (0.7843) catches 16 at a lower cost. The threshold grid is logit-spaced from 0.0005 to 0.9995, so the choice is not pinned to the last grid point.

## Design decisions

- **Episodes, not rows.** Alerts within 72 h of an episode's last alert extend it, so fifty alert rows are one dispatch. Trade-off: a long refractory period can hide a second, genuine problem.
- **Catch means the episode starts inside the actionable window.** An episode starting 48 h to 14 d before a failure is a catch; one starting under 48 h before is late. Trade-off: an alert that starts before 14 d counts as false.
- **Past-only features, proved by perturbation.** Features at time t use rows up to t; a test perturbs every later sensor value and checks exact equality.
- **Seasonal ambient temperature is excluded as a feature.** The test period is a different season from training, so the level would learn "summer". Deviation from the asset's baseline is kept for the other sensors, with monotonic constraints on vibration, bearing temperature and pressure deviation.
- **Threshold chosen on validation, reported on test.** Ties go to the higher threshold. Trade-off: with few validation failures the choice can be poor, as the window model's is above. The budget threshold used for the matched comparison, and by default in `timeline`, is instead tuned on the test rows; it is an illustration of a planner's operating point, not an unbiased estimate.
- **Known limit: validation is mildly leaked, test is not.** A window label looks up to 14 days ahead, so training positives from the last 14 days of the training period (days 186-199) point at failures up to day 213, inside the validation period that picks the threshold. The validation cost curve is therefore slightly optimistic for the window model; the test period is clean (a test asserts no training label reaches it). Rows are not purged, to keep the 200/40/60 split from the brief.

## Testing

81 tests (the full suite takes about 80 s wall and 56 s CPU on a busy laptop). Hand-built timelines check labels, episodes and event metrics with exact counts; a perturbation test checks leakage; seed 11 checks recovery (BEARING recall at least 0.7 with median lead at least 4 days, ELECTRICAL recall at most 0.15); seeds 1-3 check the ranking flip, with strict wins for the window model on both total and BEARING catches on every seed (7 v 6, 9 v 7 and 10 v 5 in total). SEAL is the weak spot of the window model: on seed 1 it still catches only 1 of that seed's 11 test SEAL failures, and the strict total there rests on BEARING (6 of 6 against 3). Simulator note: SEAL discharge-pressure decay starts 3 to 6 days before the failure with an amplitude of 2.0 to 3.0 (an earlier version used 2 to 5 days at 1.2 to 2.0, but with the 48 h minimum lead a 2-day precursor leaves no row that both shows the decay and is 48 h ahead, so the window model could never catch it and seed 1 tied 6 v 6).

Statistical power is low where counts are small. The test period holds 18 failures, of which BEARING 8, SEAL 8 and ELECTRICAL 2, so "ELECTRICAL recall at most 0.15" is satisfied by a single zero on 2 failures. The ELECTRICAL test therefore also pools the validation period (threshold chosen on validation only, applied unchanged to test) and requires at least 4 failures in the pool; even so it is a handful of events, and the absence of a precursor is true by construction in the simulator rather than something estimated.

```bash
GITHUB_ACTIONS=true CI=true COLUMNS=80 pytest -q
```

## Project layout

```text
src/failure_alert_scorer/
  simulate.py   seeded fleet, failures, services, downtime
  labels.py     window labels, too_late, exclusions, naive 24 h label
  features.py   past-only rolling features
  model.py      time split and gradient-boosting models
  events.py     episodes and event metrics
  cost.py       cost model, threshold grid and choice
  pipeline.py   end-to-end run
  report.py     text tables and timeline
  cli.py        argparse entry point
tests/
```

## License

MIT
