import subprocess
import sys

import pytest
from conftest import clean

from failure_alert_scorer.cli import build_parser, main
from failure_alert_scorer.report import fmt_hour, format_compare, format_timeline


def test_fmt_hour():
    assert fmt_hour(0) == "d000 00:00"
    assert fmt_hour(24 * 12 + 8) == "d012 08:00"


def test_parser_has_the_five_commands():
    parser = build_parser()
    for cmd in ("simulate", "train", "evaluate", "compare", "timeline"):
        args = parser.parse_args([cmd, "--asset", "C001"] if cmd == "timeline" else [cmd])
        assert args.command == cmd and args.seed == 11


def test_simulate_command_writes_csvs(tmp_path, capsys):
    assert main(["simulate", "--seed", "2", "--out", str(tmp_path)]) == 0
    out = clean(capsys.readouterr().out)
    assert "80 assets x 1800 readings = 144,000 rows" in out
    assert "70 failures (BEARING 35, SEAL 20, ELECTRICAL 15)" in out
    assert (tmp_path / "failures.csv").read_text().startswith("asset_id,hour,code")
    assert len((tmp_path / "readings.csv").read_text().splitlines()) == 144_001


def test_timeline_default_threshold_is_the_budget_threshold_and_is_stable(run11):
    thr = run11.budget_threshold("window", 3.0)
    a = clean(format_timeline(run11, "C017"))
    assert a == clean(format_timeline(run11, "C017"))
    assert a.startswith(f"Timeline for C017: window model, threshold {thr:.4f}")
    # C017 is a healthy asset in the seed 11 fleet: no failure, and no false dispatch at the
    # budget threshold (the old validation optimum of 0.98 would also have shown nothing).
    fails = run11.fleet.failures
    assert not (fails["asset_id"] == "C017").any()
    assert a.endswith("(no alert episodes and no failures)")


def test_timeline_default_shows_a_caught_failure_without_a_magic_threshold(run11):
    text = clean(format_timeline(run11, "C037"))
    assert "alert episode to" in text and "caught:" in text and "before the failure on" in text
    assert "FAILURE BEARING" in text
    assert text.index("alert episode") < text.index("FAILURE")  # warning precedes the failure
    fails = run11.fleet.failures
    for f in fails[fails["asset_id"] == "C037"].itertuples():
        assert f"FAILURE {f.code}" in text


def test_timeline_threshold_override_changes_the_header(run11):
    text = clean(format_timeline(run11, "C017", threshold=0.5))
    assert text.startswith("Timeline for C017: window model, threshold 0.5000")


def test_timeline_unknown_asset_is_an_error(run11):
    with pytest.raises(ValueError, match="unknown asset"):
        format_timeline(run11, "C999")


def test_compare_text_has_both_models_and_every_code(run11):
    text = clean(format_compare(run11))
    for word in ("window", "next24h", "BEARING", "SEAL", "ELECTRICAL", "row AUC (24h)"):
        assert word in text
    assert "Cost-optimal threshold" in text


def test_console_script_module_runs_and_reports_errors():
    res = subprocess.run(
        [sys.executable, "-m", "failure_alert_scorer", "timeline", "--asset", "C999"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2 and "unknown asset" in clean(res.stderr)
