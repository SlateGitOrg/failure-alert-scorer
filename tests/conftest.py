import re

import pytest

from failure_alert_scorer.pipeline import run_pipeline
from failure_alert_scorer.simulate import FleetConfig, simulate_fleet

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace, as CI output assertions require."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


SMALL = FleetConfig(
    n_assets=8,
    days=120,
    seed=5,
    n_bearing=3,
    n_seal=2,
    n_electrical=2,
    first_failure_day=15,
    last_failure_day=110,
)


@pytest.fixture(scope="session")
def small_fleet():
    return simulate_fleet(SMALL)


@pytest.fixture(scope="session")
def run11():
    return run_pipeline(FleetConfig(seed=11))


@pytest.fixture(scope="session", params=[1, 2, 3], ids=lambda s: f"seed{s}")
def flip_run(request):
    return run_pipeline(FleetConfig(seed=request.param))
