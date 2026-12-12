"""Gradient-boosted alert models and the time-based split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from failure_alert_scorer.features import FEATURE_NAMES as ALL_FEATURES

RANDOM_STATE = 17
HOURS_PER_DAY = 24
MODEL_NAMES = ("window", "next24h")


@dataclass(frozen=True)
class Split:
    """Day boundaries: train ``[0, train_end)``, validate ``[train_end, valid_end)``, test after."""

    train_end: int = 200
    valid_end: int = 240
    test_end: int = 300

    @classmethod
    def for_days(cls, days: int) -> Split:
        """The 200/240/300 split, scaled proportionally for shorter simulations."""
        return cls(round(days * 2 / 3), round(days * 0.8), days)

    def bounds(self, period: str) -> tuple[int, int]:
        table = {
            "train": (0, self.train_end),
            "valid": (self.train_end, self.valid_end),
            "test": (self.valid_end, self.test_end),
        }
        lo, hi = table[period]
        return lo * HOURS_PER_DAY, hi * HOURS_PER_DAY

    def period_of(self, hours: np.ndarray) -> np.ndarray:
        out = np.full(len(hours), "test", dtype=object)
        out[hours < self.valid_end * HOURS_PER_DAY] = "valid"
        out[hours < self.train_end * HOURS_PER_DAY] = "train"
        return out


# The seasonal level of ambient temperature is a calendar proxy: a model that keys on it learns
# "summer" instead of the failure, and the test period is a different season from training.
SEASONAL = {"ambient_temp_mean_24h", "ambient_temp_mean_7d", "ambient_temp_dev_baseline"}
FEATURE_NAMES = [name for name in ALL_FEATURES if name not in SEASONAL]

# Domain priors that keep a handful of failures from being memorised through spurious features:
# more vibration or bearing heat than the asset's own baseline, or less discharge pressure, can
# only raise the failure risk.
MONOTONIC = {
    "vibration_rms_dev_baseline": 1,
    "bearing_temp_dev_baseline": 1,
    "discharge_pressure_dev_baseline": -1,
}


def make_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        monotonic_cst=[MONOTONIC.get(name, 0) for name in FEATURE_NAMES],
        max_iter=200,
        learning_rate=0.1,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_STATE,
    )


def fit(features: pd.DataFrame, labels: np.ndarray) -> HistGradientBoostingClassifier:
    clf = make_classifier()
    # One OpenMP thread: the data is small, so threading buys little, and a single thread keeps
    # training identical on every machine and fast on busy CI runners.
    with threadpool_limits(limits=1):
        clf.fit(features[FEATURE_NAMES].to_numpy(), labels)
    return clf


def score(clf: HistGradientBoostingClassifier, features: pd.DataFrame) -> np.ndarray:
    with threadpool_limits(limits=1):
        return clf.predict_proba(features[FEATURE_NAMES].to_numpy())[:, 1]
