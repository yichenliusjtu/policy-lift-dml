from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_lift.core import estimate_effect, simulate_panel


def test_dml_estimator_returns_finite_interval() -> None:
    panel = simulate_panel(units=60, periods=7, true_effect=1.2, seed=5)
    estimate = estimate_effect(panel, folds=3, trees=40, min_samples_leaf=5)
    assert np.isfinite(estimate.theta)
    assert estimate.ci95[0] < estimate.ci95[1]
    assert estimate.propensity.min() > 0.0
    assert estimate.propensity.max() < 1.0
