from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EffectEstimate:
    theta: float
    standard_error: float
    ci95: tuple[float, float]
    propensity: FloatArray
    residual_treatment: FloatArray
    residual_outcome: FloatArray
    fold_estimates: FloatArray


def simulate_panel(*, units: int, periods: int, true_effect: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []
    unit_quality = rng.normal(0.0, 1.0, size=units)
    unit_scale = rng.lognormal(0.0, 0.25, size=units)
    for unit in range(units):
        previous_outcome = 0.0
        for period in range(periods):
            x1 = unit_quality[unit] + rng.normal(0.0, 0.45)
            x2 = np.log(unit_scale[unit]) + 0.15 * period + rng.normal(0.0, 0.25)
            treatment_probability = expit(-0.25 + 0.65 * x1 - 0.45 * x2 + 0.12 * period)
            treatment = int(rng.random() < treatment_probability)
            engagement = 0.75 * treatment + 0.42 * x1 + rng.normal(0.0, 0.55)
            outcome = (
                2.0
                + 0.55 * x1
                + 0.35 * x2
                + 0.20 * period
                + true_effect * treatment
                + 0.35 * previous_outcome
                + rng.normal(0.0, 0.8)
            )
            rows.append(
                {
                    "unit": unit,
                    "period": period,
                    "x1": x1,
                    "x2": x2,
                    "treatment": treatment,
                    "engagement": engagement,
                    "outcome": outcome,
                }
            )
            previous_outcome = outcome
    frame = pd.DataFrame(rows).sort_values(["unit", "period"], ignore_index=True)
    frame["revenue_context"] = frame.groupby("unit")["outcome"].transform(
        lambda s: s.rolling(window=3, center=True, min_periods=1).mean()
    )
    frame["unit_baseline"] = frame.groupby("unit")["outcome"].transform("mean")
    return frame


def estimate_effect(
    panel: pd.DataFrame,
    *,
    folds: int,
    trees: int,
    min_samples_leaf: int,
) -> EffectEstimate:
    features = panel[["x1", "x2", "period", "engagement", "revenue_context", "unit_baseline"]].to_numpy(float)
    treatment = panel["treatment"].to_numpy(float)
    outcome = panel["outcome"].to_numpy(float)

    splitter = KFold(n_splits=folds, shuffle=True, random_state=17)
    propensity = np.zeros_like(treatment)
    outcome_prediction = np.zeros_like(outcome)
    fold_estimates: list[float] = []

    for fold, (train, test) in enumerate(splitter.split(features)):
        treatment_model = RandomForestClassifier(
            n_estimators=trees,
            min_samples_leaf=min_samples_leaf,
            max_features="sqrt",
            random_state=100 + fold,
            n_jobs=1,
        )
        outcome_model = RandomForestRegressor(
            n_estimators=trees,
            min_samples_leaf=min_samples_leaf,
            max_features=0.8,
            random_state=200 + fold,
            n_jobs=1,
        )
        treatment_model.fit(features[train], treatment[train])
        outcome_model.fit(features[train], outcome[train])
        propensity[test] = np.clip(treatment_model.predict_proba(features[test])[:, 1], 0.025, 0.975)
        outcome_prediction[test] = outcome_model.predict(features[test])

        d_res = treatment[test] - propensity[test]
        y_res = outcome[test] - outcome_prediction[test]
        fold_estimates.append(float(np.dot(d_res, y_res) / np.dot(d_res, d_res)))

    residual_treatment = treatment - propensity
    residual_outcome = outcome - outcome_prediction
    denominator = float(np.dot(residual_treatment, residual_treatment))
    theta = float(np.dot(residual_treatment, residual_outcome) / denominator)
    score = residual_treatment * (residual_outcome - theta * residual_treatment)
    influence = score / max(float(np.mean(residual_treatment**2)), 1e-12)
    standard_error = float(np.std(influence, ddof=1) / np.sqrt(influence.size))
    return EffectEstimate(
        theta=theta,
        standard_error=standard_error,
        ci95=(theta - 1.96 * standard_error, theta + 1.96 * standard_error),
        propensity=propensity,
        residual_treatment=residual_treatment,
        residual_outcome=residual_outcome,
        fold_estimates=np.asarray(fold_estimates),
    )
