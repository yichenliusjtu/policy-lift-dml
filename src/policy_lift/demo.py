from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import yaml

from .core import estimate_effect, simulate_panel

WATERMARK = "SYNTHETIC BENCHMARK — NOT SCIENTIFICALLY VALID"


def _watermark(fig: plt.Figure) -> None:
    fig.text(0.5, 0.015, WATERMARK, ha="center", fontsize=8, alpha=0.55)


def run(config_path: Path, output_dir: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    d = cfg["data"]
    m = cfg["model"]
    panel = simulate_panel(
        units=int(d["units"]), periods=int(d["periods"]), true_effect=float(d["true_effect"]), seed=int(d["seed"])
    )
    estimate = estimate_effect(
        panel,
        folds=int(m["folds"]),
        trees=int(m["trees"]),
        min_samples_leaf=int(m["min_samples_leaf"]),
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), constrained_layout=True)
    axes[0].hist(estimate.propensity[panel["treatment"].to_numpy() == 0], bins=24, alpha=0.65, label="control")
    axes[0].hist(estimate.propensity[panel["treatment"].to_numpy() == 1], bins=24, alpha=0.65, label="treated")
    axes[0].set_xlabel("estimated propensity")
    axes[0].set_ylabel("count")
    axes[0].set_title("倾向分布重叠")
    axes[0].legend()
    axes[1].scatter(estimate.residual_treatment, estimate.residual_outcome, s=8, alpha=0.25)
    x = np.linspace(estimate.residual_treatment.min(), estimate.residual_treatment.max(), 100)
    axes[1].plot(x, estimate.theta * x, linewidth=2.0)
    axes[1].set_xlabel("残差化处理")
    axes[1].set_ylabel("残差化结果")
    axes[1].set_title("正交得分几何")
    _watermark(fig)
    fig.savefig(output_dir / "dml_diagnostics.png", dpi=int(cfg["output"]["dpi"]))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    folds = np.arange(estimate.fold_estimates.size)
    ax.scatter(folds, estimate.fold_estimates, s=55, label="fold estimate")
    ax.axhline(estimate.theta, linewidth=2.0, label="pooled estimate")
    ax.fill_between(
        [-0.5, estimate.fold_estimates.size - 0.5],
        estimate.ci95[0],
        estimate.ci95[1],
        alpha=0.2,
        label="95% interval",
    )
    ax.set_xlabel("折")
    ax.set_ylabel("处理效应")
    ax.set_title("交叉拟合效应稳定性")
    ax.legend()
    ax.grid(True, alpha=0.25)
    _watermark(fig)
    fig.savefig(output_dir / "effect_stability.png", dpi=int(cfg["output"]["dpi"]))
    plt.close(fig)

    metrics = {
        "benchmark_only": True,
        "scientifically_valid": False,
        "rows": int(panel.shape[0]),
        "units": int(panel["unit"].nunique()),
        "theta": estimate.theta,
        "standard_error": estimate.standard_error,
        "ci95": estimate.ci95,
        "true_effect_in_generator": float(d["true_effect"]),
        "crossfit_unit": "row",
        "watermark": WATERMARK,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
