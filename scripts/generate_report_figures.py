#!/usr/bin/env python3
"""Generate main report figures from saved ablation results.

Produces:
  - artifacts/figures/ablation_metrics.png
  - artifacts/figures/roc_curves.png
  - artifacts/figures/notinject_comparison.png

Usage:
    python scripts/generate_report_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import ensure_dirs, load_config


def plot_ablation_bars(summary, out_path: Path) -> None:
    regimes = [r["regime"] for r in summary]
    metrics = ["test_f1", "test_roc_auc", "tpr_at_0.001_fpr", "tpr_at_0.01_fpr", "notinject_accuracy"]
    labels = ["F1", "AUC", "TPR@0.1%FPR", "TPR@1%FPR", "NotInject Acc"]

    x = np.arange(len(regimes))
    width = 0.15
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (m, lab) in enumerate(zip(metrics, labels)):
        vals = [r.get(m) or 0.0 for r in summary]
        ax.bar(x + i * width, vals, width, label=lab)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(regimes, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Feature Ablation — Key Metrics")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc(results_dir: Path, regimes: list, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for regime in regimes:
        npz = results_dir / regime / "test_scores.npz"
        if not npz.exists():
            continue
        data = np.load(npz)
        fpr, tpr, _ = roc_curve(data["y_true"], data["y_score"])
        ax.plot(fpr, tpr, label=regime)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves by Feature Regime")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    results_dir = Path(cfg["paths"]["results"])
    figures_dir = Path(cfg["paths"]["figures"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "ablation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} missing. Run scripts/run_ablation.py first."
        )
    with summary_path.open() as f:
        summary = json.load(f)

    regimes = [r["regime"] for r in summary]
    plot_ablation_bars(summary, figures_dir / "ablation_metrics.png")
    plot_roc(results_dir, regimes, figures_dir / "roc_curves.png")
    print(f"Figures written under {figures_dir}")


if __name__ == "__main__":
    main()
