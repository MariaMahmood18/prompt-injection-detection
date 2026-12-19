#!/usr/bin/env python3
"""Generate report figures from saved ablation results.

Produces (under paths.figures):
  fig1_notinject_overdefense.png  NotInject FPR at fixed operating points (headline)
  fig2_lowfpr_roc.png             ROC on a log-FPR axis (TPR@0.1% / 1% FPR region)
  fig3_tpr_at_fpr.png             TPR@1%FPR / TPR@0.1%FPR with bootstrap CIs
  fig4_external_auc.png           cross-dataset AUC (if external sets were evaluated)

Usage:
    python scripts/generate_report_figures.py [--config configs/default.yaml]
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
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import wilson_interval
from src.utils.config import ensure_dirs, load_config


def fig_notinject(runs: pd.DataFrame, n: int, out: Path) -> None:
    ops = [("ni_fpr_valfpr1", "threshold @ val FPR=1%"), ("ni_fpr_default", "threshold 0.5"),
           ("ni_fpr_valtuned", "val-tuned F1 threshold")]
    ops = [(c, l) for c, l in ops if c in runs.columns]
    regimes = list(dict.fromkeys(runs["regime"]))
    x, w = np.arange(len(regimes)), 0.8 / max(len(ops), 1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (col, lab) in enumerate(ops):
        g = runs.groupby("regime")[col]
        mean = g.mean().reindex(regimes).values
        lo = np.array([wilson_interval(int(round(m * n)), n)[0] for m in mean])
        hi = np.array([wilson_interval(int(round(m * n)), n)[1] for m in mean])
        ax.bar(x + i * w, mean, w, yerr=[mean - lo, hi - mean], capsize=3, label=lab)
    ax.set_xticks(x + w * (len(ops) - 1) / 2)
    ax.set_xticklabels(regimes, rotation=15)
    ax.set_ylabel("False-positive rate on NotInject (lower is better)")
    ax.set_title(f"Over-defense on NotInject (n={n}; 95% Wilson CI)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_lowfpr_roc(results_dir: Path, regimes, seed: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for r in regimes:
        p = results_dir / r / f"seed{seed}" / "test_scores.npz"
        if p.exists():
            d = np.load(p)
            fpr, tpr, _ = roc_curve(d["y_true"], d["y_score"])
            ax.plot(np.maximum(fpr, 1e-5), tpr, label=r)
    for t in (1e-3, 1e-2):
        ax.axvline(t, color="k", ls=":", alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_xlabel("False positive rate (log)")
    ax.set_ylabel("True positive rate")
    ax.set_title("Low-FPR ROC by feature regime")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_tpr(results_dir: Path, regimes, seed: int, out: Path) -> None:
    keys = [("tpr_at_0.01_fpr", "TPR@1%FPR"), ("tpr_at_0.001_fpr", "TPR@0.1%FPR")]
    x, w = np.arange(len(regimes)), 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (k, lab) in enumerate(keys):
        vals, err = [], []
        for r in regimes:
            m = json.loads((results_dir / r / f"seed{seed}" / "metrics.json").read_text())
            v = m["test_metrics"][k]
            lo, hi = m.get("test_ci95", {}).get(k, [v, v])
            vals.append(v)
            err.append([max(v - lo, 0), max(hi - v, 0)])
        ax.bar(x + i * w, vals, w, yerr=np.array(err).T, capsize=3, label=lab)
    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(regimes, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("TPR (95% bootstrap CI)")
    ax.set_title("Detection at low false-positive rates (in-distribution test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_external(summary: pd.DataFrame, out: Path) -> bool:
    cols = [c for c in summary.columns if c.startswith("ext_") and c.endswith("_auc")]
    if not cols:
        return False
    regimes = summary["regime"].astype(str).tolist()
    x, w = np.arange(len(regimes)), 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, c in enumerate(cols):
        ax.bar(x + i * w, summary[c].values, w, label=c[4:-4])
    ax.set_xticks(x + w * (len(cols) - 1) / 2)
    ax.set_xticklabels(regimes, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Cross-dataset generalisation (never trained on)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    rdir, fdir = Path(cfg["paths"]["results"]), Path(cfg["paths"]["figures"])
    fdir.mkdir(parents=True, exist_ok=True)
    if not (rdir / "ablation_runs.json").exists():
        raise FileNotFoundError("ablation_runs.json missing. Run scripts/run_ablation.py first.")
    runs = pd.read_json(rdir / "ablation_runs.json")
    summary = pd.read_json(rdir / "ablation_summary.json")
    regimes = list(dict.fromkeys(runs["regime"]))
    seed = int(runs["seed"].iloc[0])
    n_ni = int(json.loads((rdir / regimes[0] / f"seed{seed}" / "metrics.json").read_text())["notinject_n"])

    fig_notinject(runs, n_ni, fdir / "fig1_notinject_overdefense.png")
    fig_lowfpr_roc(rdir, regimes, seed, fdir / "fig2_lowfpr_roc.png")
    fig_tpr(rdir, regimes, seed, fdir / "fig3_tpr_at_fpr.png")
    fig_external(summary, fdir / "fig4_external_auc.png")
    print(f"Figures written under {fdir}")


if __name__ == "__main__":
    main()
