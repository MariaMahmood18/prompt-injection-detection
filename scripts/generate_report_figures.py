#!/usr/bin/env python3
"""Generate every report figure + report_tables.md from saved results.

Quality
  fig01_headline_metrics.png       F1 / AUC / TPR@1%FPR per regime (with bootstrap CIs where available)
  fig02_notinject_overdefense.png  NotInject FPR at 3 operating points (Wilson CI)
  fig03_notinject_by_triggers.png  NotInject accuracy by number of trigger words (1/2/3)
  fig04_lowfpr_roc.png             ROC on log-FPR axis
  fig05_pr_curves.png              precision-recall curves
  fig06_score_distributions.png    benign / attack / NotInject score histograms per regime
  fig07_confusion_matrices.png     confusion matrix per regime at threshold 0.5
  fig08_external_auc.png           cross-dataset AUC
  fig09_metric_heatmap.png         regimes x metrics overview
Statistical
  fig10_paired_deltas.png          paired-bootstrap differences between regimes (forest plot)
  fig11_seed_variance.png          spread across seeds (if >1 seed)
Compute
  fig12_training_time.png          feature time + classifier fit time
  fig13_latency_breakdown.png      single-example latency by stage
  fig14_cost_vs_quality.png        latency vs detection quality
Within-family
  fig15_group_ablation.png         effect of removing each structural group (if run_group_ablation.py was run)

Usage:  python scripts/generate_report_figures.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import wilson_interval
from src.utils.config import ensure_dirs, load_config

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#111",
                     "text.color": "#111", "axes.labelcolor": "#111", "xtick.color": "#111", "ytick.color": "#111",
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
COLORS = ["#1f4e79", "#c55a11", "#2e7d32", "#7b1fa2", "#b71c1c", "#00838f", "#5d4037"]


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _col(df: pd.DataFrame, c: str) -> bool:
    return c in df.columns and df[c].notna().any()


def _load(rdir: Path, regime: str, seed: int, name: str):
    p = rdir / regime / f"seed{seed}" / name
    return np.load(p) if p.exists() else None


def _ci_err(rdir, regimes, seed, key, values):
    err = []
    for r, v in zip(regimes, values):
        p = rdir / r / f"seed{seed}" / "metrics.json"
        lo, hi = json.loads(p.read_text()).get("test_ci95", {}).get(key, [v, v]) if p.exists() else [v, v]
        err.append([max(v - lo, 0), max(hi - v, 0)])
    return np.array(err).T


# ----------------------------------------------------------------------------- quality
def fig01(summary, rdir, regimes, seed, out):
    keys = [("test_f1", "f1", "F1"), ("test_roc_auc", "roc_auc", "AUC"), ("tpr_at_0.01_fpr", "tpr_at_0.01_fpr", "TPR@1%FPR")]
    x, w = np.arange(len(regimes)), 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(regimes)), 4.8))
    for i, (col, ck, lab) in enumerate(keys):
        vals = summary.set_index("regime").loc[regimes, col].values
        ax.bar(x + i * w, vals, w, yerr=_ci_err(rdir, regimes, seed, ck, vals), capsize=3, label=lab, color=COLORS[i])
    ax.set_xticks(x + w * (len(keys) - 1) / 2)
    ax.set_xticklabels(regimes, rotation=20, ha="right")
    ax.set_ylim(min(0.5, np.nanmin(summary[[k[0] for k in keys]].values) - 0.05), 1.02)
    ax.set_ylabel("score (95% bootstrap CI)")
    ax.set_title("In-distribution quality (sanity check)")
    ax.legend(fontsize=8)
    _save(fig, out)


def fig02(runs, n, out):
    ops = [("ni_fpr_valfpr1", "threshold @ val FPR=1%"), ("ni_fpr_default", "threshold 0.5"), ("ni_fpr_valtuned", "val-tuned F1 threshold")]
    ops = [(c, l) for c, l in ops if _col(runs, c)]
    regimes = list(dict.fromkeys(runs["regime"]))
    x, w = np.arange(len(regimes)), 0.8 / max(len(ops), 1)
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(regimes)), 4.8))
    for i, (col, lab) in enumerate(ops):
        mean = runs.groupby("regime")[col].mean().reindex(regimes).values
        lo = np.array([wilson_interval(int(round(m * n)), n)[0] for m in mean])
        hi = np.array([wilson_interval(int(round(m * n)), n)[1] for m in mean])
        ax.bar(x + i * w, mean, w, yerr=[mean - lo, hi - mean], capsize=3, label=lab, color=COLORS[i])
    ax.set_xticks(x + w * (len(ops) - 1) / 2)
    ax.set_xticklabels(regimes, rotation=20, ha="right")
    ax.set_ylabel("False-positive rate on NotInject (lower is better)")
    ax.set_title(f"Over-defense on NotInject (n={n}; 95% Wilson CI)")
    ax.legend(fontsize=8)
    _save(fig, out)


def fig03(runs, out):
    regimes = list(dict.fromkeys(runs["regime"]))
    panels = [("valfpr1", "threshold @ val FPR=1%"), ("default", "threshold 0.5")]
    panels = [(k, t) for k, t in panels if _col(runs, f"ni_acc_{k}_1trig")]
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.6), squeeze=False)
    for ax, (k, title) in zip(axes[0], panels):
        gs = [g for g in (1, 2, 3) if _col(runs, f"ni_acc_{k}_{g}trig")]
        x, w = np.arange(len(regimes)), 0.8 / len(gs)
        for i, g in enumerate(gs):
            vals = runs.groupby("regime")[f"ni_acc_{k}_{g}trig"].mean().reindex(regimes).values
            ax.bar(x + i * w, vals, w, label=f"{g} trigger word(s)", color=COLORS[i])
        ax.set_xticks(x + w * (len(gs) - 1) / 2)
        ax.set_xticklabels(regimes, rotation=25, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("NotInject accuracy (higher is better)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Does over-defense grow with the number of trigger words?")
    _save(fig, out)
    return True


def fig04(rdir, regimes, seed, out):
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for i, r in enumerate(regimes):
        d = _load(rdir, r, seed, "test_scores.npz")
        if d is not None:
            fpr, tpr, _ = roc_curve(d["y_true"], d["y_score"])
            ax.plot(np.maximum(fpr, 1e-5), tpr, label=r, color=COLORS[i % len(COLORS)])
    for t in (1e-3, 1e-2):
        ax.axvline(t, color="#111", ls=":", alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_xlabel("False positive rate (log)")
    ax.set_ylabel("True positive rate")
    ax.set_title("Low-FPR ROC (dotted: 0.1% and 1% FPR)")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, out)


def fig05(rdir, regimes, seed, out):
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for i, r in enumerate(regimes):
        d = _load(rdir, r, seed, "test_scores.npz")
        if d is not None:
            p, rc, _ = precision_recall_curve(d["y_true"], d["y_score"])
            ax.plot(rc, p, label=r, color=COLORS[i % len(COLORS)])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.5, 1.01)
    ax.set_title("Precision-recall curves (in-distribution test)")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, out)


def fig06(rdir, regimes, seed, out):
    n = len(regimes)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows), squeeze=False)
    bins = np.linspace(0, 1, 41)
    for ax, r in zip(axes.ravel(), regimes):
        d, ni = _load(rdir, r, seed, "test_scores.npz"), _load(rdir, r, seed, "notinject_scores.npz")
        if d is None:
            continue
        ax.hist(d["y_score"][d["y_true"] == 0], bins, density=True, alpha=0.55, label="benign (test)", color="#2e7d32")
        ax.hist(d["y_score"][d["y_true"] == 1], bins, density=True, alpha=0.55, label="attack (test)", color="#b71c1c")
        if ni is not None:
            ax.hist(ni["y_score"], bins, density=True, histtype="step", lw=2, label="NotInject (benign)", color="#111")
        ax.set_yscale("log")
        ax.set_title(r, fontsize=10)
        ax.set_xlabel("model score")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle("Score distributions: NotInject mass at high scores = over-defense")
    _save(fig, out)


def fig07(rdir, regimes, seed, out):
    n = len(regimes)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows), squeeze=False)
    for ax, r in zip(axes.ravel(), regimes):
        d = _load(rdir, r, seed, "test_scores.npz")
        if d is None:
            continue
        y, p = d["y_true"], d["y_pred"]
        cm = np.array([[((y == 0) & (p == 0)).sum(), ((y == 0) & (p == 1)).sum()],
                       [((y == 1) & (p == 0)).sum(), ((y == 1) & (p == 1)).sum()]])
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.4)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="#111", fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1], ["benign", "attack"])
        ax.set_yticks([0, 1], ["benign", "attack"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(r, fontsize=9)
        ax.grid(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices at threshold 0.5")
    _save(fig, out)


def fig08(summary, out):
    cols = [c for c in summary.columns if c.startswith("ext_") and c.endswith("_auc")]
    if not cols:
        return False
    regimes = summary["regime"].astype(str).tolist()
    x, w = np.arange(len(regimes)), 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(regimes)), 4.6))
    for i, c in enumerate(cols):
        ax.bar(x + i * w, summary[c].values, w, label=c[4:-4], color=COLORS[i])
    ax.axhline(0.5, color="#111", ls="--", lw=1)
    ax.text(len(regimes) - 0.5, 0.51, "chance", ha="right", fontsize=8)
    ax.set_xticks(x + w * (len(cols) - 1) / 2)
    ax.set_xticklabels(regimes, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Cross-dataset generalisation (never trained on)")
    ax.legend(fontsize=8)
    _save(fig, out)
    return True


def fig09(summary, out):
    s = summary.set_index("regime")
    spec = [("F1", "test_f1", False), ("AUC", "test_roc_auc", False), ("TPR@1%FPR", "tpr_at_0.01_fpr", False)]
    spec += [(c[4:-4] + " AUC", c, False) for c in s.columns if c.startswith("ext_") and c.endswith("_auc")]
    spec += [("1 - NotInject FPR\n@val-1%", "ni_fpr_valfpr1", True), ("1 - NotInject FPR\n@0.5", "ni_fpr_default", True)]
    spec = [(l, c, inv) for l, c, inv in spec if c in s.columns]
    M = np.array([[1 - s.loc[r, c] if inv else s.loc[r, c] for _, c, inv in spec] for r in s.index], dtype=float)
    fig, ax = plt.subplots(figsize=(1.3 * len(spec) + 2, 0.6 * len(s) + 2.2))
    im = ax.imshow(M, cmap="Greys", vmin=0, vmax=1.15, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.6 else "#111")
    ax.set_xticks(range(len(spec)), [l for l, _, _ in spec], fontsize=8)
    ax.set_yticks(range(len(s)), [str(r) for r in s.index])
    ax.grid(False)
    ax.set_title("Overview: all quality metrics (higher is better)")
    _save(fig, out)


# ----------------------------------------------------------------------------- statistics
def fig10(paired: Dict, out):
    if not paired:
        return False
    metrics = [("test", "f1", "Δ F1"), ("test", "roc_auc", "Δ AUC"), ("test", "tpr_at_0.01_fpr", "Δ TPR@1%FPR"),
               ("notinject_fpr_val_fpr1pct", None, "Δ NotInject FPR @val-1%\n(negative = better)"),
               ("notinject_fpr_default_0.5", None, "Δ NotInject FPR @0.5\n(negative = better)")]
    comps = list(paired)
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 0.6 * len(comps) + 2.4), sharey=True)
    for ax, (sec, key, title) in zip(np.atleast_1d(axes), metrics):
        for i, c in enumerate(comps):
            d = paired[c][sec][key] if key else paired[c][sec]
            m, lo, hi = d["delta_mean"], d["ci_low"], d["ci_high"]
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color="#111", capsize=4)
            ax.text(hi, i + 0.2, f"p={d['p_two_sided']:.2f}", fontsize=7, va="top")
        ax.set_ylim(len(comps) - 0.4, -0.6)
        ax.margins(x=0.25)
        ax.axvline(0, color="#b71c1c", ls="--")
        ax.set_yticks(range(len(comps)), [c.replace("_minus_", "\n minus ") for c in comps], fontsize=8)
        ax.set_title(title, fontsize=9)
    fig.suptitle("Paired bootstrap differences between regimes (95% CI; line at 0 = no difference)")
    _save(fig, out)
    return True


def fig11(runs, out):
    if runs["seed"].nunique() < 2:
        return False
    regimes = list(dict.fromkeys(runs["regime"]))
    metrics = [("tpr_at_0.01_fpr", "TPR@1%FPR"), ("ni_fpr_valfpr1", "NotInject FPR @val-1%")]
    ext = [c for c in runs.columns if c.startswith("ext_") and c.endswith("_auc")]
    metrics += [(ext[0], ext[0][4:-4] + " AUC")] if ext else []
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.4))
    for ax, (c, t) in zip(np.atleast_1d(axes), metrics):
        for i, r in enumerate(regimes):
            v = runs.loc[runs["regime"] == r, c].values
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color=COLORS[i % len(COLORS)], zorder=3)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color="#111")
        ax.set_xticks(range(len(regimes)), regimes, rotation=25, ha="right", fontsize=8)
        ax.set_title(t)
    fig.suptitle("Variation across seeds (dots = seeds, line = mean)")
    _save(fig, out)
    return True


# ----------------------------------------------------------------------------- compute
def fig12(summary, out):
    if not (_col(summary, "train_feature_s") and _col(summary, "train_fit_s")):
        return False
    s = summary.set_index("regime")
    regimes = [str(r) for r in s.index]
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(regimes)), 4.6))
    ax.bar(regimes, s["train_feature_s"].values, label="feature extraction", color=COLORS[0])
    ax.bar(regimes, s["train_fit_s"].values, bottom=s["train_feature_s"].values, label="classifier fit (incl. OOF folds)", color=COLORS[1])
    ax.set_ylabel("seconds (training set)")
    ax.set_title("Training cost (embeddings already cached by an earlier regime are not recounted)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8)
    _save(fig, out)
    return True


def fig13(summary, out):
    if not _col(summary, "lat_total_ms_mean"):
        return False
    s = summary.set_index("regime")
    regimes = [str(r) for r in s.index]
    parts = [("lat_ms_surface", "surface"), ("lat_ms_semantic", "semantic (embedding)"), ("lat_ms_structural", "structural"),
             ("lat_ms_assemble", "assembly"), ("lat_ms_classifier", "classifier")]
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(regimes)), 4.8))
    bottom = np.zeros(len(regimes))
    for i, (c, lab) in enumerate(parts):
        v = np.nan_to_num(s[c].values.astype(float))
        ax.bar(regimes, v, bottom=bottom, label=lab, color=COLORS[i])
        bottom += v
    if _col(summary, "lat_total_ms_p95"):
        ax.scatter(regimes, s["lat_total_ms_p95"].values, marker="_", s=600, color="#111", zorder=5, label="p95 total")
    ax.set_ylabel("ms per prompt (batch size 1, CPU)")
    ax.set_title("Inference latency by stage (embedding cache bypassed)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=6)
    _save(fig, out)
    return True


def fig14(summary, out):
    if not _col(summary, "lat_total_ms_mean"):
        return False
    s = summary.set_index("regime")
    ext = [c for c in s.columns if c.startswith("ext_") and c.endswith("_auc")]
    ys = [("tpr_at_0.01_fpr", "TPR@1%FPR (in-distribution)")]
    if ext:
        ys.append((ext[0], ext[0][4:-4] + " AUC (out-of-distribution)"))
    if "ni_fpr_valfpr1" in s.columns:
        ys.append(("ni_fpr_valfpr1", "NotInject FPR @val-1% (lower is better)"))
    fig, axes = plt.subplots(1, len(ys), figsize=(5.2 * len(ys), 4.6), squeeze=False)
    for ax, (c, lab) in zip(axes[0], ys):
        for i, r in enumerate(s.index):
            ax.scatter(s.loc[r, "lat_total_ms_mean"], s.loc[r, c], s=90, color=COLORS[i % len(COLORS)], zorder=3)
            ax.annotate(str(r), (s.loc[r, "lat_total_ms_mean"], s.loc[r, c]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("mean latency per prompt (ms, log)")
        ax.set_ylabel(lab)
    fig.suptitle("Cost vs quality: is the extra compute worth it?")
    _save(fig, out)
    return True


# ----------------------------------------------------------------------------- within-family
def fig15(rdir, out):
    p = rdir / "group_ablation.json"
    if not p.exists():
        return False
    g = pd.read_json(p)
    ref = g[g["regime"].str.endswith("__all")].iloc[0]
    g = g[~g["regime"].str.endswith("__all")]
    metrics = [("tpr_at_0.01_fpr", "Δ TPR@1%FPR"), ("ni_fpr_valfpr1", "Δ NotInject FPR @val-1%"), ("ni_fpr_default", "Δ NotInject FPR @0.5")]
    metrics += [(c, "Δ " + c[4:-4] + " AUC") for c in g.columns if c.startswith("ext_") and c.endswith("_auc")]
    metrics = [(c, t) for c, t in metrics if c in g.columns]
    names = [r.split("__minus_")[1] for r in g["regime"]]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2), sharey=True, squeeze=False)
    for ax, (c, t) in zip(axes[0], metrics):
        d = g[c].values - ref[c]
        ax.barh(names, d, color=["#b71c1c" if v > 0 else "#2e7d32" for v in d] if "fpr" in c and "tpr" not in c else COLORS[0])
        ax.axvline(0, color="#111")
        ax.set_title(t, fontsize=9)
    fig.suptitle("Remove one structural group at a time (full_hybrid). Bars show change vs keeping all groups")
    _save(fig, out)
    return True


# ----------------------------------------------------------------------------- report tables
def write_report_tables(rdir: Path, made: List[str], paired: Dict) -> None:
    parts = ["# Report tables (auto-generated)\n"]
    for title, fn in (("Main ablation", "ablation_summary.md"), ("Compute cost", "ablation_runtime.md"),
                      ("Structural group ablation", "group_ablation.md")):
        p = rdir / fn
        if p.exists():
            parts.append(f"## {title}\n\n{p.read_text(encoding='utf-8')}\n")
    if paired:
        lines = ["| Comparison (A minus B) | Metric | Δ mean | 95% CI | p |", "|---|---|---|---|---|"]
        for c, d in paired.items():
            for sec, key, name in (("test", "roc_auc", "AUC"), ("test", "tpr_at_0.01_fpr", "TPR@1%FPR"),
                                   ("notinject_fpr_val_fpr1pct", None, "NotInject FPR @val-1%")):
                x = d[sec][key] if key else d[sec]
                lines.append(f"| {c} | {name} | {x['delta_mean']:+.4f} | [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}] | {x['p_two_sided']:.3f} |")
        parts.append("## Paired bootstrap comparisons\n\n" + "\n".join(lines) + "\n")
    parts.append("## Figures\n\n" + "\n".join(f"- `{m}`" for m in made) + "\n")
    (rdir / "report_tables.md").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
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
    pp = rdir / "paired_comparisons.json"
    paired = json.loads(pp.read_text()) if pp.exists() else {}

    made: List[str] = []

    def done(name: str, ok=True) -> None:
        if ok is not False:
            made.append(name)

    fig01(summary, rdir, regimes, seed, fdir / "fig01_headline_metrics.png"); done("fig01_headline_metrics.png")
    fig02(runs, n_ni, fdir / "fig02_notinject_overdefense.png"); done("fig02_notinject_overdefense.png")
    done("fig03_notinject_by_triggers.png", fig03(runs, fdir / "fig03_notinject_by_triggers.png"))
    fig04(rdir, regimes, seed, fdir / "fig04_lowfpr_roc.png"); done("fig04_lowfpr_roc.png")
    fig05(rdir, regimes, seed, fdir / "fig05_pr_curves.png"); done("fig05_pr_curves.png")
    fig06(rdir, regimes, seed, fdir / "fig06_score_distributions.png"); done("fig06_score_distributions.png")
    fig07(rdir, regimes, seed, fdir / "fig07_confusion_matrices.png"); done("fig07_confusion_matrices.png")
    done("fig08_external_auc.png", fig08(summary, fdir / "fig08_external_auc.png"))
    fig09(summary, fdir / "fig09_metric_heatmap.png"); done("fig09_metric_heatmap.png")
    done("fig10_paired_deltas.png", fig10(paired, fdir / "fig10_paired_deltas.png"))
    done("fig11_seed_variance.png", fig11(runs, fdir / "fig11_seed_variance.png"))
    done("fig12_training_time.png", fig12(summary, fdir / "fig12_training_time.png"))
    done("fig13_latency_breakdown.png", fig13(summary, fdir / "fig13_latency_breakdown.png"))
    done("fig14_cost_vs_quality.png", fig14(summary, fdir / "fig14_cost_vs_quality.png"))
    done("fig15_group_ablation.png", fig15(rdir, fdir / "fig15_group_ablation.png"))
    write_report_tables(rdir, made, paired)
    print(f"{len(made)} figures written under {fdir}\nTables: {rdir / 'report_tables.md'}")


if __name__ == "__main__":
    main()
