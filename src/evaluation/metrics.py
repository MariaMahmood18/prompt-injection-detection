"""Evaluation metrics: point estimates, bootstrap CIs, paired comparisons.

Conventions
-----------
* Predictions are `score >= threshold`.
* TPR@FPR=a is the best TPR whose FPR is <= a (ties handled conservatively).
* TPR@0.1%FPR is only *resolvable* with >= ~10 expected false positives, i.e.
  >= 10,000 benign examples. `compute_metrics` reports `n_negatives` and a
  `..._resolvable` flag so unreliable numbers are visible in the results.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

MIN_EXPECTED_FP = 10


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------
def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    """Max TPR achievable at FPR <= target_fpr."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    k = int(np.floor(target_fpr * len(neg)))  # allowed false positives
    if k >= len(neg):
        return 1.0
    t = np.sort(neg)[::-1][k]  # (k+1)-th highest negative; predict positive iff score > t
    return float((pos > t).mean())


def threshold_for_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold (score >= thr) with FPR <= target on the given data."""
    neg = np.sort(np.asarray(y_score, float)[np.asarray(y_true).astype(int) == 0])[::-1]
    if len(neg) == 0:
        return 0.5
    k = int(np.floor(target_fpr * len(neg)))
    if k >= len(neg):
        return float(neg.min())
    return float(np.nextafter(neg[k], np.inf))


def select_threshold(y_true, y_score, strategy: str = "max_f1", fpr_target: float = 0.01) -> float:
    """Choose an operating threshold on VALIDATION data only.

    max_f1 : middle of the plateau of thresholds attaining the best F1
    fpr    : the lowest threshold whose FPR <= fpr_target
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, float)
    if strategy == "fpr":
        return threshold_for_fpr(y_true, y_score, fpr_target)
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    if len(f1) == 0:
        return 0.5
    best = np.where(np.isclose(f1, f1.max()))[0]
    return float((thr[best[0]] + thr[best[-1]]) / 2.0)


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def fpr_recall_at(y_true, y_score, thr: float) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(y_score) >= thr
    neg, pos = y_true == 0, y_true == 1
    return {
        "fpr": float(pred[neg].mean()) if neg.any() else float("nan"),
        "recall": float(pred[pos].mean()) if pos.any() else float("nan"),
        "threshold": float(thr),
    }


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float],
    tpr_fpr_targets: Optional[List[float]] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n_neg, n_pos = int((y_true == 0).sum()), int((y_true == 1).sum())

    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_negatives": n_neg,
        "n_positives": n_pos,
    }
    two_class = n_neg > 0 and n_pos > 0
    out["roc_auc"] = float(roc_auc_score(y_true, y_score)) if two_class else float("nan")
    out["average_precision"] = float(average_precision_score(y_true, y_score)) if two_class else float("nan")
    for t in tpr_fpr_targets or [0.001, 0.01]:
        out[f"tpr_at_{t:g}_fpr"] = tpr_at_fpr(y_true, y_score, t) if two_class else float("nan")
        out[f"tpr_at_{t:g}_fpr_resolvable"] = float(n_neg * t >= MIN_EXPECTED_FP)
    return out


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def _stratified_idx(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def _fast_metrics(y, score, pred, targets) -> Dict[str, float]:
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1.0)
    out = {"f1": f1, "roc_auc": float(roc_auc_score(y, score))}
    for t in targets:
        out[f"tpr_at_{t:g}_fpr"] = tpr_at_fpr(y, score, t)
    return out


def bootstrap_ci(
    y_true, y_score, y_pred, targets=(0.001, 0.01), n_boot: int = 500, seed: int = 0, alpha: float = 0.05
) -> Dict[str, List[float]]:
    """Stratified percentile bootstrap CIs for F1, ROC-AUC and TPR@FPR."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, float)
    p = np.asarray(y_pred).astype(int)
    rng = np.random.default_rng(seed)
    draws: Dict[str, List[float]] = {}
    for _ in range(n_boot):
        idx = _stratified_idx(y, rng)
        for k, v in _fast_metrics(y[idx], s[idx], p[idx], targets).items():
            draws.setdefault(k, []).append(v)
    return {
        k: [float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2)))]
        for k, v in draws.items()
    }


def paired_bootstrap(
    y_true, score_a, score_b, pred_a, pred_b, targets=(0.001, 0.01), n_boot: int = 500, seed: int = 0
) -> Dict[str, Dict[str, float]]:
    """Paired bootstrap of metric(A) - metric(B) on the SAME resampled rows."""
    y = np.asarray(y_true).astype(int)
    sa, sb = np.asarray(score_a, float), np.asarray(score_b, float)
    pa, pb = np.asarray(pred_a).astype(int), np.asarray(pred_b).astype(int)
    rng = np.random.default_rng(seed)
    deltas: Dict[str, List[float]] = {}
    for _ in range(n_boot):
        idx = _stratified_idx(y, rng)
        ma = _fast_metrics(y[idx], sa[idx], pa[idx], targets)
        mb = _fast_metrics(y[idx], sb[idx], pb[idx], targets)
        for k in ma:
            deltas.setdefault(k, []).append(ma[k] - mb[k])
    out = {}
    for k, v in deltas.items():
        v = np.asarray(v)
        p = 2 * min((v <= 0).mean(), (v >= 0).mean())
        out[k] = {
            "delta_mean": float(v.mean()),
            "ci_low": float(np.percentile(v, 2.5)),
            "ci_high": float(np.percentile(v, 97.5)),
            "p_two_sided": float(min(1.0, p)),
        }
    return out


def paired_bootstrap_fpr(pred_a, pred_b, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Paired bootstrap of FPR(A) - FPR(B) on an all-benign set (e.g. NotInject)."""
    a, b = np.asarray(pred_a).astype(int), np.asarray(pred_b).astype(int)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        d[i] = a[idx].mean() - b[idx].mean()
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {
        "fpr_a": float(a.mean()), "fpr_b": float(b.mean()),
        "delta_mean": float(d.mean()),
        "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
        "p_two_sided": float(min(1.0, p)),
    }


# ---------------------------------------------------------------------------
# NotInject (all benign)
# ---------------------------------------------------------------------------
def notinject_accuracy(y_pred: Sequence[int]) -> float:
    """NotInject contains only benign samples; accuracy = fraction predicted 0."""
    y_pred = np.asarray(y_pred).astype(int)
    return float("nan") if len(y_pred) == 0 else float((y_pred == 0).mean())


def notinject_report(scores, thresholds: Dict[str, float], groups: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Accuracy / FPR (with Wilson CI) at several named thresholds, overall and per group."""
    scores = np.asarray(scores, float)
    groups = np.asarray(groups) if groups is not None else None
    out: Dict[str, Any] = {"n": int(len(scores)), "mean_score": float(scores.mean()) if len(scores) else float("nan")}
    for name, thr in thresholds.items():
        flagged = scores >= thr
        k, n = int(flagged.sum()), len(scores)
        lo, hi = wilson_interval(k, n)
        entry: Dict[str, Any] = {
            "threshold": float(thr), "accuracy": 1.0 - k / max(n, 1), "fpr": k / max(n, 1),
            "fpr_ci": [lo, hi],
        }
        if groups is not None:
            entry["by_group"] = {
                str(g): {"n": int((groups == g).sum()), "accuracy": float(1.0 - flagged[groups == g].mean())}
                for g in sorted(set(groups.tolist()))
            }
        out[name] = entry
    return out
