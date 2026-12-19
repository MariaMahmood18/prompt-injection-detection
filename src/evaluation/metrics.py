"""Evaluation metrics including low-FPR operating points."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float,
) -> float:
    """Return the maximum TPR achievable at a false-positive rate <= target_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    # fpr is sorted ascending
    eligible = tpr[fpr <= target_fpr]
    if len(eligible) == 0:
        return 0.0
    return float(eligible.max())


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float],
    tpr_fpr_targets: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Compute the full metric suite required by the project."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score).astype(float)

    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    # ROC-AUC / AP — only defined when both classes present
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["average_precision"] = float(average_precision_score(y_true, y_score))
    else:
        out["roc_auc"] = float("nan")
        out["average_precision"] = float("nan")

    targets = tpr_fpr_targets or [0.001, 0.01]
    for t in targets:
        key = f"tpr_at_{t:g}_fpr"
        if len(np.unique(y_true)) > 1:
            out[key] = tpr_at_fpr(y_true, y_score, t)
        else:
            out[key] = float("nan")

    return out


def notinject_accuracy(y_pred: Sequence[int]) -> float:
    """NotInject contains only benign samples; accuracy = fraction predicted 0."""
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_pred) == 0:
        return float("nan")
    return float((y_pred == 0).mean())
