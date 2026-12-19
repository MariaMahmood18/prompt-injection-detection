"""End-to-end train / evaluate pipeline for one ablation regime."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.evaluation.error_analysis import collect_errors
from src.evaluation.metrics import compute_metrics, notinject_accuracy
from src.features.combiner import build_feature_extractor
from src.models.classifiers import build_classifier
from src.utils.logging import setup_logging

logger = setup_logging(__name__)


def _predict_scores(clf, X):
    """Return positive-class scores (probability or decision function)."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    if hasattr(clf, "decision_function"):
        # map decision function to (0,1) via sigmoid for metric compatibility
        from scipy.special import expit

        return expit(clf.decision_function(X))
    return clf.predict(X).astype(float)


def train_regime(
    regime: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit feature extractor + classifier for one ablation regime.

    Returns a dict with fitted objects and validation metrics.
    """
    logger.info("=== Training regime: %s ===", regime)
    fe = build_feature_extractor(regime, cfg)
    clf = build_classifier(cfg)

    t0 = time.time()
    logger.info("Fitting feature extractor on %d training texts ...", len(train_df))
    fe.fit(train_df["text"].tolist(), train_df["label"].values)
    X_train = fe.transform(train_df["text"].tolist())
    X_val = fe.transform(val_df["text"].tolist())
    logger.info(
        "Feature matrix shapes — train: %s, val: %s (elapsed %.1fs)",
        X_train.shape,
        X_val.shape,
        time.time() - t0,
    )

    t1 = time.time()
    logger.info("Fitting classifier (%s) ...", cfg["models"]["primary"])
    clf.fit(X_train, train_df["label"].values)
    logger.info("Classifier fit done in %.1fs", time.time() - t1)

    # Validation metrics
    val_pred = clf.predict(X_val)
    val_score = _predict_scores(clf, X_val)
    val_metrics = compute_metrics(
        val_df["label"].values,
        val_pred,
        val_score,
        tpr_fpr_targets=cfg["evaluation"].get("tpr_at_fpr_targets", [0.001, 0.01]),
    )
    logger.info("Validation metrics (%s): %s", regime, val_metrics)

    # Persist
    model_dir = Path(cfg["paths"]["models"]) / regime
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fe, model_dir / "feature_extractor.joblib")
    joblib.dump(clf, model_dir / "classifier.joblib")
    with (model_dir / "val_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)

    return {
        "regime": regime,
        "feature_extractor": fe,
        "classifier": clf,
        "val_metrics": val_metrics,
        "X_train_shape": tuple(X_train.shape),
        "feature_names": fe.get_feature_names_out().tolist(),
    }


def evaluate_regime(
    regime: str,
    test_df: pd.DataFrame,
    notinject_df: pd.DataFrame,
    cfg: Dict[str, Any],
    fe=None,
    clf=None,
) -> Dict[str, Any]:
    """Evaluate a trained regime on test + NotInject; save metrics & errors."""
    model_dir = Path(cfg["paths"]["models"]) / regime
    if fe is None:
        fe = joblib.load(model_dir / "feature_extractor.joblib")
    if clf is None:
        clf = joblib.load(model_dir / "classifier.joblib")

    logger.info("=== Evaluating regime: %s ===", regime)

    # Test set
    t0 = time.time()
    X_test = fe.transform(test_df["text"].tolist())
    test_pred = clf.predict(X_test)
    test_score = _predict_scores(clf, X_test)
    test_latency = (time.time() - t0) / max(len(test_df), 1)

    test_metrics = compute_metrics(
        test_df["label"].values,
        test_pred,
        test_score,
        tpr_fpr_targets=cfg["evaluation"].get("tpr_at_fpr_targets", [0.001, 0.01]),
    )
    test_metrics["avg_inference_seconds_per_example"] = test_latency
    logger.info("Test metrics (%s): %s", regime, test_metrics)

    # NotInject (all benign)
    X_ni = fe.transform(notinject_df["text"].tolist())
    ni_pred = clf.predict(X_ni)
    ni_score = _predict_scores(clf, X_ni)
    ni_acc = notinject_accuracy(ni_pred)
    logger.info("NotInject accuracy (%s): %.4f", regime, ni_acc)

    # Error analysis on test
    ea_cfg = cfg["evaluation"].get("error_analysis", {})
    errors = collect_errors(
        test_df["text"].tolist(),
        test_df["label"].values,
        test_pred,
        test_score,
        n_fp=ea_cfg.get("n_fp_examples", 15),
        n_fn=ea_cfg.get("n_fn_examples", 15),
    )

    # Persist results
    results_dir = Path(cfg["paths"]["results"]) / regime
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "regime": regime,
        "test_metrics": test_metrics,
        "notinject_accuracy": ni_acc,
        "notinject_n": len(notinject_df),
        "errors": errors,
    }
    with (results_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Also save raw scores for ROC plotting later
    np.savez_compressed(
        results_dir / "test_scores.npz",
        y_true=test_df["label"].values.astype(int),
        y_pred=test_pred.astype(int),
        y_score=test_score.astype(float),
    )
    np.savez_compressed(
        results_dir / "notinject_scores.npz",
        y_pred=ni_pred.astype(int),
        y_score=ni_score.astype(float),
    )

    return payload
