"""Classifier factories (CPU-only classical models)."""

from __future__ import annotations

from typing import Any, Dict

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_classifier(cfg: Dict[str, Any]):
    """Return an unfitted sklearn-compatible classifier according to config."""
    name = cfg.get("models", {}).get("primary", "lightgbm").lower()
    seed = int(cfg.get("seed", 42))

    if name == "logistic":
        p = cfg["models"].get("logistic", {})
        return LogisticRegression(
            C=float(p.get("C", 1.0)),
            max_iter=int(p.get("max_iter", 1000)),
            class_weight=p.get("class_weight", "balanced"),
            solver="saga",
            random_state=seed,
            n_jobs=p.get("n_jobs", -1),
        )

    if name == "lightgbm":
        import lightgbm as lgb

        p = cfg["models"].get("lightgbm", {})
        return lgb.LGBMClassifier(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            num_leaves=int(p.get("num_leaves", 63)),
            max_depth=int(p.get("max_depth", -1)),
            min_child_samples=int(p.get("min_child_samples", 40)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            class_weight=p.get("class_weight", "balanced"),
            random_state=seed,
            n_jobs=p.get("n_jobs", -1),
            verbose=int(p.get("verbose", -1)),
        )

    raise ValueError(f"Unknown model type: {name}")
