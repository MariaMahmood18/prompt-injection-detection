"""Classifier factories (CPU-only classical models).

`stacked` (default) keeps the ablation controlled and cheap:

  level 1  logistic regression on the SPARSE TF-IDF block, scored out-of-fold
  level 2  gradient-boosted trees on [level-1 logit | dense features]

Dense features = trigger indicators + stats (surface), embeddings + prototype
similarities (semantic), structural heuristics. The same architecture is used
for every regime, so differences between regimes come from the features.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).astype(int)
    n, k = len(y), 2
    counts = np.bincount(y, minlength=2).astype(float)
    cw = np.where(counts > 0, n / (k * np.maximum(counts, 1)), 0.0)
    return cw[y]


def _make_gbm(kind: str, p: Dict[str, Any], seed: int, n_jobs: int):
    use_lgb = kind in ("auto", "lightgbm")
    if use_lgb:
        try:
            import lightgbm as lgb

            return lgb.LGBMClassifier(
                n_estimators=int(p.get("n_estimators", 300)),
                learning_rate=float(p.get("learning_rate", 0.06)),
                num_leaves=int(p.get("num_leaves", 31)),
                min_child_samples=int(p.get("min_child_samples", 40)),
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=float(p.get("reg_lambda", 1.0)),
                random_state=seed, n_jobs=n_jobs, verbose=-1,
            )
        except ImportError:
            if kind == "lightgbm":
                raise
    return HistGradientBoostingClassifier(
        max_iter=int(p.get("n_estimators", 300)),
        learning_rate=float(p.get("learning_rate", 0.06)),
        max_leaf_nodes=int(p.get("num_leaves", 31)),
        min_samples_leaf=int(p.get("min_child_samples", 40)),
        l2_regularization=float(p.get("reg_lambda", 1.0)),
        random_state=seed,
    )


class StackedClassifier(BaseEstimator, ClassifierMixin):
    """Sparse-text logistic model stacked under a gradient-boosted tree model."""

    def __init__(
        self,
        n_text_features: int = 0,
        n_splits: int = 5,
        l1_C: float = 4.0,
        gbm: str = "auto",
        gbm_params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        n_jobs: int = 1,
    ):
        self.n_text_features = n_text_features
        self.n_splits = n_splits
        self.l1_C = l1_C
        self.gbm = gbm
        self.gbm_params = gbm_params
        self.random_state = random_state
        self.n_jobs = n_jobs

    # -- helpers ------------------------------------------------------------
    def _split(self, X):
        X = X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)
        n = int(self.n_text_features)
        text = X[:, :n] if n > 0 else None
        dense = X[:, n:].toarray().astype(np.float32) if X.shape[1] > n else np.zeros((X.shape[0], 0), np.float32)
        return text, dense

    def _l1(self):
        return LogisticRegression(C=self.l1_C, solver="liblinear", max_iter=200, random_state=self.random_state)

    def _stack_matrix(self, score, dense):
        cols = ([score.reshape(-1, 1)] if score is not None else []) + [dense]
        return np.hstack(cols).astype(np.float32)

    # -- sklearn API --------------------------------------------------------
    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y).astype(int)
        w = _balanced_weights(y) * (np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float))
        text, dense = self._split(X)
        self.classes_ = np.array([0, 1])

        oof = None
        self.l1_ = None
        if text is not None:
            oof = np.zeros(len(y), dtype=np.float64)
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            folds = list(skf.split(np.zeros(len(y)), y))

            def _fold(tr, te):
                m = self._l1().fit(text[tr], y[tr], sample_weight=w[tr])
                return te, m.decision_function(text[te])

            n_par = max(1, min(int(self.n_jobs) if int(self.n_jobs) > 0 else len(folds), len(folds)))
            for te, sc in Parallel(n_jobs=n_par)(delayed(_fold)(tr, te) for tr, te in folds):
                oof[te] = sc
            self.l1_ = self._l1().fit(text, y, sample_weight=w)

        self.l2_ = _make_gbm(self.gbm, self.gbm_params or {}, self.random_state, self.n_jobs)
        self.l2_.fit(self._stack_matrix(oof, dense), y, sample_weight=w)
        return self

    def predict_proba(self, X):
        text, dense = self._split(X)
        score = self.l1_.decision_function(text) if self.l1_ is not None else None
        return self.l2_.predict_proba(self._stack_matrix(score, dense))

    def predict(self, X, threshold: float = 0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def build_classifier(cfg: Dict[str, Any], n_text_features: int = 0, seed: Optional[int] = None):
    """Return an unfitted classifier according to config."""
    name = cfg.get("models", {}).get("primary", "stacked").lower()
    seed = int(seed if seed is not None else cfg.get("seed", 42))
    n_jobs = int(cfg.get("runtime", {}).get("n_jobs", 2))

    if name == "stacked":
        p = cfg["models"].get("stacked", {})
        return StackedClassifier(
            n_text_features=n_text_features,
            n_splits=int(p.get("n_splits", 5)),
            l1_C=float(p.get("l1_C", 4.0)),
            gbm=p.get("gbm", "auto"),
            gbm_params=p,
            random_state=seed,
            n_jobs=n_jobs,
        )

    if name == "logistic":
        p = cfg["models"].get("logistic", {})
        return LogisticRegression(
            C=float(p.get("C", 1.0)), max_iter=int(p.get("max_iter", 1000)),
            class_weight=p.get("class_weight", "balanced"), solver="saga",
            random_state=seed, n_jobs=p.get("n_jobs", -1),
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
            random_state=seed, n_jobs=p.get("n_jobs", -1), verbose=int(p.get("verbose", -1)),
        )

    raise ValueError(f"Unknown model type: {name}")
