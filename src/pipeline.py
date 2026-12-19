"""End-to-end train / evaluate pipeline for one ablation regime and one seed."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.evaluation.error_analysis import collect_errors
from src.evaluation.metrics import (
    bootstrap_ci,
    compute_metrics,
    fpr_recall_at,
    notinject_accuracy,
    notinject_report,
    select_threshold,
    threshold_for_fpr,
)
from src.features.combiner import build_feature_extractor
from src.features.surface import trigger_hit_mask
from src.models.classifiers import build_classifier
from src.utils.logging import setup_logging

logger = setup_logging(__name__)


def _scores(clf, X) -> np.ndarray:
    """Positive-class score in [0, 1]."""
    if hasattr(clf, "predict_proba"):
        return np.asarray(clf.predict_proba(X))[:, 1]
    from scipy.special import expit

    return expit(clf.decision_function(X))


def _rss_mb() -> Optional[float]:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / 1e6
    except Exception:
        return None


def _dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.glob("*") if p.is_file()) / 1e6


def training_weights(texts, y, cfg: Dict[str, Any]) -> np.ndarray:
    """Hard-negative weights: benign rows that contain trigger phrases count more."""
    w = np.ones(len(y), dtype=float)
    hn = float(cfg.get("training", {}).get("hard_negative_weight", 1.0))
    if hn != 1.0:
        mask = trigger_hit_mask(texts) & (np.asarray(y) == 0)
        w[mask] = hn
        logger.info("Hard-negative weighting x%.1f applied to %d / %d benign rows", hn, int(mask.sum()), int((np.asarray(y) == 0).sum()))
    return w


def measure_latency(fe, clf, texts, n: int = 200, warmup: int = 5) -> Dict[str, Any]:
    """Single-example latency with a per-stage breakdown.

    The embedding cache is bypassed (otherwise semantic regimes look free).
    """
    texts = list(texts)[: max(n, 1)]
    sem = fe._semantic
    old_cache = sem.cache_dir if sem is not None else None
    if sem is not None:
        sem.cache_dir = None
    try:
        for t in texts[:warmup]:  # loads the embedding model, warms caches
            fe.transform([t])
        families = [("surface", fe._surface), ("semantic", fe._semantic), ("structural", fe._structural)]
        stage = {name: [] for name, ext in families if ext is not None}
        asm, clf_t, total = [], [], []
        for t in texts:
            t0 = time.perf_counter()
            blocks = []
            for name, ext in families:
                if ext is None:
                    continue
                s = time.perf_counter()
                blocks.append(ext.transform([t]))
                stage[name].append(time.perf_counter() - s)
            s = time.perf_counter()
            X = fe._assemble(blocks)
            asm.append(time.perf_counter() - s)
            s = time.perf_counter()
            _scores(clf, X)
            clf_t.append(time.perf_counter() - s)
            total.append(time.perf_counter() - t0)
    finally:
        if sem is not None:
            sem.cache_dir = old_cache
    ms = lambda a: float(np.mean(a) * 1000)
    return {
        "n": len(texts), "batch_size": 1,
        "total_ms_mean": ms(total), "total_ms_p50": float(np.percentile(total, 50) * 1000),
        "total_ms_p95": float(np.percentile(total, 95) * 1000),
        "stage_ms": {k: ms(v) for k, v in stage.items()}, "assemble_ms": ms(asm), "classifier_ms": ms(clf_t),
    }


def _dirs(cfg: Dict[str, Any], regime: str, seed: int):
    mdir = Path(cfg["paths"]["models"]) / regime / f"seed{seed}"
    rdir = Path(cfg["paths"]["results"]) / regime / f"seed{seed}"
    mdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)
    return mdir, rdir


def train_regime(
    regime: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: Dict[str, Any],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit feature extractor + classifier for one regime; pick thresholds on VAL only."""
    seed = int(seed if seed is not None else cfg.get("seed", 42))
    logger.info("=== Training regime: %s (seed %d) ===", regime, seed)
    fe = build_feature_extractor(regime, cfg, seed=seed)

    t_all = time.time()
    t0 = time.time()
    y_train = train_df["label"].values
    X_train = fe.fit_transform(train_df["text"].tolist(), y_train)
    feature_train_s = time.time() - t0
    t0 = time.time()
    X_val = fe.transform(val_df["text"].tolist())
    feature_val_s = time.time() - t0
    logger.info("Feature matrices train=%s val=%s (%.1fs + %.1fs)", X_train.shape, X_val.shape, feature_train_s, feature_val_s)

    clf = build_classifier(cfg, n_text_features=fe.n_text_features_, seed=seed)
    w = training_weights(train_df["text"].tolist(), y_train, cfg)
    t1 = time.time()
    try:
        clf.fit(X_train, y_train, sample_weight=w)
    except TypeError:  # estimator without sample_weight support
        clf.fit(X_train, y_train)
    classifier_fit_s = time.time() - t1
    logger.info("Classifier fit in %.1fs", classifier_fit_s)

    ecfg = cfg["evaluation"]
    targets = ecfg.get("tpr_at_fpr_targets", [0.001, 0.01])
    y_val = val_df["label"].values
    s_val = _scores(clf, X_val)
    tcfg = ecfg.get("threshold", {})
    thresholds = {
        "default_0.5": 0.5,
        "val_" + tcfg.get("strategy", "max_f1"): select_threshold(
            y_val, s_val, tcfg.get("strategy", "max_f1"), float(tcfg.get("fpr_target", 0.01))
        ),
        "val_fpr1pct": threshold_for_fpr(y_val, s_val, float(ecfg.get("notinject_reference_fpr", 0.01))),
    }
    val_metrics = compute_metrics(y_val, (s_val >= 0.5).astype(int), s_val, targets)
    logger.info("Val (%s): F1=%.4f AUC=%.4f thresholds=%s", regime, val_metrics["f1"], val_metrics["roc_auc"], thresholds)

    mdir, _ = _dirs(cfg, regime, seed)
    joblib.dump(fe, mdir / "feature_extractor.joblib")
    joblib.dump(clf, mdir / "classifier.joblib")
    (mdir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (mdir / "val_metrics.json").write_text(json.dumps(val_metrics, indent=2))
    timings = {
        "feature_train_s": feature_train_s, "feature_val_s": feature_val_s, "classifier_fit_s": classifier_fit_s,
        "total_train_s": time.time() - t_all, "n_train": int(len(train_df)),
        "model_size_mb": _dir_size_mb(mdir), "rss_mb": _rss_mb(),
    }
    (mdir / "timings.json").write_text(json.dumps(timings, indent=2))

    return {
        "regime": regime, "seed": seed, "feature_extractor": fe, "classifier": clf,
        "val_metrics": val_metrics, "thresholds": thresholds, "timings": timings,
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
    thresholds: Optional[Dict[str, float]] = None,
    external: Optional[Dict[str, pd.DataFrame]] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate on in-distribution test, NotInject and external OOD sets."""
    seed = int(seed if seed is not None else cfg.get("seed", 42))
    mdir, rdir = _dirs(cfg, regime, seed)
    if fe is None:
        fe = joblib.load(mdir / "feature_extractor.joblib")
    if clf is None:
        clf = joblib.load(mdir / "classifier.joblib")
    if thresholds is None:
        thresholds = json.loads((mdir / "thresholds.json").read_text())
    ecfg = cfg["evaluation"]
    targets = ecfg.get("tpr_at_fpr_targets", [0.001, 0.01])
    logger.info("=== Evaluating regime: %s (seed %d) ===", regime, seed)

    # ---- in-distribution test ----
    X_test = fe.transform(test_df["text"].tolist())
    s_test = _scores(clf, X_test)
    y_test = test_df["label"].values
    pred05 = (s_test >= 0.5).astype(int)
    test_metrics = compute_metrics(y_test, pred05, s_test, targets)
    tuned_key = [k for k in thresholds if k.startswith("val_") and k != "val_fpr1pct"]
    metrics_tuned = {}
    for k in tuned_key + ["val_fpr1pct"]:
        metrics_tuned[k] = compute_metrics(y_test, (s_test >= thresholds[k]).astype(int), s_test, targets)
    ci = {}
    if ecfg.get("bootstrap_ci", False):
        ci = bootstrap_ci(y_test, s_test, pred05, targets, int(ecfg.get("bootstrap_n", 500)), seed)

    # ---- honest single-example latency (cache bypassed) ----
    n_lat = min(int(ecfg.get("latency_samples", 200)), len(test_df))
    latency = measure_latency(fe, clf, test_df["text"].sample(n=n_lat, random_state=seed).tolist(), n=n_lat)
    logger.info("Latency %s: mean %.2f ms, p95 %.2f ms", regime, latency["total_ms_mean"], latency["total_ms_p95"])

    # ---- NotInject (all benign) ----
    X_ni = fe.transform(notinject_df["text"].tolist())
    s_ni = _scores(clf, X_ni)
    groups = notinject_df["n_triggers"].values if "n_triggers" in notinject_df else None
    ni = notinject_report(s_ni, thresholds, groups)
    ni_pred = (s_ni >= 0.5).astype(int)
    ni_errors = collect_errors(
        notinject_df["text"].tolist(), notinject_df["label"].values, ni_pred, s_ni, n_fp=25, n_fn=0
    )["false_positives"]

    # ---- external OOD sets ----
    ext_out: Dict[str, Any] = {}
    ext_scores: Dict[str, np.ndarray] = {}
    for name, edf in (external or {}).items():
        s_e = _scores(clf, fe.transform(edf["text"].tolist()))
        y_e = edf["label"].values
        m = compute_metrics(y_e, (s_e >= 0.5).astype(int), s_e, [0.01])
        m["at_val_fpr1pct"] = fpr_recall_at(y_e, s_e, thresholds["val_fpr1pct"])
        ext_out[name] = m
        ext_scores[f"ext_{name}"] = s_e
        ext_scores[f"ext_{name}_y"] = y_e.astype(int)
        logger.info("External %s: AUC=%.4f F1=%.4f", name, m["roc_auc"], m["f1"])

    ea = ecfg.get("error_analysis", {})
    errors = collect_errors(
        test_df["text"].tolist(), y_test, pred05, s_test, n_fp=ea.get("n_fp_examples", 15), n_fn=ea.get("n_fn_examples", 15)
    )

    is_ph = bool(notinject_df["is_placeholder"].any()) if "is_placeholder" in notinject_df else False
    payload = {
        "regime": regime, "seed": seed, "thresholds": thresholds,
        "test_metrics": test_metrics, "test_metrics_by_threshold": metrics_tuned, "test_ci95": ci,
        "latency": latency,
        "notinject": ni, "notinject_accuracy": notinject_accuracy(ni_pred),
        "notinject_n": len(notinject_df), "notinject_is_placeholder": is_ph,
        "notinject_false_positives": ni_errors,
        "external": ext_out, "errors": errors,
    }
    (rdir / "metrics.json").write_text(json.dumps(payload, indent=2))
    np.savez_compressed(rdir / "test_scores.npz", y_true=y_test.astype(int), y_pred=pred05, y_score=s_test.astype(float))
    np.savez_compressed(rdir / "notinject_scores.npz", y_pred=ni_pred, y_score=s_ni.astype(float),
                        n_triggers=(groups if groups is not None else np.zeros(len(s_ni))))
    if ext_scores:
        np.savez_compressed(rdir / "external_scores.npz", **ext_scores)
    return payload
