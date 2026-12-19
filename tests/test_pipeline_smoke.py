"""End-to-end offline smoke test on the synthetic fixture (plumbing only)."""
import json
from pathlib import Path

import numpy as np

from src.data.preprocess import (load_and_split_primary, load_external_sets, load_notinject, norm_key,
                                 save_processed_splits, load_processed)
from src.data.synthetic import write_fixture
from src.pipeline import evaluate_regime, train_regime
from src.utils.config import load_config


def _cfg(tmp: Path):
    cfg = load_config("configs/default.yaml")
    for k in ("data_raw", "data_processed", "models", "results", "figures", "logs", "cache"):
        cfg["paths"][k] = str(tmp / k)
    cfg["datasets"]["notinject"].update(local_path=str(tmp / "data_raw" / "notinject.jsonl"), allow_placeholder=True)
    cfg["datasets"]["external"] = [{"name": "synth", "hf_id": "-", "split": "test"}]
    cfg["datasets"]["primary"].update(max_train_samples=None, max_test_samples=None)
    cfg["features"]["semantic"].update(backend="hashing")
    cfg["features"]["surface"]["tfidf"]["max_features"] = 800
    cfg["features"]["surface"]["char_tfidf"]["max_features"] = 400
    cfg["models"]["stacked"].update(n_estimators=40, n_splits=3)
    cfg["evaluation"]["bootstrap_n"] = 30
    return cfg


def test_full_pipeline_all_regimes(tmp_path):
    cfg = _cfg(tmp_path)
    write_fixture(tmp_path / "data_raw")
    ni, ext = load_notinject(cfg), load_external_sets(cfg)
    tr, va, te, rep = load_and_split_primary(cfg, {norm_key(t) for t in ni["text"]})
    save_processed_splits(tr, va, te, ni, ext, rep, cfg)
    tr, va, te, ni, ext = load_processed(cfg)
    assert bool(ni["is_placeholder"].all()) and "synth" in ext

    results = {}
    for regime in [r["name"] for r in cfg["ablation"]["regimes"]]:
        out = train_regime(regime, tr, va, cfg, seed=7)
        ev = evaluate_regime(regime, te, ni, cfg, fe=out["feature_extractor"], clf=out["classifier"],
                             thresholds=out["thresholds"], external=ext, seed=7)
        results[regime] = ev
        rdir = Path(cfg["paths"]["results"]) / regime / "seed7"
        assert (rdir / "metrics.json").exists() and (rdir / "test_scores.npz").exists()
        assert ev["notinject_is_placeholder"] is True
        assert set(ev["notinject"]) >= {"default_0.5", "val_fpr1pct"}
        assert 0.0 <= ev["notinject"]["val_fpr1pct"]["fpr"] <= 1.0
        assert "synth" in ev["external"] and "test_ci95" in ev and "roc_auc" in ev["test_ci95"]
        json.dumps(ev)  # serialisable
    # sanity: the synthetic task is easy, so all regimes must learn it
    for r, ev in results.items():
        assert ev["test_metrics"]["roc_auc"] > 0.95, r
