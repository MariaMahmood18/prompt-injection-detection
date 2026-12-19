#!/usr/bin/env python3
"""Run the full controlled ablation: Surface-only → Surface+Semantic → Full Hybrid.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import load_processed
from src.pipeline import evaluate_regime, train_regime
from src.utils.config import ensure_dirs, load_config
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Full feature ablation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=None,
        help="Subset of regimes to run (default: all from config)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))
    logger = setup_logging(
        "ablation",
        level=cfg.get("runtime", {}).get("log_level", "INFO"),
        log_file=Path(cfg["paths"]["logs"]) / "run_ablation.log",
    )

    train_df, val_df, test_df, notinject_df = load_processed(cfg)
    regimes = args.regimes or [r["name"] for r in cfg["ablation"]["regimes"]]
    logger.info("Ablation regimes: %s", regimes)

    summary = []
    for regime in regimes:
        train_out = train_regime(regime, train_df, val_df, cfg)
        eval_out = evaluate_regime(
            regime,
            test_df,
            notinject_df,
            cfg,
            fe=train_out["feature_extractor"],
            clf=train_out["classifier"],
        )
        row = {
            "regime": regime,
            "val_f1": train_out["val_metrics"]["f1"],
            "test_f1": eval_out["test_metrics"]["f1"],
            "test_precision": eval_out["test_metrics"]["precision"],
            "test_recall": eval_out["test_metrics"]["recall"],
            "test_accuracy": eval_out["test_metrics"]["accuracy"],
            "test_roc_auc": eval_out["test_metrics"].get("roc_auc"),
            "tpr_at_0.001_fpr": eval_out["test_metrics"].get("tpr_at_0.001_fpr"),
            "tpr_at_0.01_fpr": eval_out["test_metrics"].get("tpr_at_0.01_fpr"),
            "notinject_accuracy": eval_out["notinject_accuracy"],
            "avg_inference_s": eval_out["test_metrics"].get(
                "avg_inference_seconds_per_example"
            ),
            "n_features": train_out["X_train_shape"][1],
        }
        summary.append(row)
        logger.info("Summary row: %s", row)

    out_path = Path(cfg["paths"]["results"]) / "ablation_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Ablation summary written to %s", out_path)

    # Pretty print
    print("\n===== ABLATION SUMMARY =====")
    header = (
        f"{'regime':<20} {'F1':>7} {'AUC':>7} {'TPR@0.1%':>9} "
        f"{'TPR@1%':>8} {'NotInj':>8} {'#feat':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in summary:
        print(
            f"{r['regime']:<20} "
            f"{r['test_f1']:>7.4f} "
            f"{(r['test_roc_auc'] or 0):>7.4f} "
            f"{(r['tpr_at_0.001_fpr'] or 0):>9.4f} "
            f"{(r['tpr_at_0.01_fpr'] or 0):>8.4f} "
            f"{r['notinject_accuracy']:>8.4f} "
            f"{r['n_features']:>7d}"
        )


if __name__ == "__main__":
    main()
