#!/usr/bin/env python3
"""Evaluate a single trained ablation regime on test + NotInject.

Usage:
    python scripts/eval.py --regime surface_only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import load_processed
from src.pipeline import evaluate_regime
from src.utils.config import ensure_dirs, load_config, regime_names
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--regime", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))
    logger = setup_logging(
        "eval",
        level=cfg.get("runtime", {}).get("log_level", "INFO"),
        log_file=Path(cfg["paths"]["logs"]) / f"eval_{args.regime}.log",
    )

    if args.regime not in regime_names(cfg):
        parser.error(f"unknown regime {args.regime}; choose from {regime_names(cfg)}")
    _, _, test_df, notinject_df, external = load_processed(cfg)
    result = evaluate_regime(args.regime, test_df, notinject_df, cfg, external=external, seed=args.seed)
    logger.info(
        "Eval complete (%s): test F1=%.4f  AUC=%.4f  NotInject FPR@val-1%%=%.4f",
        args.regime,
        result["test_metrics"]["f1"],
        result["test_metrics"].get("roc_auc", float("nan")),
        result["notinject"]["val_fpr1pct"]["fpr"],
    )


if __name__ == "__main__":
    main()
