#!/usr/bin/env python3
"""Train a single ablation regime.

Usage:
    python scripts/train.py --regime surface_only
    python scripts/train.py --regime full_hybrid --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import load_processed
from src.pipeline import train_regime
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
        "train",
        level=cfg.get("runtime", {}).get("log_level", "INFO"),
        log_file=Path(cfg["paths"]["logs"]) / f"train_{args.regime}.log",
    )

    if args.regime not in regime_names(cfg):
        parser.error(f"unknown regime {args.regime}; choose from {regime_names(cfg)}")
    train_df, val_df, test_df, _, _ = load_processed(cfg)
    logger.info(
        "Loaded processed data — train=%d val=%d test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    result = train_regime(args.regime, train_df, val_df, cfg, seed=args.seed)
    logger.info(
        "Training complete for %s. Val F1=%.4f  shape=%s",
        args.regime,
        result["val_metrics"]["f1"],
        result["X_train_shape"],
    )


if __name__ == "__main__":
    main()
