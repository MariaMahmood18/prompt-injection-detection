#!/usr/bin/env python3
"""Download official public datasets and produce cleaned, leakage-controlled splits.

Usage (from project root):
    python scripts/download_data.py
    python scripts/download_data.py --config configs/smoke.yaml
    python scripts/download_data.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.download import download_all
from src.data.preprocess import (
    load_and_split_primary,
    load_external_sets,
    load_notinject,
    norm_key,
    save_processed_splits,
)
from src.utils.config import ensure_dirs, load_config
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Download + preprocess datasets")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))
    logger = setup_logging(
        "download_data",
        level=cfg.get("runtime", {}).get("log_level", "INFO"),
        log_file=Path(cfg["paths"]["logs"]) / "download_data.log",
    )

    logger.info("=== Dataset download & preprocessing ===")
    download_all(cfg, force=args.force)

    notinject_df = load_notinject(cfg)
    external = load_external_sets(cfg)
    train_df, val_df, test_df, report = load_and_split_primary(
        cfg,
        notinject_keys={norm_key(t) for t in notinject_df["text"]},
        external_keys={norm_key(t) for d in external.values() for t in d["text"]},
    )
    save_processed_splits(train_df, val_df, test_df, notinject_df, external, report, cfg)
    logger.info("Done. Processed files are under %s", cfg["paths"]["data_processed"])


if __name__ == "__main__":
    main()
