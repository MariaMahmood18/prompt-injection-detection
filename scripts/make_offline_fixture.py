#!/usr/bin/env python3
"""Build the synthetic offline fixture + processed splits (plumbing checks only).

    python scripts/make_offline_fixture.py --config configs/offline_fixture.yaml
    python scripts/run_ablation.py          --config configs/offline_fixture.yaml --all-regimes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import (load_and_split_primary, load_external_sets, load_notinject, norm_key,
                                 save_processed_splits)
from src.data.synthetic import write_fixture
from src.utils.config import ensure_dirs, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/offline_fixture.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    write_fixture(cfg["paths"]["data_raw"])
    ni, ext = load_notinject(cfg), load_external_sets(cfg)
    tr, va, te, rep = load_and_split_primary(cfg, {norm_key(t) for t in ni["text"]})
    save_processed_splits(tr, va, te, ni, ext, rep, cfg)
    print("Fixture ready under", cfg["paths"]["data_processed"])


if __name__ == "__main__":
    main()
