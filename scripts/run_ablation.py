#!/usr/bin/env python3
"""Run the controlled feature ablation (multi-seed, with paired comparisons).

Usage:
    python scripts/run_ablation.py                      # 3 required regimes, seeds from config
    python scripts/run_ablation.py --all-regimes        # + supplementary 2^3 factorial regimes
    python scripts/run_ablation.py --regimes surface_only full_hybrid --seeds 42
    python scripts/run_ablation.py --config configs/smoke.yaml

Outputs (under paths.results):
    <regime>/seed<k>/metrics.json, *_scores.npz
    ablation_runs.json         one row per (regime, seed)
    ablation_summary.json      mean / std over seeds, per regime
    ablation_summary.md        table ready to paste into the report
    ablation_runtime.md        training time, per-stage latency, model size
    paired_comparisons.json    paired bootstrap deltas between regimes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import load_processed
from src.evaluation.metrics import paired_bootstrap, paired_bootstrap_fpr
from src.evaluation.summary import aggregate, flatten, to_markdown, to_runtime_markdown
from src.pipeline import evaluate_regime, train_regime
from src.utils.config import ensure_dirs, load_config, regime_names
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def paired_comparisons(cfg: Dict[str, Any], seed: int, regimes_run: List[str]) -> Dict[str, Any]:
    rdir = Path(cfg["paths"]["results"])
    ecfg = cfg["evaluation"]
    n_boot = int(ecfg.get("bootstrap_n", 500))
    targets = ecfg.get("tpr_at_fpr_targets", [0.001, 0.01])
    out: Dict[str, Any] = {}
    for a, b in ecfg.get("paired_comparisons", []):
        if a not in regimes_run or b not in regimes_run:
            continue
        da, db = rdir / a / f"seed{seed}", rdir / b / f"seed{seed}"
        ta, tb = np.load(da / "test_scores.npz"), np.load(db / "test_scores.npz")
        res = {"test": paired_bootstrap(ta["y_true"], ta["y_score"], tb["y_score"], ta["y_pred"], tb["y_pred"],
                                        targets, n_boot, seed)}
        ma = json.loads((da / "metrics.json").read_text())
        mb = json.loads((db / "metrics.json").read_text())
        na, nb = np.load(da / "notinject_scores.npz"), np.load(db / "notinject_scores.npz")
        for tname in ("val_fpr1pct", "default_0.5"):
            pa = (na["y_score"] >= ma["thresholds"][tname]).astype(int)
            pb = (nb["y_score"] >= mb["thresholds"][tname]).astype(int)
            res[f"notinject_fpr_{tname}"] = paired_bootstrap_fpr(pa, pb, seed=seed)
        out[f"{a}_minus_{b}"] = res
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Full feature ablation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--regimes", nargs="+", default=None)
    parser.add_argument("--all-regimes", action="store_true", help="include supplementary regimes")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))
    logger = setup_logging("ablation", level=cfg.get("runtime", {}).get("log_level", "INFO"),
                           log_file=Path(cfg["paths"]["logs"]) / "run_ablation.log")

    train_df, val_df, test_df, notinject_df, external = load_processed(cfg)
    regimes = args.regimes or regime_names(cfg, primary_only=not args.all_regimes)
    seeds = args.seeds or cfg.get("seeds") or [int(cfg.get("seed", 42))]
    logger.info("Regimes=%s seeds=%s | train=%d val=%d test=%d notinject=%d external=%s",
                regimes, seeds, len(train_df), len(val_df), len(test_df), len(notinject_df), list(external))

    rows = []
    for seed in seeds:
        for regime in regimes:
            tr = train_regime(regime, train_df, val_df, cfg, seed=seed)
            ev = evaluate_regime(regime, test_df, notinject_df, cfg, fe=tr["feature_extractor"],
                                 clf=tr["classifier"], thresholds=tr["thresholds"], external=external, seed=seed)
            rows.append(flatten(ev, tr["X_train_shape"][1], tr["timings"]))
            logger.info("Row: %s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()
                                    if not k.startswith(("ni_acc", "ext_", "lat_ms", "train_"))})

    res_dir = Path(cfg["paths"]["results"])
    runs = pd.DataFrame(rows)
    runs.to_json(res_dir / "ablation_runs.json", orient="records", indent=2)
    summary = aggregate(runs, regimes)
    summary.to_json(res_dir / "ablation_summary.json", orient="records", indent=2)
    placeholder = bool(runs["notinject_is_placeholder"].any())
    md = to_markdown(summary, placeholder)
    (res_dir / "ablation_summary.md").write_text(md, encoding="utf-8")
    rt = to_runtime_markdown(summary)
    (res_dir / "ablation_runtime.md").write_text(rt, encoding="utf-8")
    (res_dir / "paired_comparisons.json").write_text(
        json.dumps(paired_comparisons(cfg, seeds[0], regimes), indent=2))

    print("\n===== ABLATION SUMMARY (mean ± std over seeds) =====\n" + md)
    print("===== COMPUTE COST =====\n" + rt)
    print(f"Paired comparisons -> {res_dir / 'paired_comparisons.json'}")


if __name__ == "__main__":
    main()
