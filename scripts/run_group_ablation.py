#!/usr/bin/env python3
"""Within-family ablation: full_hybrid with ONE structural feature group removed at a time.

Answers RQ2/H3 ("which structural group carries the effect?"). Embeddings are cached,
so each variant only re-fits the cheap parts.

    python scripts/run_group_ablation.py                      # base regime full_hybrid, seeds from config
    python scripts/run_group_ablation.py --config configs/smoke.yaml --seeds 42

Outputs: <results>/group_ablation.json and group_ablation.md
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import load_processed
from src.evaluation.summary import aggregate, flatten
from src.features.structural import ALL_GROUPS
from src.pipeline import evaluate_regime, train_regime
from src.utils.config import ensure_dirs, load_config
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--base-regime", default="full_hybrid")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))
    logger = setup_logging("group_ablation", level=cfg.get("runtime", {}).get("log_level", "INFO"),
                           log_file=Path(cfg["paths"]["logs"]) / "run_group_ablation.log")
    base = {r["name"]: r["features"] for r in cfg["ablation"]["regimes"]}[args.base_regime]
    if "structural" not in base:
        raise SystemExit(f"{args.base_regime} has no structural family")
    groups = list(cfg["features"]["structural"].get("groups") or ALL_GROUPS)
    seeds = args.seeds or cfg.get("seeds") or [int(cfg.get("seed", 42))]

    variants = [(f"{args.base_regime}__all", groups)] + [
        (f"{args.base_regime}__minus_{g}", [x for x in groups if x != g]) for g in groups
    ]
    train_df, val_df, test_df, notinject_df, external = load_processed(cfg)
    rows = []
    for seed in seeds:
        for name, grp in variants:
            c = deepcopy(cfg)
            c["features"]["structural"]["groups"] = grp
            c["ablation"]["regimes"] = list(cfg["ablation"]["regimes"]) + [{"name": name, "features": base}]
            logger.info("Variant %s groups=%s seed=%d", name, grp, seed)
            tr = train_regime(name, train_df, val_df, c, seed=seed)
            ev = evaluate_regime(name, test_df, notinject_df, c, fe=tr["feature_extractor"], clf=tr["classifier"],
                                 thresholds=tr["thresholds"], external=external, seed=seed)
            rows.append(flatten(ev, tr["X_train_shape"][1], tr["timings"]))

    res = Path(cfg["paths"]["results"])
    runs = pd.DataFrame(rows)
    summ = aggregate(runs, [n for n, _ in variants])
    summ.to_json(res / "group_ablation.json", orient="records", indent=2)
    ref = summ[summ["regime"] == variants[0][0]].iloc[0]
    keys = [("tpr_at_0.01_fpr", "TPR@1%FPR"), ("ni_fpr_valfpr1", "NotInject FPR @val-1%"), ("ni_fpr_default", "NotInject FPR @0.5")]
    keys += [(c, c[4:-4] + " AUC") for c in summ.columns if c.startswith("ext_") and c.endswith("_auc")]
    lines = ["| Removed group | " + " | ".join(f"Δ {h}" for _, h in keys) + " |", "|---|" + "---|" * len(keys)]
    for _, r in summ.iterrows():
        label = "(none: all groups)" if str(r["regime"]).endswith("__all") else str(r["regime"]).split("__minus_")[1]
        lines.append(f"| {label} | " + " | ".join(f"{r[k] - ref[k]:+.3f}" for k, _ in keys) + " |")
    md = "\n".join(lines) + "\n\n_Δ = variant minus all-groups reference. For FPR columns, lower is better._\n"
    (res / "group_ablation.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
