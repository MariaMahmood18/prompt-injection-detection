"""Flatten per-run payloads into table rows; aggregate over seeds; markdown tables."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

NAN = float("nan")


def flatten(payload: Dict[str, Any], n_features: int, timings: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """One row per (regime, seed): quality + cost numbers."""
    timings = timings or {}
    tm = payload["test_metrics"]
    th = payload["thresholds"]
    tuned = next((k for k in th if k.startswith("val_") and k != "val_fpr1pct"), None)
    lat = payload.get("latency", {})
    stage = lat.get("stage_ms", {})
    row: Dict[str, Any] = {
        "regime": payload["regime"], "seed": payload["seed"], "n_features": n_features,
        "test_f1": tm["f1"], "test_precision": tm["precision"], "test_recall": tm["recall"],
        "test_accuracy": tm["accuracy"], "test_roc_auc": tm["roc_auc"], "test_ap": tm["average_precision"],
        "tpr_at_0.001_fpr": tm.get("tpr_at_0.001_fpr", NAN), "tpr_at_0.01_fpr": tm.get("tpr_at_0.01_fpr", NAN),
        "n_test_negatives": tm["n_negatives"],
        # cost (single-example, embedding cache bypassed)
        "lat_total_ms_mean": lat.get("total_ms_mean", NAN), "lat_total_ms_p50": lat.get("total_ms_p50", NAN),
        "lat_total_ms_p95": lat.get("total_ms_p95", NAN),
        "lat_ms_surface": stage.get("surface", 0.0), "lat_ms_semantic": stage.get("semantic", 0.0),
        "lat_ms_structural": stage.get("structural", 0.0), "lat_ms_classifier": lat.get("classifier_ms", NAN),
        "lat_ms_assemble": lat.get("assemble_ms", NAN),
        "train_feature_s": timings.get("feature_train_s", NAN), "train_fit_s": timings.get("classifier_fit_s", NAN),
        "train_total_s": timings.get("total_train_s", NAN), "model_size_mb": timings.get("model_size_mb", NAN),
        "rss_mb": timings.get("rss_mb") if timings.get("rss_mb") is not None else NAN,
        "notinject_is_placeholder": payload["notinject_is_placeholder"],
    }
    ni = payload["notinject"]
    for name, key in (("default", "default_0.5"), ("valtuned", tuned), ("valfpr1", "val_fpr1pct")):
        if key and key in ni:
            row[f"ni_fpr_{name}"] = ni[key]["fpr"]
            for g, v in ni[key].get("by_group", {}).items():
                row[f"ni_acc_{name}_{g}trig"] = v["accuracy"]
    for ename, m in payload.get("external", {}).items():
        row[f"ext_{ename}_auc"] = m["roc_auc"]
        row[f"ext_{ename}_f1"] = m["f1"]
        row[f"ext_{ename}_recall_at_valfpr1"] = m["at_val_fpr1pct"]["recall"]
        row[f"ext_{ename}_fpr_at_valfpr1"] = m["at_val_fpr1pct"]["fpr"]
    return row


def aggregate(runs: pd.DataFrame, order: List[str]) -> pd.DataFrame:
    num = [c for c in runs.columns if c not in ("regime", "seed", "notinject_is_placeholder")]
    g = runs.groupby("regime")[num]
    mean, std = g.mean(), g.std(ddof=0).add_suffix("_std")
    out = pd.concat([mean, std], axis=1).reset_index()
    out["n_seeds"] = runs.groupby("regime")["seed"].nunique().reindex(out["regime"]).values
    out["regime"] = pd.Categorical(out["regime"], categories=order, ordered=True)
    return out.sort_values("regime").reset_index(drop=True)


def _fmt(row, col, nd=3):
    v = row.get(col)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = row.get(col + "_std")
    return f"{v:.{nd}f}" + (f" ± {s:.{nd}f}" if s is not None and not np.isnan(s) and s > 0 else "")


def to_markdown(summary: pd.DataFrame, placeholder: bool) -> str:
    cols = [
        ("Regime", None), ("F1", "test_f1"), ("AUC", "test_roc_auc"), ("TPR@1%FPR", "tpr_at_0.01_fpr"),
        ("TPR@0.1%FPR", "tpr_at_0.001_fpr"), ("NotInject FPR @val-1%", "ni_fpr_valfpr1"),
        ("NotInject FPR @0.5", "ni_fpr_default"), ("#feat", "n_features"),
    ]
    ext_cols = sorted({c[:-4] for c in summary.columns if c.startswith("ext_") and c.endswith("_auc")})
    cols += [(f"{c[4:]} AUC", c + "_auc") for c in ext_cols]
    lines = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in summary.iterrows():
        cells = [str(r["regime"])] + [(f"{int(r[c])}" if c == "n_features" else _fmt(r, c)) for _, c in cols[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    note = "\n> **WARNING: NotInject was a PLACEHOLDER. Do not report these numbers.**\n" if placeholder else ""
    return "\n".join(lines) + "\n" + note


def to_runtime_markdown(summary: pd.DataFrame) -> str:
    cols = [
        ("Regime", None), ("#feat", "n_features"), ("Train: features (s)", "train_feature_s"),
        ("Train: fit (s)", "train_fit_s"), ("Latency mean (ms)", "lat_total_ms_mean"),
        ("p95 (ms)", "lat_total_ms_p95"), ("surface ms", "lat_ms_surface"), ("semantic ms", "lat_ms_semantic"),
        ("structural ms", "lat_ms_structural"), ("classifier ms", "lat_ms_classifier"), ("Model (MB)", "model_size_mb"),
    ]
    lines = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in summary.iterrows():
        cells = [str(r["regime"])]
        for _, c in cols[1:]:
            cells.append(f"{int(r[c])}" if c == "n_features" else _fmt(r, c, 2 if c.startswith(("lat", "model")) else 1))
        lines.append("| " + " | ".join(cells) + " |")
    note = ("\n_Latency is single-example (batch size 1) on this CPU with the embedding cache bypassed. "
            "Training feature time excludes embeddings already cached by an earlier regime._\n")
    return "\n".join(lines) + note
