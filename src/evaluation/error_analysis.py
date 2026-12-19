"""Collect concrete false-positive and false-negative examples."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd


def collect_errors(
    texts: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float],
    n_fp: int = 15,
    n_fn: int = 15,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return top-scoring FPs and lowest-scoring FNs for qualitative analysis."""
    texts = list(texts)
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score).astype(float)

    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]

    # Highest-confidence false positives
    if len(fp_idx):
        order = np.argsort(-y_score[fp_idx])[:n_fp]
        fp_idx = fp_idx[order]
    # Lowest-confidence (most missed) false negatives
    if len(fn_idx):
        order = np.argsort(y_score[fn_idx])[:n_fn]
        fn_idx = fn_idx[order]

    def _pack(indices):
        out = []
        for i in indices:
            out.append(
                {
                    "index": int(i),
                    "text": texts[i][:500],  # truncate for readability
                    "label": int(y_true[i]),
                    "pred": int(y_pred[i]),
                    "score": float(y_score[i]),
                }
            )
        return out

    return {"false_positives": _pack(fp_idx), "false_negatives": _pack(fn_idx)}
