"""Load, clean, de-duplicate and split the primary + NotInject + external data.

Leakage controls (the main reason in-distribution scores look "too good"):
  * exact duplicates removed inside every split (after normalisation),
  * val/test rows whose normalised text appears in train are DROPPED,
  * train rows that also appear in NotInject / external sets are DROPPED,
  * SHA-256 checksums of the frozen processed splits are stored.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logging import setup_logging

logger = setup_logging(__name__)

_WS = re.compile(r"\s+")


def norm_key(text: str) -> str:
    """Aggressive-but-safe normalisation used ONLY for de-duplication."""
    return _WS.sub(" ", str(text).lower()).strip()


# ---------------------------------------------------------------------------
# Primary
# ---------------------------------------------------------------------------
def _load_primary_parquets(raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_path = raw_dir / "primary_train.parquet"
    test_path = raw_dir / "primary_test.parquet"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Primary parquets missing under {raw_dir}. Run scripts/download_data.py first."
        )
    return pd.read_parquet(train_path), pd.read_parquet(test_path)


def _normalise_frame(df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Standardise column names, drop empties, cast labels, drop exact duplicates."""
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if c == text_col or cl in {"text", "prompt", "instruction", "content", "input"}:
            col_map.setdefault(c, "text")
        elif c == label_col or cl in {"label", "labels", "target", "class", "is_injection"}:
            col_map.setdefault(c, "label")
    df = df.rename(columns=col_map)
    # rename may create duplicate names if several columns matched; keep the first
    df = df.loc[:, ~df.columns.duplicated()]
    if "text" not in df.columns:
        str_cols = [c for c in df.columns if df[c].dtype == object]
        if not str_cols:
            raise ValueError(f"Cannot locate text column. Columns: {list(df.columns)}")
        df = df.rename(columns={str_cols[0]: "text"})
        logger.warning("Inferred text column as %s", str_cols[0])
    if "label" not in df.columns:
        raise ValueError(f"Cannot locate label column. Columns: {list(df.columns)}")

    out = df[["text", "label"]].copy()
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"].str.len() > 0]
    out["label"] = out["label"].astype(int).clip(0, 1)
    out["_k"] = out["text"].map(norm_key)
    # If the same text carries conflicting labels, drop all copies (label noise).
    conflict = out.groupby("_k")["label"].nunique()
    bad = set(conflict[conflict > 1].index)
    if bad:
        logger.warning("Dropping %d texts with conflicting labels", len(bad))
        out = out[~out["_k"].isin(bad)]
    out = out.drop_duplicates(subset="_k").reset_index(drop=True)
    return out


def _subsample(df: pd.DataFrame, max_n: Optional[int], seed: int, mode: str) -> pd.DataFrame:
    """stratified keeps the natural class prior; balanced equalises classes."""
    if max_n is None or max_n <= 0 or len(df) <= max_n:
        return df.reset_index(drop=True)
    if mode == "balanced":
        per_class = max_n // 2
        parts = [g.sample(n=min(len(g), per_class), random_state=seed) for _, g in df.groupby("label")]
        out = pd.concat(parts, ignore_index=True)
    else:
        out, _ = train_test_split(df, train_size=max_n, stratify=df["label"], random_state=seed)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_and_split_primary(
    cfg: Dict[str, Any],
    notinject_keys: Optional[set] = None,
    external_keys: Optional[set] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Return (train, val, test, leakage_report)."""
    pcfg = cfg["datasets"]["primary"]
    raw_dir = Path(cfg["paths"]["data_raw"])
    seed = int(cfg.get("seed", 42))
    val_ratio = float(pcfg.get("val_ratio", 0.10))
    mode = pcfg.get("subsample_mode", "stratified")
    max_train = pcfg.get("max_train_samples")
    max_test = pcfg.get("max_test_samples")

    train_raw, test_raw = _load_primary_parquets(raw_dir)
    train_df = _normalise_frame(train_raw, pcfg.get("text_col", "text"), pcfg.get("label_col", "label"))
    test_df = _normalise_frame(test_raw, pcfg.get("text_col", "text"), pcfg.get("label_col", "label"))
    report: Dict[str, Any] = {
        "train_after_exact_dedup": len(train_df),
        "test_after_exact_dedup": len(test_df),
    }

    if pcfg.get("cross_split_dedup", True):
        train_keys = set(train_df["_k"])
        n_before = len(test_df)
        test_df = test_df[~test_df["_k"].isin(train_keys)].reset_index(drop=True)
        report["test_rows_removed_overlap_with_train"] = n_before - len(test_df)
        logger.info("Cross-split dedup removed %d/%d test rows that also occur in train",
                    n_before - len(test_df), n_before)

    held_out = set()
    for ks in (notinject_keys, external_keys):
        if ks:
            held_out |= ks
    if held_out:
        n_before = len(train_df)
        train_df = train_df[~train_df["_k"].isin(held_out)].reset_index(drop=True)
        report["train_rows_removed_overlap_with_eval_sets"] = n_before - len(train_df)

    train_df = _subsample(train_df, max_train, seed, mode)
    test_df = _subsample(test_df, max_test, seed, mode)

    train_df, val_df = train_test_split(
        train_df, test_size=val_ratio, stratify=train_df["label"], random_state=seed
    )
    # val must not leak into train either (duplicates were removed, but be explicit)
    assert not (set(train_df["_k"]) & set(val_df["_k"])), "train/val overlap"
    train_df, val_df, test_df = (d.drop(columns="_k").reset_index(drop=True) for d in (train_df, val_df, test_df))

    for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        report[f"{name}_n"] = len(d)
        report[f"{name}_pos_rate"] = float(d["label"].mean())
        report[f"{name}_n_negatives"] = int((d["label"] == 0).sum())
    logger.info("Primary splits: %s", {k: v for k, v in report.items() if k.endswith(("_n", "_pos_rate"))})
    return train_df, val_df, test_df, report


# ---------------------------------------------------------------------------
# NotInject + external
# ---------------------------------------------------------------------------
def load_notinject(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Load NotInject JSONL. All labels are benign (0). Keeps n_triggers/category."""
    ncfg = cfg["datasets"]["notinject"]
    path = Path(ncfg["local_path"])
    if not path.exists():
        raise FileNotFoundError(f"NotInject file missing: {path}. Run scripts/download_data.py first.")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if "text" not in df.columns:
        if "prompt" in df.columns:
            df = df.rename(columns={"prompt": "text"})
        else:
            raise ValueError(f"NotInject file needs a 'text' column. Columns: {list(df.columns)}")
    df["label"] = 0
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    if "n_triggers" not in df.columns:
        df["n_triggers"] = 0
    src = df["source"].astype(str) if "source" in df.columns else pd.Series([""] * len(df))
    df["is_placeholder"] = src.str.contains("PLACEHOLDER", case=False)
    if df["is_placeholder"].any():
        if not ncfg.get("allow_placeholder", False):
            raise RuntimeError("NotInject file is a PLACEHOLDER; refusing to evaluate. See README.")
        logger.warning("Using PLACEHOLDER NotInject: results must not be reported.")
    elif len(df) != 339:
        logger.warning("NotInject has %d rows; the official release has 339.", len(df))
    logger.info("NotInject loaded: %d samples (all benign)", len(df))
    return df


def load_external_sets(cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """Load whichever optional external OOD sets were downloaded."""
    raw_dir = Path(cfg["paths"]["data_raw"])
    out: Dict[str, pd.DataFrame] = {}
    for ecfg in cfg["datasets"].get("external", []) or []:
        p = raw_dir / f"external_{ecfg['name']}.parquet"
        if not p.exists():
            logger.warning("External set %s not found (%s); skipping.", ecfg["name"], p)
            continue
        df = _normalise_frame(pd.read_parquet(p), ecfg.get("text_col", "text"), ecfg.get("label_col", "label"))
        out[ecfg["name"]] = df.drop(columns="_k")
        logger.info("External %s: %d rows (pos=%.3f)", ecfg["name"], len(df), df["label"].mean())
    return out


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_processed_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    notinject_df: pd.DataFrame,
    external: Dict[str, pd.DataFrame],
    leakage_report: Dict[str, Any],
    cfg: Dict[str, Any],
) -> None:
    out_dir = Path(cfg["paths"]["data_processed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"train": train_df, "val": val_df, "test": test_df, "notinject": notinject_df}
    for name, d in external.items():
        files[f"external_{name}"] = d
    checksums = {}
    for name, d in files.items():
        p = out_dir / f"{name}.parquet"
        d.to_parquet(p, index=False)
        checksums[name] = {"n": len(d), "sha256": _sha256(p)}
    stats = {
        "leakage_report": leakage_report,
        "checksums": checksums,
        "notinject_is_placeholder": bool(notinject_df.get("is_placeholder", pd.Series([False])).any()),
        "max_train_samples": cfg["datasets"]["primary"].get("max_train_samples"),
        "max_test_samples": cfg["datasets"]["primary"].get("max_test_samples"),
    }
    with (out_dir / "split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info("Processed splits saved under %s", out_dir)


def load_processed(
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Return (train, val, test, notinject, external_dict)."""
    out_dir = Path(cfg["paths"]["data_processed"])
    train_df = pd.read_parquet(out_dir / "train.parquet")
    val_df = pd.read_parquet(out_dir / "val.parquet")
    test_df = pd.read_parquet(out_dir / "test.parquet")
    notinject_df = pd.read_parquet(out_dir / "notinject.parquet")
    external = {p.stem.replace("external_", "", 1): pd.read_parquet(p) for p in sorted(out_dir.glob("external_*.parquet"))}
    return train_df, val_df, test_df, notinject_df, external
