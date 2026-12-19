"""Load, clean, and split the primary + NotInject datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logging import setup_logging

logger = setup_logging(__name__)


def _load_primary_parquets(raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_path = raw_dir / "primary_train.parquet"
    test_path = raw_dir / "primary_test.parquet"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Primary parquets missing under {raw_dir}. Run scripts/download_data.py first."
        )
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    return train_df, test_df


def _normalise_primary(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    """Standardise column names and basic cleaning."""
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in {"text", "prompt", "instruction", "content", "input"}:
            col_map[c] = "text"
        elif cl in {"label", "labels", "target", "class", "is_injection"}:
            col_map[c] = "label"
    df = df.rename(columns=col_map)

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
    out = out.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return out


def _stratified_subsample(
    df: pd.DataFrame, max_n: Optional[int], seed: int
) -> pd.DataFrame:
    """Balanced stratified subsample. max_n=None means keep all."""
    if max_n is None or max_n <= 0 or len(df) <= max_n:
        return df.reset_index(drop=True)

    parts = []
    per_class = max_n // 2
    for _, g in df.groupby("label"):
        k = min(len(g), per_class)
        parts.append(g.sample(n=k, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_and_split_primary(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test) dataframes with columns [text, label]."""
    raw_dir = Path(cfg["paths"]["data_raw"])
    text_col = cfg["datasets"]["primary"].get("text_col", "text")
    label_col = cfg["datasets"]["primary"].get("label_col", "label")
    val_ratio = float(cfg["datasets"]["primary"].get("val_ratio", 0.10))
    seed = int(cfg.get("seed", 42))
    max_train = cfg["datasets"]["primary"].get("max_train_samples", None)
    max_test = cfg["datasets"]["primary"].get("max_test_samples", None)
    if max_train is not None:
        max_train = int(max_train)
    if max_test is not None:
        max_test = int(max_test)

    train_raw, test_raw = _load_primary_parquets(raw_dir)
    train_df = _normalise_primary(train_raw, text_col, label_col)
    test_df = _normalise_primary(test_raw, text_col, label_col)

    logger.info(
        "Full cleaned sizes before subsample — train: %d, test: %d",
        len(train_df),
        len(test_df),
    )

    train_df = _stratified_subsample(train_df, max_train, seed)
    test_df = _stratified_subsample(test_df, max_test, seed)

    train_df, val_df = train_test_split(
        train_df,
        test_size=val_ratio,
        stratify=train_df["label"],
        random_state=seed,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    logger.info(
        "Primary splits — train: %d (pos=%.3f), val: %d (pos=%.3f), test: %d (pos=%.3f)",
        len(train_df),
        train_df["label"].mean(),
        len(val_df),
        val_df["label"].mean(),
        len(test_df),
        test_df["label"].mean(),
    )
    if max_train or max_test:
        logger.info(
            "Subsample active: max_train_samples=%s max_test_samples=%s (document in report)",
            max_train,
            max_test,
        )
    return train_df, val_df, test_df


def load_notinject(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Load NotInject (or placeholder) JSONL. All labels must be 0 (benign)."""
    path = Path(cfg["datasets"]["notinject"]["local_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"NotInject file missing: {path}. Run scripts/download_data.py first."
        )
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if "text" not in df.columns:
        raise ValueError(f"NotInject file must contain 'text'. Columns: {list(df.columns)}")
    if "label" not in df.columns:
        df["label"] = 0
    df["label"] = 0
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    logger.info("NotInject loaded: %d samples (all benign)", len(df))
    return df


def save_processed_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    notinject_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> None:
    """Persist cleaned splits under data/processed for fast reloads."""
    out_dir = Path(cfg["paths"]["data_processed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "val.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)
    notinject_df.to_parquet(out_dir / "notinject.parquet", index=False)
    stats = {
        "train": {"n": len(train_df), "pos_rate": float(train_df["label"].mean())},
        "val": {"n": len(val_df), "pos_rate": float(val_df["label"].mean())},
        "test": {"n": len(test_df), "pos_rate": float(test_df["label"].mean())},
        "notinject": {"n": len(notinject_df), "pos_rate": 0.0},
        "max_train_samples": cfg["datasets"]["primary"].get("max_train_samples"),
        "max_test_samples": cfg["datasets"]["primary"].get("max_test_samples"),
    }
    with (out_dir / "split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info("Processed splits saved under %s", out_dir)


def load_processed(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load previously saved processed splits."""
    out_dir = Path(cfg["paths"]["data_processed"])
    train_df = pd.read_parquet(out_dir / "train.parquet")
    val_df = pd.read_parquet(out_dir / "val.parquet")
    test_df = pd.read_parquet(out_dir / "test.parquet")
    notinject_df = pd.read_parquet(out_dir / "notinject.parquet")
    return train_df, val_df, test_df, notinject_df
