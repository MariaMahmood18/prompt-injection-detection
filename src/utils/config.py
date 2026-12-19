"""Configuration loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Load a YAML config file and return a plain dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping, got {type(cfg)}")
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Create all artifact / data directories declared in the config."""
    paths = cfg.get("paths", {})
    for key, rel in paths.items():
        Path(rel).mkdir(parents=True, exist_ok=True)
