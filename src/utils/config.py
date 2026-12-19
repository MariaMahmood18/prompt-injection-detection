"""Configuration loading helpers (with `extends:` profile support)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Load a YAML config; if it has `extends: other.yaml`, deep-merge onto it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping, got {type(cfg)}")

    parent = cfg.pop("extends", None)
    if parent:
        parent_path = Path(parent)
        if not parent_path.exists():  # allow paths relative to the child config
            parent_path = path.parent / Path(parent).name
        base = load_config(parent_path)
        cfg = _deep_merge(base, cfg)
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Create all artifact / data directories declared in the config."""
    paths = cfg.get("paths", {})
    for key, rel in paths.items():
        Path(rel).mkdir(parents=True, exist_ok=True)


def regime_names(cfg: Dict[str, Any], primary_only: bool = False) -> list:
    """Regime names from config (optionally only the required primary three)."""
    if primary_only:
        return list(cfg["ablation"].get("primary_regimes", []))
    return [r["name"] for r in cfg["ablation"]["regimes"]]
