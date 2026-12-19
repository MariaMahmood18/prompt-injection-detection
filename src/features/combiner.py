"""Compose surface / semantic / structural feature blocks for ablation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from src.features.semantic import SemanticFeatureExtractor
from src.features.structural import StructuralFeatureExtractor
from src.features.surface import SurfaceFeatureExtractor


class HybridFeatureExtractor(BaseEstimator, TransformerMixin):
    """Configurable concatenation of the three feature families.

    Parameters
    ----------
    families : list of {"surface", "semantic", "structural"}
        Which blocks to include. Order is fixed for reproducibility.
    cfg : dict
        Full experiment config (used to pull hyper-parameters).
    """

    def __init__(self, families: Sequence[str], cfg: Dict[str, Any]):
        self.families = list(families)
        self.cfg = cfg
        self._surface: Optional[SurfaceFeatureExtractor] = None
        self._semantic: Optional[SemanticFeatureExtractor] = None
        self._structural: Optional[StructuralFeatureExtractor] = None
        self._fitted_families: List[str] = []

    def _build_extractors(self) -> None:
        fcfg = self.cfg.get("features", {})
        if "surface" in self.families:
            sc = fcfg.get("surface", {})
            self._surface = SurfaceFeatureExtractor(
                word_max_features=sc.get("tfidf", {}).get("max_features", 20000),
                word_ngram_range=tuple(sc.get("tfidf", {}).get("ngram_range", [1, 2])),
                word_min_df=sc.get("tfidf", {}).get("min_df", 3),
                word_max_df=sc.get("tfidf", {}).get("max_df", 0.95),
                char_max_features=sc.get("char_tfidf", {}).get("max_features", 8000),
                char_ngram_range=tuple(sc.get("char_tfidf", {}).get("ngram_range", [3, 5])),
                char_min_df=sc.get("char_tfidf", {}).get("min_df", 3),
                use_triggers=sc.get("trigger_lexicon", True),
                use_stats=sc.get("surface_stats", True),
            )
        if "semantic" in self.families:
            sec = fcfg.get("semantic", {})
            self._semantic = SemanticFeatureExtractor(
                model_name=sec.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
                batch_size=sec.get("batch_size", 64),
                normalize=sec.get("normalize", True),
                prototype_similarity=sec.get("prototype_similarity", True),
                device=self.cfg.get("runtime", {}).get("device", "cpu"),
                backend=sec.get("backend", "fastembed"),
            )
        if "structural" in self.families:
            self._structural = StructuralFeatureExtractor()

    def fit(self, X, y=None):
        self._build_extractors()
        texts = list(X)
        self._fitted_families = []
        if self._surface is not None:
            self._surface.fit(texts, y)
            self._fitted_families.append("surface")
        if self._semantic is not None:
            self._semantic.fit(texts, y)
            self._fitted_families.append("semantic")
        if self._structural is not None:
            self._structural.fit(texts, y)
            self._fitted_families.append("structural")
        return self

    def transform(self, X):
        texts = list(X)
        blocks = []
        if self._surface is not None:
            blocks.append(self._surface.transform(texts))
        if self._semantic is not None:
            sem = self._semantic.transform(texts)
            blocks.append(sparse.csr_matrix(sem))
        if self._structural is not None:
            struct = self._structural.transform(texts)
            blocks.append(sparse.csr_matrix(struct))
        if not blocks:
            raise RuntimeError("No feature families enabled")
        return sparse.hstack(blocks, format="csr")

    def get_feature_names_out(self, input_features=None):
        names = []
        if self._surface is not None:
            names.extend(self._surface.get_feature_names_out())
        if self._semantic is not None:
            names.extend(self._semantic.get_feature_names_out())
        if self._structural is not None:
            names.extend(self._structural.get_feature_names_out())
        return np.array(names)


def build_feature_extractor(regime_name: str, cfg: Dict[str, Any]) -> HybridFeatureExtractor:
    """Factory: map ablation regime name -> HybridFeatureExtractor."""
    regimes = {r["name"]: r["features"] for r in cfg["ablation"]["regimes"]}
    if regime_name not in regimes:
        raise ValueError(f"Unknown regime '{regime_name}'. Known: {list(regimes)}")
    return HybridFeatureExtractor(families=regimes[regime_name], cfg=cfg)
