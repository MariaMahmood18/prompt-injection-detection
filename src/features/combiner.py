"""Compose surface / semantic / structural feature blocks for ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from src.features.semantic import SemanticFeatureExtractor
from src.features.structural import StructuralFeatureExtractor
from src.features.surface import SurfaceFeatureExtractor


class HybridFeatureExtractor(BaseEstimator, TransformerMixin):
    """Configurable concatenation of the three feature families.

    Column layout (fixed): [surface TF-IDF (sparse) | surface dense | semantic | structural].
    `n_text_features_` is the width of the leading sparse TF-IDF block (0 if the
    surface family is not used); downstream stacked models rely on it.
    """

    def __init__(self, families: Sequence[str], cfg: Dict[str, Any], seed: Optional[int] = None):
        self.families = list(families)
        self.cfg = cfg
        self.seed = seed
        self._surface: Optional[SurfaceFeatureExtractor] = None
        self._semantic: Optional[SemanticFeatureExtractor] = None
        self._structural: Optional[StructuralFeatureExtractor] = None
        self.n_text_features_ = 0

    def _build_extractors(self) -> None:
        fcfg = self.cfg.get("features", {})
        seed = int(self.seed if self.seed is not None else self.cfg.get("seed", 42))
        self._surface = self._semantic = self._structural = None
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
            cache = Path(self.cfg.get("paths", {}).get("cache", "artifacts/cache")) / "embeddings"
            self._semantic = SemanticFeatureExtractor(
                model_name=sec.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
                batch_size=sec.get("batch_size", 64),
                normalize=sec.get("normalize", True),
                prototype_similarity=sec.get("prototype_similarity", True),
                device=self.cfg.get("runtime", {}).get("device", "cpu"),
                backend=sec.get("backend", "sentence-transformers"),
                cache_dir=str(cache),
                prototype_folds=sec.get("prototype_folds", 5),
                random_state=seed,
            )
        if "structural" in self.families:
            self._structural = StructuralFeatureExtractor(groups=fcfg.get("structural", {}).get("groups"))

    @staticmethod
    def _to_sparse(block) -> sparse.csr_matrix:
        return block if sparse.issparse(block) else sparse.csr_matrix(np.asarray(block, dtype=np.float32))

    def _assemble(self, blocks) -> sparse.csr_matrix:
        if not blocks:
            raise RuntimeError("No feature families enabled")
        return sparse.hstack([self._to_sparse(b) for b in blocks], format="csr")

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Fit every enabled family and return training features.

        Uses each family's own fit_transform so that the semantic family can
        return out-of-fold prototype similarities (no label leakage).
        """
        self._build_extractors()
        texts = list(X)
        blocks = []
        if self._surface is not None:
            blocks.append(self._surface.fit(texts, y).transform(texts))
            self.n_text_features_ = int(self._surface.n_text_features_)
        else:
            self.n_text_features_ = 0
        if self._semantic is not None:
            blocks.append(self._semantic.fit_transform(texts, y))
        if self._structural is not None:
            blocks.append(self._structural.fit(texts, y).transform(texts))
        return self._assemble(blocks)

    def transform(self, X):
        texts = list(X)
        blocks = []
        if self._surface is not None:
            blocks.append(self._surface.transform(texts))
        if self._semantic is not None:
            blocks.append(self._semantic.transform(texts))
        if self._structural is not None:
            blocks.append(self._structural.transform(texts))
        return self._assemble(blocks)

    def get_feature_names_out(self, input_features=None):
        names = []
        for ext in (self._surface, self._semantic, self._structural):
            if ext is not None:
                names.extend(ext.get_feature_names_out())
        return np.array(names)


def build_feature_extractor(regime_name: str, cfg: Dict[str, Any], seed: Optional[int] = None) -> HybridFeatureExtractor:
    """Factory: map ablation regime name -> HybridFeatureExtractor."""
    regimes = {r["name"]: r["features"] for r in cfg["ablation"]["regimes"]}
    if regime_name not in regimes:
        raise ValueError(f"Unknown regime '{regime_name}'. Known: {list(regimes)}")
    return HybridFeatureExtractor(families=regimes[regime_name], cfg=cfg, seed=seed)
