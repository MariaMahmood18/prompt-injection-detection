"""Semantic feature family.

Default backend: fastembed (ONNX, CPU-only, no PyTorch / Visual C++).
Fallback: sentence-transformers if explicitly requested and available.

Optionally appends cosine similarity to class centroids computed on the
training set (prototype features).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


# Map common ST model ids -> fastembed model names
_FASTEMBED_ALIASES = {
    "sentence-transformers/all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
}


class SemanticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Dense embedding features (+ optional prototype similarities)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
        normalize: bool = True,
        prototype_similarity: bool = True,
        device: str = "cpu",
        backend: str = "fastembed",  # "fastembed" | "sentence-transformers"
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.prototype_similarity = prototype_similarity
        self.device = device
        self.backend = backend

        self._model = None
        self._backend_used: Optional[str] = None
        self._benign_centroid: Optional[np.ndarray] = None
        self._injection_centroid: Optional[np.ndarray] = None
        self._dim: Optional[int] = None

    def _load_model(self):
        if self._model is not None:
            return

        backend = (self.backend or "fastembed").lower()

        if backend == "fastembed":
            from fastembed import TextEmbedding

            fe_name = _FASTEMBED_ALIASES.get(self.model_name, self.model_name)
            self._model = TextEmbedding(model_name=fe_name)
            self._backend_used = "fastembed"
            return

        if backend in {"sentence-transformers", "st", "torch"}:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._backend_used = "sentence-transformers"
            return

        raise ValueError(
            f"Unknown semantic backend '{self.backend}'. "
            "Use 'fastembed' (recommended, no torch) or 'sentence-transformers'."
        )

    def _encode(self, texts: List[str]) -> np.ndarray:
        self._load_model()
        texts = [t if isinstance(t, str) else str(t) for t in texts]

        if self._backend_used == "fastembed":
            # fastembed returns a generator of vectors
            vectors = list(self._model.embed(texts, batch_size=self.batch_size))
            emb = np.asarray(vectors, dtype=np.float32)
            if self.normalize:
                norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
                emb = emb / norms
            return emb

        # sentence-transformers path
        emb = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return emb.astype(np.float32)

    def fit(self, X, y=None):
        texts = list(X)
        emb = self._encode(texts)
        self._dim = int(emb.shape[1])

        if self.prototype_similarity and y is not None:
            y_arr = np.asarray(y).astype(int)
            if (y_arr == 0).any():
                self._benign_centroid = emb[y_arr == 0].mean(axis=0)
                if self.normalize:
                    n = np.linalg.norm(self._benign_centroid) + 1e-12
                    self._benign_centroid = self._benign_centroid / n
            if (y_arr == 1).any():
                self._injection_centroid = emb[y_arr == 1].mean(axis=0)
                if self.normalize:
                    n = np.linalg.norm(self._injection_centroid) + 1e-12
                    self._injection_centroid = self._injection_centroid / n
        return self

    def transform(self, X):
        texts = list(X)
        emb = self._encode(texts)

        if not self.prototype_similarity:
            return emb

        extras = []
        if self._benign_centroid is not None:
            extras.append(emb @ self._benign_centroid)
        else:
            extras.append(np.zeros(len(texts), dtype=np.float32))
        if self._injection_centroid is not None:
            extras.append(emb @ self._injection_centroid)
        else:
            extras.append(np.zeros(len(texts), dtype=np.float32))

        extras.append(extras[1] - extras[0])
        proto = np.stack(extras, axis=1).astype(np.float32)
        return np.hstack([emb, proto])

    def get_feature_names_out(self, input_features=None):
        dim = self._dim or 384
        names = [f"sem_{i}" for i in range(dim)]
        if self.prototype_similarity:
            names += ["cos_benign", "cos_injection", "cos_inj_minus_benign"]
        return np.array(names)
