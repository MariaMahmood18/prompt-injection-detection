"""Semantic feature family.

Backends
--------
fastembed              ONNX, CPU-only, no PyTorch
sentence-transformers  PyTorch (CPU)
hashing                OFFLINE deterministic stand-in (char n-gram hashing + SVD).
                       For unit tests / CI only; NOT a semantic model.

Two correctness / speed fixes over the first version
----------------------------------------------------
1. Prototype similarities (cosine to benign / injection centroids) are computed
   OUT-OF-FOLD on training data. Previously each training row was compared
   against centroids that included itself, which leaks the label into the
   features the classifier is trained on.
2. Embeddings are cached on disk (hash of model + texts), so the regimes that
   share the semantic family do not recompute them, and fit/transform on the
   same texts is not embedded twice.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold

_FASTEMBED_ALIASES = {
    "sentence-transformers/all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
}


def _l2(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


class SemanticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Dense embedding features (+ optional prototype similarities)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
        normalize: bool = True,
        prototype_similarity: bool = True,
        device: str = "cpu",
        backend: str = "sentence-transformers",
        cache_dir: Optional[str] = None,
        prototype_folds: int = 5,
        random_state: int = 42,
        hashing_dim: int = 64,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.prototype_similarity = prototype_similarity
        self.device = device
        self.backend = backend
        self.cache_dir = cache_dir
        self.prototype_folds = prototype_folds
        self.random_state = random_state
        self.hashing_dim = hashing_dim

        self._model = None
        self._backend_used: Optional[str] = None
        self._benign_centroid: Optional[np.ndarray] = None
        self._injection_centroid: Optional[np.ndarray] = None
        self._dim: Optional[int] = None
        self._hash_vec = None
        self._hash_svd = None

    def __getstate__(self):
        """Do not pickle the (large) embedding model; it is reloaded lazily."""
        state = super().__getstate__()
        state["_model"] = None
        return state

    # ------------------------------------------------------------------ models
    def _load_model(self):
        if self._model is not None or (self.backend or "").lower() == "hashing":
            return
        backend = (self.backend or "sentence-transformers").lower()
        if backend == "fastembed":
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=_FASTEMBED_ALIASES.get(self.model_name, self.model_name))
            self._backend_used = "fastembed"
        elif backend in {"sentence-transformers", "st", "torch"}:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._backend_used = "sentence-transformers"
        else:
            raise ValueError(
                f"Unknown semantic backend '{self.backend}'. "
                "Use 'sentence-transformers', 'fastembed' or 'hashing' (offline tests)."
            )

    # ---------------------------------------------------------------- encoding
    def _cache_path(self, texts: List[str]) -> Optional[Path]:
        if not self.cache_dir or (self.backend or "").lower() == "hashing":
            return None
        h = hashlib.sha1(f"{self.backend}|{self.model_name}|{self.normalize}".encode())
        for t in texts:
            h.update(b"\x00")
            h.update(t.encode("utf-8", "ignore"))
        d = Path(self.cache_dir)
        d.mkdir(parents=True, exist_ok=True)
        return d / f"emb_{h.hexdigest()[:24]}.npy"

    def _raw_encode(self, texts: List[str]) -> np.ndarray:
        if (self.backend or "").lower() == "hashing":
            return self._hashing_encode(texts)
        self._load_model()
        if self._backend_used == "fastembed":
            emb = np.asarray(list(self._model.embed(texts, batch_size=self.batch_size)), dtype=np.float32)
            return _l2(emb) if self.normalize else emb
        emb = self._model.encode(
            texts, batch_size=self.batch_size, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=self.normalize,
        )
        return emb.astype(np.float32)

    def _hashing_encode(self, texts: List[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import HashingVectorizer

        if self._hash_vec is None:
            self._hash_vec = HashingVectorizer(
                n_features=2 ** 12, analyzer="char_wb", ngram_range=(3, 4), alternate_sign=False, norm="l2"
            )
        M = self._hash_vec.transform(texts)
        if self._hash_svd is None:  # fitted lazily on the first (training) batch
            k = max(2, min(self.hashing_dim, M.shape[0] - 1, M.shape[1] - 1))
            self._hash_svd = TruncatedSVD(n_components=k, random_state=self.random_state).fit(M)
        emb = self._hash_svd.transform(M).astype(np.float32)
        return _l2(emb) if self.normalize else emb

    def _encode(self, texts) -> np.ndarray:
        texts = [t if isinstance(t, str) else str(t) for t in texts]
        path = self._cache_path(texts)
        if path is not None and path.exists():
            return np.load(path)
        emb = self._raw_encode(texts)
        if path is not None:
            np.save(path, emb)
        return emb

    # ---------------------------------------------------------------- prototypes
    @staticmethod
    def _centroid(emb: np.ndarray, mask: np.ndarray, normalize: bool) -> Optional[np.ndarray]:
        if not mask.any():
            return None
        c = emb[mask].mean(axis=0)
        return _l2(c) if normalize else c

    def _proto_features(self, emb: np.ndarray, benign: Optional[np.ndarray], inj: Optional[np.ndarray]) -> np.ndarray:
        n = len(emb)
        b = emb @ benign if benign is not None else np.zeros(n, dtype=np.float32)
        i = emb @ inj if inj is not None else np.zeros(n, dtype=np.float32)
        return np.stack([b, i, i - b], axis=1).astype(np.float32)

    # ------------------------------------------------------------------ sklearn
    def fit(self, X, y=None):
        self._fit_impl(list(X), y)
        return self

    def _fit_impl(self, texts, y):
        emb = self._encode(texts)
        self._dim = int(emb.shape[1])
        if self.prototype_similarity and y is not None:
            ya = np.asarray(y).astype(int)
            self._benign_centroid = self._centroid(emb, ya == 0, self.normalize)
            self._injection_centroid = self._centroid(emb, ya == 1, self.normalize)
        return emb

    def fit_transform(self, X, y=None, **fit_params):
        """Training-time features with OUT-OF-FOLD prototype similarities."""
        texts = list(X)
        emb = self._fit_impl(texts, y)
        if not self.prototype_similarity:
            return emb
        if y is None:
            return np.hstack([emb, self._proto_features(emb, None, None)])
        ya = np.asarray(y).astype(int)
        k = int(min(self.prototype_folds, np.bincount(ya).min())) if len(np.unique(ya)) > 1 else 0
        if k < 2:  # too few examples for CV: fall back (flagged by tiny data only)
            proto = self._proto_features(emb, self._benign_centroid, self._injection_centroid)
            return np.hstack([emb, proto])
        proto = np.zeros((len(emb), 3), dtype=np.float32)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state)
        for tr, te in skf.split(emb, ya):
            bc = self._centroid(emb[tr], ya[tr] == 0, self.normalize)
            ic = self._centroid(emb[tr], ya[tr] == 1, self.normalize)
            proto[te] = self._proto_features(emb[te], bc, ic)
        return np.hstack([emb, proto])

    def transform(self, X):
        emb = self._encode(list(X))
        if not self.prototype_similarity:
            return emb
        return np.hstack([emb, self._proto_features(emb, self._benign_centroid, self._injection_centroid)])

    def get_feature_names_out(self, input_features=None):
        names = [f"sem_{i}" for i in range(self._dim or 384)]
        if self.prototype_similarity:
            names += ["cos_benign", "cos_injection", "cos_inj_minus_benign"]
        return np.array(names)
