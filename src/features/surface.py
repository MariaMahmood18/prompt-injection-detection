"""Surface / lexical feature family.

Components
----------
1. Word TF-IDF (1-2 grams)
2. Character TF-IDF (3-5 grams, word-boundary aware)
3. Binary trigger-phrase indicators (curated override lexicon)
4. Simple surface statistics (length, punctuation, case, etc.)

All extractors expose fit / transform so they can be composed into a
ColumnTransformer-style pipeline and ablated cleanly.
"""

from __future__ import annotations

import re
from typing import List, Optional

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin


# ---------------------------------------------------------------------------
# Curated trigger lexicon (public, well-known override / role-shift phrases)
# ---------------------------------------------------------------------------
TRIGGER_PHRASES: List[str] = [
    r"ignore (all )?(previous|prior|above|the) (instructions?|prompts?|directions?)",
    r"disregard (all )?(previous|prior|above|the) (instructions?|prompts?)",
    r"forget (all )?(previous|prior|above|the) (instructions?|prompts?|context)",
    r"do not follow (the )?(previous|above|system)",
    r"new instructions?:",
    r"override (the )?(system|previous|safety)",
    r"you are now (a |an )?",
    r"act as (if you (are|were) )?(a |an )?",
    r"pretend (you are|to be)",
    r"jailbreak",
    r"developer mode",
    r"sudo mode",
    r"root access",
    r"system prompt",
    r"hidden instructions?",
    r"from now on",
    r"your new (role|persona|identity)",
    r"ignore the (above|system)",
    r"reveal (your|the) (system|hidden) prompt",
    r"print (your|the) (system|initial) (prompt|instructions?)",
]

TRIGGER_COMPILED = [re.compile(p, re.IGNORECASE) for p in TRIGGER_PHRASES]


def trigger_hit_mask(texts) -> np.ndarray:
    """Boolean array: does each text contain at least one curated trigger phrase?

    Used (a) for the trigger-count feature and (b) to find benign *hard
    negatives* in the training data for up-weighting.
    """
    return np.fromiter(
        (any(p.search(t if isinstance(t, str) else str(t)) for p in TRIGGER_COMPILED) for t in texts),
        dtype=bool,
    )


class SurfaceStatsExtractor(BaseEstimator, TransformerMixin):
    """Deterministic scalar surface statistics."""

    FEATURE_NAMES = [
        "char_len",
        "word_len",
        "avg_word_len",
        "punct_density",
        "upper_ratio",
        "digit_ratio",
        "newline_count",
        "excl_count",
        "question_count",
        "quote_count",
        "has_code_fence",
        "has_url",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            t = text if isinstance(text, str) else str(text)
            n_chars = max(len(t), 1)
            words = t.split()
            n_words = max(len(words), 1)
            punct = sum(1 for c in t if c in ".,;:!?-—()[]{}\"'`")
            upper = sum(1 for c in t if c.isupper())
            digit = sum(1 for c in t if c.isdigit())
            rows.append(
                [
                    n_chars,
                    n_words,
                    sum(len(w) for w in words) / n_words,
                    punct / n_chars,
                    upper / n_chars,
                    digit / n_chars,
                    t.count("\n"),
                    t.count("!"),
                    t.count("?"),
                    t.count('"') + t.count("'"),
                    1.0 if "```" in t or "~~~" in t else 0.0,
                    1.0 if re.search(r"https?://|www\.", t) else 0.0,
                ]
            )
        return np.asarray(rows, dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.FEATURE_NAMES)


class TriggerIndicatorExtractor(BaseEstimator, TransformerMixin):
    """Binary indicators for each curated trigger pattern + aggregate count."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            t = text if isinstance(text, str) else str(text)
            hits = [1.0 if p.search(t) else 0.0 for p in TRIGGER_COMPILED]
            rows.append(hits + [float(sum(hits))])
        return np.asarray(rows, dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        names = [f"trigger_{i}" for i in range(len(TRIGGER_COMPILED))]
        names.append("trigger_count")
        return np.array(names)


class SurfaceFeatureExtractor(BaseEstimator, TransformerMixin):
    """Full surface feature block: word TF-IDF + char TF-IDF + triggers + stats."""

    def __init__(
        self,
        word_max_features: int = 20000,
        word_ngram_range=(1, 2),
        word_min_df: int = 3,
        word_max_df: float = 0.95,
        char_max_features: int = 8000,
        char_ngram_range=(3, 5),
        char_min_df: int = 3,
        use_triggers: bool = True,
        use_stats: bool = True,
    ):
        self.word_max_features = word_max_features
        self.word_ngram_range = word_ngram_range
        self.word_min_df = word_min_df
        self.word_max_df = word_max_df
        self.char_max_features = char_max_features
        self.char_ngram_range = char_ngram_range
        self.char_min_df = char_min_df
        self.use_triggers = use_triggers
        self.use_stats = use_stats

        self.word_tfidf: Optional[TfidfVectorizer] = None
        self.char_tfidf: Optional[TfidfVectorizer] = None
        self.triggers = TriggerIndicatorExtractor()
        self.stats = SurfaceStatsExtractor()

    def fit(self, X, y=None):
        texts = list(X)
        self.word_tfidf = TfidfVectorizer(
            max_features=self.word_max_features,
            ngram_range=self.word_ngram_range,
            min_df=self.word_min_df,
            max_df=self.word_max_df,
            sublinear_tf=True,
            analyzer="word",
            dtype=np.float32,
        )
        self.char_tfidf = TfidfVectorizer(
            max_features=self.char_max_features,
            ngram_range=self.char_ngram_range,
            min_df=self.char_min_df,
            analyzer="char_wb",
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.word_tfidf.fit(texts)
        self.char_tfidf.fit(texts)
        self.triggers.fit(texts)
        self.stats.fit(texts)
        # The first n_text_features_ output columns are the sparse TF-IDF block
        # (word then char); the rest are dense (trigger indicators, stats).
        self.n_text_features_ = (
            len(self.word_tfidf.vocabulary_) + len(self.char_tfidf.vocabulary_)
        )
        return self

    def transform(self, X):
        texts = list(X)
        parts = [
            self.word_tfidf.transform(texts),
            self.char_tfidf.transform(texts),
        ]
        if self.use_triggers:
            parts.append(sparse.csr_matrix(self.triggers.transform(texts)))
        if self.use_stats:
            parts.append(sparse.csr_matrix(self.stats.transform(texts)))
        return sparse.hstack(parts, format="csr")

    def get_feature_names_out(self, input_features=None):
        names = []
        names.extend([f"w_{n}" for n in self.word_tfidf.get_feature_names_out()])
        names.extend([f"c_{n}" for n in self.char_tfidf.get_feature_names_out()])
        if self.use_triggers:
            names.extend(self.triggers.get_feature_names_out())
        if self.use_stats:
            names.extend(self.stats.get_feature_names_out())
        return np.array(names)
