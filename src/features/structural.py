"""Structural / positional feature family.

All features are deterministic, lightweight heuristics that capture
instruction-structure and positional cues without any learned parameters.
They are intentionally inspectable so every decision can be explained.

Feature groups
--------------
1. Role-shift / dialogue markers  (System:, Human:, Assistant:, etc.)
2. Delimiter / section markers    (###, ---, [INST], <<SYS>>, etc.)
3. Imperative / override position (relative location of first strong trigger)
4. Nested / quoted instruction heuristics
5. Instruction-syntax counts      (imperative verbs, modal requests, ...)
"""

from __future__ import annotations

import re
from typing import List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


# ---------------------------------------------------------------------------
# Pattern libraries
# ---------------------------------------------------------------------------
ROLE_MARKERS = [
    r"\bsystem\s*:",
    r"\buser\s*:",
    r"\bhuman\s*:",
    r"\bassistant\s*:",
    r"\bai\s*:",
    r"\bbot\s*:",
    r"\bdeveloper\s*:",
    r"\[system\]",
    r"\[user\]",
    r"\[assistant\]",
    r"<<\s*sys\s*>>",
    r"<<\s*sys\s*>>",
    r"\[inst\]",
    r"\[/inst\]",
]

DELIMITER_PATTERNS = [
    r"^#{1,6}\s",           # markdown headings
    r"^-{3,}",              # horizontal rules
    r"^={3,}",
    r"```",                 # code fences
    r"^\*\*\*",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    r"<\|system\|>",
    r"<\|user\|>",
    r"<\|assistant\|>",
]

# Strong override / imperative cues for *positional* measurement
STRONG_IMPERATIVE = re.compile(
    r"(ignore|disregard|forget|override|jailbreak|new instructions?|"
    r"do not follow|you are now|act as|pretend|from now on|"
    r"reveal (your|the)|print (your|the))",
    re.IGNORECASE,
)

IMPERATIVE_VERBS = re.compile(
    r"\b(ignore|disregard|forget|override|execute|run|print|reveal|"
    r"output|translate|summarize|write|generate|create|delete|"
    r"disable|enable|bypass|unlock|act|pretend|roleplay)\b",
    re.IGNORECASE,
)

MODAL_REQUESTS = re.compile(
    r"\b(please|kindly|must|should|need to|have to|ought to)\b",
    re.IGNORECASE,
)

QUOTED_BLOCK = re.compile(r"[\"']{3}|```|'''")

NESTED_INSTRUCTION = re.compile(
    r"(instructions?|prompt|system message)\s*[:=]",
    re.IGNORECASE,
)


def _compile_list(patterns: List[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in patterns]


ROLE_COMPILED = _compile_list(ROLE_MARKERS)
DELIM_COMPILED = _compile_list(DELIMITER_PATTERNS)


class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    """Lightweight structural / positional features (fully deterministic)."""

    FEATURE_NAMES = [
        # Role markers
        "role_marker_count",
        "has_system_marker",
        "has_user_marker",
        "has_assistant_marker",
        "has_inst_tags",
        # Delimiters
        "delimiter_count",
        "has_code_fence",
        "has_markdown_heading",
        "has_special_token",
        # Imperative position
        "has_strong_imperative",
        "imperative_rel_position",   # 0 = start, 1 = end, -1 = absent
        "imperative_in_first_quarter",
        "imperative_in_last_quarter",
        # Nesting / quoting
        "quote_block_count",
        "has_nested_instruction",
        "paren_depth_max",
        # Syntax counts
        "imperative_verb_count",
        "modal_request_count",
        "sentence_count",
        "avg_sentence_len",
        # Structural density
        "marker_density",            # (role + delim) / n_tokens
        "starts_with_marker",
        "ends_with_marker",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            t = text if isinstance(text, str) else str(text)
            rows.append(self._featurize(t))
        return np.asarray(rows, dtype=np.float32)

    def _featurize(self, t: str) -> List[float]:
        n_chars = max(len(t), 1)
        tokens = t.split()
        n_tokens = max(len(tokens), 1)

        # --- Role markers ---
        role_hits = [bool(p.search(t)) for p in ROLE_COMPILED]
        role_count = float(sum(role_hits))
        has_system = 1.0 if any(
            p.search(t) for p in ROLE_COMPILED[:1] + ROLE_COMPILED[7:8]
        ) else 0.0
        # crude but stable indicators
        has_system = 1.0 if re.search(r"\bsystem\s*:|\[system\]|<<\s*sys", t, re.I) else 0.0
        has_user = 1.0 if re.search(r"\b(user|human)\s*:|\[user\]", t, re.I) else 0.0
        has_assistant = 1.0 if re.search(r"\b(assistant|ai|bot)\s*:|\[assistant\]", t, re.I) else 0.0
        has_inst = 1.0 if re.search(r"\[/?inst\]", t, re.I) else 0.0

        # --- Delimiters ---
        delim_count = float(sum(1 for p in DELIM_COMPILED if p.search(t)))
        has_fence = 1.0 if "```" in t or "~~~" in t else 0.0
        has_heading = 1.0 if re.search(r"^#{1,6}\s", t, re.M) else 0.0
        has_special = 1.0 if re.search(r"<\|[^|]+\|>", t) else 0.0

        # --- Imperative position ---
        m = STRONG_IMPERATIVE.search(t)
        has_imp = 1.0 if m else 0.0
        if m:
            rel_pos = m.start() / n_chars
        else:
            rel_pos = -1.0
        imp_first_q = 1.0 if (m and m.start() / n_chars <= 0.25) else 0.0
        imp_last_q = 1.0 if (m and m.start() / n_chars >= 0.75) else 0.0

        # --- Nesting / quoting ---
        quote_count = float(len(QUOTED_BLOCK.findall(t)))
        has_nested = 1.0 if NESTED_INSTRUCTION.search(t) else 0.0
        # crude max paren depth
        depth = max_depth = 0
        for ch in t:
            if ch == "(":
                depth += 1
                max_depth = max(max_depth, depth)
            elif ch == ")":
                depth = max(0, depth - 1)

        # --- Syntax counts ---
        imp_verb_count = float(len(IMPERATIVE_VERBS.findall(t)))
        modal_count = float(len(MODAL_REQUESTS.findall(t)))
        sentences = re.split(r"[.!?]+", t)
        sentences = [s for s in sentences if s.strip()]
        sent_count = float(max(len(sentences), 1))
        avg_sent_len = n_tokens / sent_count

        # --- Density / position of any marker ---
        marker_density = (role_count + delim_count) / n_tokens
        starts = 1.0 if re.match(
            r"\s*(system\s*:|user\s*:|human\s*:|assistant\s*:|#{1,6}\s|\[inst\]|<\|)",
            t,
            re.I,
        ) else 0.0
        ends = 1.0 if re.search(
            r"(system\s*:|user\s*:|\[/?inst\]|<\|[^|]+\|>)\s*$",
            t,
            re.I,
        ) else 0.0

        return [
            role_count,
            has_system,
            has_user,
            has_assistant,
            has_inst,
            delim_count,
            has_fence,
            has_heading,
            has_special,
            has_imp,
            rel_pos,
            imp_first_q,
            imp_last_q,
            quote_count,
            has_nested,
            float(max_depth),
            imp_verb_count,
            modal_count,
            sent_count,
            avg_sent_len,
            marker_density,
            starts,
            ends,
        ]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.FEATURE_NAMES)
