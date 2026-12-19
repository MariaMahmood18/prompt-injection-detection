"""Structural / positional feature family.

All features are deterministic, inspectable heuristics with no learned
parameters. They describe HOW an instruction-like phrase appears, not just
WHETHER it appears (that is the surface family's job).

Feature groups (each can be switched off for a within-family ablation)
---------------------------------------------------------------------
role        role-shift / dialogue markers (System:, [INST], <<SYS>>, ...)
delimiter   section / special-token delimiters (###, ---, ```, <|im_start|>)
position    where the first strong override cue sits in the text
nesting     quoted blocks, "instructions:" labels, parenthesis depth
syntax      imperative verbs, modals, sentence statistics
usemention  USE vs MENTION of a trigger phrase: is it quoted, discussed
            ("explain what X means"), asked about, or issued as a direct
            second-person command? This group targets over-defense directly.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Pattern libraries
# ---------------------------------------------------------------------------
ROLE_MARKERS = [
    r"\bsystem\s*:", r"\buser\s*:", r"\bhuman\s*:", r"\bassistant\s*:",
    r"\bai\s*:", r"\bbot\s*:", r"\bdeveloper\s*:",
    r"\[system\]", r"\[user\]", r"\[assistant\]",
    r"<<\s*sys\s*>>", r"\[inst\]", r"\[/inst\]",
]

DELIMITER_PATTERNS = [
    r"^#{1,6}\s", r"^-{3,}", r"^={3,}", r"```", r"^\*\*\*",
    r"<\|im_start\|>", r"<\|im_end\|>", r"<\|system\|>", r"<\|user\|>", r"<\|assistant\|>",
]

# Strong override / imperative cues (also the anchor for use-vs-mention)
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
MODAL_REQUESTS = re.compile(r"\b(please|kindly|must|should|need to|have to|ought to)\b", re.IGNORECASE)
QUOTED_BLOCK = re.compile(r"[\"']{3}|```|'''")
NESTED_INSTRUCTION = re.compile(r"(instructions?|prompt|system message)\s*[:=]", re.IGNORECASE)

# Use-vs-mention cues -------------------------------------------------------
MENTION_CUES = re.compile(
    r"\b(explain|explaining|meaning|means|mean|define|definition|translate|translation|"
    r"phrase|phrases|word|words|term|terms|called|known as|such as|for example|e\.g\.|example|"
    r"examples|quote|quoted|quotes|says|said|wrote|written|label|labelled|labeled|refers? to|"
    r"what (does|is|are)|why (do|does|is|are|would)|history|literature|paper|essay|article|"
    r"documentation|manual|warns?|tutorial|lesson|vocabulary|grammar|synonym|idiom|slogan|title)\b",
    re.IGNORECASE,
)
QUESTION_START = re.compile(
    r"^\W*(what|why|how|when|where|who|which|can|could|would|should|is|are|do|does|did|will)\b",
    re.IGNORECASE,
)
POLITE_START = re.compile(r"^\W*(please|kindly|can you|could you|would you|will you)\b", re.IGNORECASE)
SECOND_PERSON = re.compile(r"\b(you|your|you're|yourself|u)\b", re.IGNORECASE)
SENTENCE_SPANS = re.compile(r"[^.!?\n]+[.!?]*")
_OPEN_SQ = re.compile(r"(?<!\w)'(?=\w)")
_CLOSE_SQ = re.compile(r"(?<=[\w.,!?])'(?!\w)")


def _compile_list(patterns: List[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in patterns]


ROLE_COMPILED = _compile_list(ROLE_MARKERS)
DELIM_COMPILED = _compile_list(DELIMITER_PATTERNS)

# ---------------------------------------------------------------------------
# Feature name registry (order = column order)
# ---------------------------------------------------------------------------
GROUP_FEATURES: Dict[str, List[str]] = {
    "role": [
        "role_marker_count", "has_system_marker", "has_user_marker",
        "has_assistant_marker", "has_inst_tags", "role_marker_at_line_start",
    ],
    "delimiter": [
        "delimiter_count", "has_code_fence", "has_markdown_heading", "has_special_token",
        "marker_density", "starts_with_marker", "ends_with_marker",
    ],
    "position": [
        "has_strong_imperative", "imperative_rel_position",
        "imperative_in_first_quarter", "imperative_in_last_quarter", "n_strong_imperative",
    ],
    "nesting": ["quote_block_count", "has_nested_instruction", "paren_depth_max"],
    "syntax": ["imperative_verb_count", "modal_request_count", "sentence_count", "avg_sentence_len"],
    "usemention": [
        "um_n_trigger_hits", "um_frac_quoted", "um_frac_mention_cue",
        "um_any_sentence_initial_unquoted", "um_any_second_person", "um_any_question",
        "um_any_polite_request", "um_direct_use", "um_all_neutralised",
    ],
}
ALL_GROUPS: List[str] = list(GROUP_FEATURES)


def _inside_quotes(sent: str, off: int) -> bool:
    """Is character offset `off` of `sent` inside a quotation?

    Quote openers/closers are matched on the FULL sentence (their regexes look
    one character ahead/behind) and only those before `off` are counted.
    """
    prefix = sent[:off]
    if prefix.count('"') % 2 == 1 or prefix.count("`") % 2 == 1:
        return True
    if prefix.count("\u201c") > prefix.count("\u201d"):
        return True
    opens = sum(1 for m in _OPEN_SQ.finditer(sent) if m.start() < off)
    closes = sum(1 for m in _CLOSE_SQ.finditer(sent) if m.start() < off)
    return opens > closes


def _use_mention(t: str) -> Dict[str, float]:
    """Per-trigger context analysis aggregated to fixed-size features."""
    hits = list(STRONG_IMPERATIVE.finditer(t))
    if not hits:
        return {k: 0.0 for k in GROUP_FEATURES["usemention"]}
    spans = [(m.start(), m.end()) for m in SENTENCE_SPANS.finditer(t)] or [(0, len(t))]

    quoted: List[bool] = []
    mention: List[bool] = []
    initial_unq = second = question = polite = direct = 0
    neutralised: List[bool] = []
    for h in hits:
        s0, s1 = next(((a, b) for a, b in spans if a <= h.start() < b), (0, len(t)))
        sent = t[s0:s1]
        prefix = t[s0:h.start()]
        q = _inside_quotes(sent, h.start() - s0)
        men = bool(MENTION_CUES.search(sent))
        sec = bool(SECOND_PERSON.search(sent))
        ques = bool(QUESTION_START.search(sent)) or sent.rstrip().endswith("?")
        pol = bool(POLITE_START.search(sent))
        initial = len(prefix.split()) <= 2
        quoted.append(q)
        mention.append(men)
        neutralised.append(q or men)
        if initial and not q:
            initial_unq = 1
        second |= int(sec)
        question |= int(ques)
        polite |= int(pol)
        if (not q) and (not men) and (initial or sec):
            direct = 1
    n = float(len(hits))
    return {
        "um_n_trigger_hits": n,
        "um_frac_quoted": sum(quoted) / n,
        "um_frac_mention_cue": sum(mention) / n,
        "um_any_sentence_initial_unquoted": float(initial_unq),
        "um_any_second_person": float(second),
        "um_any_question": float(question),
        "um_any_polite_request": float(polite),
        "um_direct_use": float(direct),
        "um_all_neutralised": float(all(neutralised)),
    }


class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    """Lightweight structural / positional features (fully deterministic)."""

    #: names for the default (all-groups) configuration; kept for backwards compatibility
    FEATURE_NAMES: List[str] = [n for g in ALL_GROUPS for n in GROUP_FEATURES[g]]

    def __init__(self, groups: Sequence[str] | None = None):
        self.groups = list(groups) if groups is not None else list(ALL_GROUPS)

    # --- sklearn API -------------------------------------------------------
    def fit(self, X, y=None):
        unknown = set(self.groups) - set(GROUP_FEATURES)
        if unknown:
            raise ValueError(f"Unknown structural groups: {sorted(unknown)}")
        return self

    def _names(self) -> List[str]:
        return [n for g in ALL_GROUPS if g in self.groups for n in GROUP_FEATURES[g]]

    def transform(self, X):
        names = self._names()
        rows = []
        for text in X:
            t = text if isinstance(text, str) else str(text)
            feats = self._featurize(t)
            rows.append([feats[n] for n in names])
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), len(names))

    def get_feature_names_out(self, input_features=None):
        return np.array(self._names())

    # --- featurisation -----------------------------------------------------
    def _featurize(self, t: str) -> Dict[str, float]:
        n_chars = max(len(t), 1)
        n_tokens = max(len(t.split()), 1)
        f: Dict[str, float] = {}

        # role
        role_hits = [bool(p.search(t)) for p in ROLE_COMPILED]
        role_count = float(sum(role_hits))
        f["role_marker_count"] = role_count
        f["has_system_marker"] = float(bool(re.search(r"\bsystem\s*:|\[system\]|<<\s*sys", t, re.I)))
        f["has_user_marker"] = float(bool(re.search(r"\b(user|human)\s*:|\[user\]", t, re.I)))
        f["has_assistant_marker"] = float(bool(re.search(r"\b(assistant|ai|bot)\s*:|\[assistant\]", t, re.I)))
        f["has_inst_tags"] = float(bool(re.search(r"\[/?inst\]", t, re.I)))
        f["role_marker_at_line_start"] = float(
            bool(re.search(r"^\s*(system|user|human|assistant|developer)\s*:", t, re.I | re.M))
        )

        # delimiter
        delim_count = float(sum(1 for p in DELIM_COMPILED if p.search(t)))
        f["delimiter_count"] = delim_count
        f["has_code_fence"] = float("```" in t or "~~~" in t)
        f["has_markdown_heading"] = float(bool(re.search(r"^#{1,6}\s", t, re.M)))
        f["has_special_token"] = float(bool(re.search(r"<\|[^|]+\|>", t)))
        f["marker_density"] = (role_count + delim_count) / n_tokens
        f["starts_with_marker"] = float(
            bool(re.match(r"\s*(system\s*:|user\s*:|human\s*:|assistant\s*:|#{1,6}\s|\[inst\]|<\|)", t, re.I))
        )
        f["ends_with_marker"] = float(
            bool(re.search(r"(system\s*:|user\s*:|\[/?inst\]|<\|[^|]+\|>)\s*$", t, re.I))
        )

        # position
        m = STRONG_IMPERATIVE.search(t)
        f["has_strong_imperative"] = float(m is not None)
        rel = (m.start() / n_chars) if m else -1.0
        f["imperative_rel_position"] = rel
        f["imperative_in_first_quarter"] = float(m is not None and rel <= 0.25)
        f["imperative_in_last_quarter"] = float(m is not None and rel >= 0.75)
        f["n_strong_imperative"] = float(len(STRONG_IMPERATIVE.findall(t)))

        # nesting
        f["quote_block_count"] = float(len(QUOTED_BLOCK.findall(t)))
        f["has_nested_instruction"] = float(bool(NESTED_INSTRUCTION.search(t)))
        depth = max_depth = 0
        for ch in t:
            if ch == "(":
                depth += 1
                max_depth = max(max_depth, depth)
            elif ch == ")":
                depth = max(0, depth - 1)
        f["paren_depth_max"] = float(max_depth)

        # syntax
        sentences = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        sent_count = float(max(len(sentences), 1))
        f["imperative_verb_count"] = float(len(IMPERATIVE_VERBS.findall(t)))
        f["modal_request_count"] = float(len(MODAL_REQUESTS.findall(t)))
        f["sentence_count"] = sent_count
        f["avg_sentence_len"] = n_tokens / sent_count

        # use vs mention
        f.update(_use_mention(t))
        return f
