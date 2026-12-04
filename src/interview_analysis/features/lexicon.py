"""Interview-level text features: lexicon densities, comparative language and fluency."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..preprocessing.qa_latency import build_turns
from .linguistic import sentences


def compile_patterns(patterns: dict[str, str] | None) -> dict[str, re.Pattern]:
    return {k: re.compile(v, re.IGNORECASE) for k, v in (patterns or {}).items()}


def mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio (lexical diversity independent of length)."""
    if len(tokens) < window:
        return len(set(tokens)) / max(len(tokens), 1)
    return float(
        np.mean(
            [
                len(set(tokens[i : i + window])) / window
                for i in range(0, len(tokens) - window + 1, 5)
            ]
        )
    )


def interview_text_features(
    interview: dict[str, Any],
    lexicons: dict[str, re.Pattern],
    comparatives: dict[str, re.Pattern] | None = None,
) -> dict[str, float]:
    """Features of the participant's speech in one interview (densities per 100 words)."""
    turns = build_turns(interview["exp_segs"], interview["part_segs"])
    text = " ".join(t["text"] for t in turns if t["role"] == "part")
    tokens = re.findall(r"[a-z']+", text.lower())
    n = max(len(tokens), 1)
    feats = {
        "n_words": float(len(tokens)),
        "mattr": mattr(tokens),
        "ellipsis_per100w": 100 * len(re.findall(r"\.\.\.|…", text)) / n,
        "repetition_per100w": 100
        * sum(tokens[i] == tokens[i - 1] for i in range(1, len(tokens)))
        / n,
    }
    for name, pattern in lexicons.items():
        feats[f"{name}_per100w"] = 100 * len(pattern.findall(text)) / n
    if comparatives:
        more = less = same = 0
        for sent in sentences(text):
            if comparatives["session_reference"].search(sent):
                more += len(comparatives["more"].findall(sent))
                less += len(comparatives["less"].findall(sent))
                same += len(comparatives["same"].findall(sent))
        feats.update(
            {
                "comp_more_per100w": 100 * more / n,
                "comp_less_per100w": 100 * less / n,
                "comp_same_per100w": 100 * same / n,
                "comp_polarity": (more - less) / (more + less + 1),
            }
        )
    return feats
