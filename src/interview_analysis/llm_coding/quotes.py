"""Check that the quotes returned by the model really come from the answer.

Cheapest check against made-up evidence. Reported per dimension as
`exact` / `fuzzy` / `not_found` / `empty`.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    text = text.translate(_QUOTES).lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


def check_quote(quote: str | None, answer: str, threshold: float = 0.9) -> str:
    q = normalize(quote or "")
    if not q:
        return "empty"
    a = normalize(answer)
    if f" {q} " in f" {a} ":  # whole words only
        return "exact"
    # fuzzy: best match over windows of about the quote's length (transcription noise,
    # small changes like a dropped "uh")
    qw, aw = q.split(), a.split()
    n = len(qw)
    best = 0.0
    for size in {max(1, n - 1), n, n + 1}:
        for i in range(max(1, len(aw) - size + 1)):
            best = max(best, SequenceMatcher(None, q, " ".join(aw[i : i + size])).ratio())
            if best >= threshold:
                return "fuzzy"
    return "not_found"


def quote_found(match: str) -> bool:
    return match in ("exact", "fuzzy")
