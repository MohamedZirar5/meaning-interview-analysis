"""Pair each participant answer with the interviewer question(s) before it.

The "question" is everything the interviewer said since the participant's previous
answer, not only the last sentence (`previous_other` in the raw files often misses
the actual question). Filler answers ("yeah", "mm-hmm") are kept, flagged with
`is_filler`, so they still show up as context but can be skipped when scoring.

Shared with Mohamed's per-question analysis (idea 3).
"""

from __future__ import annotations

from typing import Any

from interview_analysis.preprocessing.transcripts import (
    PARTICIPANT,
    Interview,
    is_filler,
)


def build_qa_pairs(interview: Interview, study: dict[str, Any]) -> list[dict[str, Any]]:
    fillers = study.get("fillers", [])
    pairs: list[dict[str, Any]] = []
    question_parts: list[str] = []
    for turn in interview.turns:
        if turn.role != PARTICIPANT:
            question_parts.append(turn.text)
            continue
        idx = len(pairs)
        pairs.append(
            {
                "answer_id": f"{interview.interview_id}#{idx:03d}",
                "interview_id": interview.interview_id,
                "participant": interview.participant,
                "order": interview.order,
                "condition": interview.condition,
                "index": idx,
                "question": " ".join(question_parts),
                "answer": turn.text,
                "start": turn.start,
                "end": turn.end,
                "part": turn.part,
                "is_filler": is_filler(turn.text, fillers),
            }
        )
        question_parts = []
    return pairs
