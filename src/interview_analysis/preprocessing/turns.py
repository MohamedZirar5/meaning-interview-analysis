"""Speaker turns and question -> answer pairs with response latency."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ..features.linguistic import (
    HESITATION_RE,
    UNCERTAINTY_RE,
    answer_type,
    classify_question,
    question_topic,
)

_PHASE_WORDS = {
    "one": 1,
    "1": 1,
    "first": 1,
    "two": 2,
    "2": 2,
    "second": 2,
    "three": 3,
    "3": 3,
    "third": 3,
}


def build_turns(
    exp_segs: list[dict[str, Any]], part_segs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge consecutive segments of the same speaker into turns, ordered in time."""
    timeline = sorted(
        [{"role": "exp", **s} for s in exp_segs] + [{"role": "part", **s} for s in part_segs],
        key=lambda x: (x["start"], x["end"]),
    )
    turns: list[dict[str, Any]] = []
    for seg in timeline:
        if turns and turns[-1]["role"] == seg["role"]:
            turns[-1]["end"] = max(turns[-1]["end"], seg["end"])
            turns[-1]["text"] += " " + seg["text"]
        else:
            turns.append(dict(seg))
    return turns


def extract_qa_pairs(interviews: list[dict[str, Any]], study: dict[str, Any]) -> pd.DataFrame:
    """One row per experimenter question followed by a participant answer.

    Columns: interview metadata, question type/topic/text, latency (answer start - question
    end), answer type,
    answer length, hesitation and uncertainty flags, phase (if the study defines phase markers)
    and relative position.
    """
    topics = {k: re.compile(v, re.IGNORECASE) for k, v in (study.get("topics") or {}).items()}
    phase_re = (
        re.compile(study["phase_pattern"], re.IGNORECASE) if study.get("phase_pattern") else None
    )
    a = study.get("analysis", {})
    rt_min, rt_max, glitch_min = (
        a.get("rt_min", 0.05),
        a.get("rt_max", 15.0),
        a.get("glitch_min", -3.0),
    )

    rows = []
    for iv in interviews:
        turns = build_turns(iv["exp_segs"], iv["part_segs"])
        t0, t1 = turns[0]["start"], turns[-1]["end"]
        phase = 0
        meta = {k: iv[k] for k in ("participant", "session", "condition", "interview_id")}
        for i, turn in enumerate(turns[:-1]):
            if turn["role"] != "exp":
                continue
            if phase_re:
                for m in phase_re.finditer(turn["text"]):
                    phase = _PHASE_WORDS.get(next((g for g in m.groups() if g), "").lower(), phase)
            answer = turns[i + 1]
            if answer["role"] != "part":
                continue
            is_q, qtype, qtext = classify_question(turn["text"])
            if not is_q:
                continue
            text = answer["text"]
            position = (turn["end"] - t0) / max(t1 - t0, 1)
            rows.append(
                {
                    **meta,
                    "phase": phase,
                    "position": position,
                    "third": str(int(min(2, position * 3)) + 1),
                    "qtype": qtype,
                    "topic": question_topic(qtext, topics),
                    "q_text": qtext,
                    "q_words": len(qtext.split()),
                    "exp_turn_words": len(turn["text"].split()),
                    "latency": answer["start"] - turn["end"],
                    "a_text": text,
                    "a_words": len(text.split()),
                    "atype": answer_type(text),
                    "hesitation": float(bool(HESITATION_RE.search(text))),
                    "uncertainty": float(bool(UNCERTAINTY_RE.search(text))),
                }
            )
    df = pd.DataFrame(rows)
    df["glitch"] = (df["latency"] < glitch_min) | (df["latency"] > 60)
    df["valid_rt"] = df["latency"].between(rt_min, rt_max) & (df["atype"] != "backchannel")
    df["log_rt"] = np.where(df["valid_rt"], np.log(df["latency"].clip(lower=rt_min)), np.nan)
    df["log_words"] = np.log(df["a_words"].clip(lower=1))
    df["direct_yes_no"] = df["atype"].isin(["yes", "no"]).astype(float)
    return df


def all_transitions(interviews: list[dict[str, Any]]) -> pd.DataFrame:
    """Latency of every experimenter -> participant transition, for quality checks."""
    rows = []
    for iv in interviews:
        turns = build_turns(iv["exp_segs"], iv["part_segs"])
        for turn, nxt in zip(turns[:-1], turns[1:], strict=True):
            if turn["role"] == "exp" and nxt["role"] == "part":
                rows.append(
                    {
                        "interview_id": iv["interview_id"],
                        "participant": iv["participant"],
                        "session": iv["session"],
                        "condition": iv["condition"],
                        "latency": nxt["start"] - turn["end"],
                    }
                )
    return pd.DataFrame(rows)
