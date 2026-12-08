"""Question type, answer type and response latency for the Q/A pairs of preprocessing/qa_pairs.py.

`annotate_qa_pairs(build_qa_pairs(...), study)` adds one column per feature. Latency is the
answer start minus `question_end` (end of the interviewer's last turn). Many latencies are ~0 s
because diarization snaps turn boundaries together, so `valid_rt` keeps latencies between
analysis.rt_min and analysis.rt_max (study config) and drops backchannel answers.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from .linguistic import (
    HESITATION_RE,
    UNCERTAINTY_RE,
    answer_type,
    classify_question,
    question_topic,
)

_PHASE_WORDS = {"one": 1, "1": 1, "first": 1, "two": 2, "2": 2, "second": 2}
_PHASE_WORDS |= {"three": 3, "3": 3, "third": 3}


def _phases(questions: pd.Series, phase_re: re.Pattern | None) -> list[int]:
    """Meditation phase announced by the interviewer so far (0 = none yet), in pair order."""
    phase, out = 0, []
    for text in questions:
        if phase_re is not None:
            for m in phase_re.finditer(text):
                word = next((g for g in m.groups() if g), "").lower()
                phase = _PHASE_WORDS.get(word, phase)
        out.append(phase)
    return out


def annotate_qa_pairs(pairs: pd.DataFrame, study: dict[str, Any]) -> pd.DataFrame:
    """Add question/answer features and latency to the output of build_qa_pairs."""
    topics = {k: re.compile(v, re.IGNORECASE) for k, v in (study.get("topics") or {}).items()}
    pattern = study.get("phase_pattern")
    phase_re = re.compile(pattern, re.IGNORECASE) if pattern else None
    a = study.get("analysis") or {}
    rt_min, rt_max = a.get("rt_min", 0.05), a.get("rt_max", 15.0)
    glitch_min = a.get("glitch_min", -3.0)

    df = pairs.sort_values(["interview_id", "index"]).reset_index(drop=True)
    q = df["question"].map(classify_question)
    df["is_question"] = q.str[0].astype(bool)
    df["qtype"] = q.str[1]
    df["q_text"] = q.str[2]
    df["q_words"] = df["q_text"].str.split().str.len()
    df["exp_turn_words"] = df["question"].str.split().str.len()  # everything the interviewer said
    df["topic"] = df["q_text"].map(lambda t: question_topic(t, topics))
    df["phase"] = df.groupby("interview_id")["question"].transform(lambda s: _phases(s, phase_re))
    n = df.groupby("interview_id")["index"].transform("max").clip(lower=1)
    df["position"] = df["index"] / n
    df["third"] = (np.minimum(2, df["position"] * 3).astype(int) + 1).astype(str)

    df["latency"] = df["start"] - df["question_end"]
    df["a_words"] = df["answer"].str.split().str.len()
    df["atype"] = df["answer"].map(answer_type)
    df["hesitation"] = df["answer"].map(lambda t: float(bool(HESITATION_RE.search(t))))
    df["uncertainty"] = df["answer"].map(lambda t: float(bool(UNCERTAINTY_RE.search(t))))
    df["glitch"] = (df["latency"] < glitch_min) | (df["latency"] > 60)
    df["valid_rt"] = df["latency"].between(rt_min, rt_max) & (df["atype"] != "backchannel")
    df["log_rt"] = np.where(df["valid_rt"], np.log(df["latency"].clip(lower=rt_min)), np.nan)
    df["log_words"] = np.log(df["a_words"].clip(lower=1))
    df["direct_yes_no"] = df["atype"].isin(["yes", "no"]).astype(float)
    return df
