"""Pair each participant answer with the interviewer question(s) before it.

Works on the turns table from preprocessing/turns.py, after add_metadata, add_roles and
clean_turns. The "question" is everything the interviewer said since the participant's
previous answer, not only the last sentence (`previous_other` in the raw files often misses
the actual question). Filler answers ("yeah", "mm-hmm") are kept, flagged with `is_filler`,
so they still show up as context but can be skipped when scoring. A "yes" right after a
real question is not a filler though: "Did you feel like floating?" "Yes." is a confirmation
and has to be scored. `question_end` is the end time of the last interviewer turn before the
answer (NaN if it was in another recording), used for response latency (features/qa_features.py).

Shared with Mohamed's per-question analysis (idea 3).
"""

import pandas as pd

from interview_analysis.preprocessing.turns import PARTICIPANT, is_filler

PAIR_COLUMNS = ["answer_id", "interview_id", "participant", "order", "condition", "recording",
                "index", "question", "answer", "start", "end", "is_filler", "question_end"]


def asks_something(question):
    """True if the interviewer's turn ends with a question (relies on the transcript's "?")."""
    return question.strip().endswith("?")


def build_qa_pairs(turns, fillers=()):
    """One row per participant answer, numbered inside each interview."""
    turns = turns[turns["role"].notna()]
    # parts of a split recording one after the other, the shorter name first
    # (VM19-2-Sync.WAV before VM19-2-Sync_2.WAV)
    turns = turns.assign(name_length=turns["recording"].str.len())
    turns = turns.sort_values(["interview", "name_length", "recording", "turn"])

    pairs = []
    for interview, interview_turns in turns.groupby("interview", sort=True):
        question = []
        question_end, question_recording = float("nan"), None
        index = 0
        for turn in interview_turns.itertuples():
            if turn.role != PARTICIPANT:
                question.append(turn.text)
                question_end, question_recording = turn.end, turn.recording
                continue
            question_text = " ".join(question)
            pairs.append({
                "answer_id": f"{interview}#{index:03d}",
                "interview_id": interview,
                "participant": turn.participant,
                "order": getattr(turn, "order", None), # None for studies with one interview per participant
                "condition": getattr(turn, "condition", None),
                "recording": turn.recording,
                "index": index,
                "question": question_text,
                "answer": turn.text,
                "start": turn.start,
                "end": turn.end,
                "is_filler": is_filler(turn.text, fillers) and not asks_something(question_text),
                "question_end": (
                    question_end if question_recording == turn.recording else float("nan")
                ),
            })
            question = []
            question_end, question_recording = float("nan"), None
            index += 1
    return pd.DataFrame(pairs, columns=PAIR_COLUMNS)
