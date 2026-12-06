import pandas as pd

from interview_analysis.config import load_study
from interview_analysis.features.qa_features import annotate_qa_pairs
from interview_analysis.preprocessing.qa_pairs import build_qa_pairs
from interview_analysis.preprocessing.turns import add_metadata, add_roles, build_turns, clean_turns

STUDY = load_study("sync_async")


def seg(rec, spk, start, end, text):
    return {
        "recording": rec,
        "speaker": spk,
        "start": start,
        "end": end,
        "text": text,
        "previous_other": "",
    }


def pairs_from(segments):
    turns = add_roles(add_metadata(build_turns(pd.DataFrame(segments)), STUDY), STUDY)
    return build_qa_pairs(clean_turns(turns, STUDY["fillers"]), STUDY["fillers"])


def test_question_end_and_latency():
    pairs = pairs_from(
        [
            seg("VM01-1-Sync.WAV", "A", 0.0, 2.0, "Okay. Did you feel like floating?"),
            seg("VM01-1-Sync.WAV", "B", 2.8, 4.0, "Yes, a bit."),
            seg("VM01-1-Sync.WAV", "A", 4.5, 6.0, "How did your body feel?"),
            seg("VM01-1-Sync.WAV", "B", 7.5, 9.0, "Light, like I was drifting slowly."),
        ]
    )
    assert list(pairs["question_end"]) == [2.0, 6.0]
    qa = annotate_qa_pairs(pairs, STUDY)
    assert qa["latency"].round(2).tolist() == [0.8, 1.5]
    assert qa["qtype"].tolist() == ["closed", "open"]
    assert qa["atype"].tolist()[0] == "yes"
    assert qa["valid_rt"].all()


def test_no_latency_across_the_halves_of_a_split_recording():
    pairs = pairs_from(
        [
            seg("VM02-2-Async.WAV", "A", 0.0, 2.0, "How was it?"),
            seg("VM02-2-Async.WAV", "B", 2.5, 4.0, "Nice."),
            seg("VM02-2-Async.WAV", "A", 4.5, 5.0, "And the lake?"),
            seg("VM02-2-Async_2.WAV", "B", 0.3, 2.0, "The lake was calm, very calm."),
            seg("VM02-2-Async_2.WAV", "A", 2.5, 3.0, "Did you float?"),
        ]
    )
    assert pairs["question_end"].isna().tolist() == [False, True]
