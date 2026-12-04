import json

import pandas as pd
import pytest

from interview_analysis.config import load_study
from interview_analysis.preprocessing.turns import (
    add_metadata,
    add_roles,
    build_turns,
    clean_turns,
    is_filler,
    load_segments,
)

STUDY = load_study("sync_async")


def seg(rec, spk, start, text, prev=""):
    return {"recording": rec, "speaker": spk, "start": start, "end": start + 1,
            "text": text, "previous_other": prev}


def test_merges_consecutive_segments_and_uses_full_previous_turn():
    segments = pd.DataFrame([
        seg("r1", "A", 0, "Okay, first phase."),
        seg("r1", "A", 1, "How did you find it?"),
        seg("r1", "B", 2, "It was nice.", prev="How did you find it?"),
        seg("r1", "B", 3, "I felt calm.", prev="How did you find it?"),
        seg("r1", "A", 4, "Good.", prev="I felt calm."),
    ])
    turns = build_turns(segments)

    assert list(turns["speaker"]) == ["A", "B", "A"]
    assert turns.loc[1, "text"] == "It was nice. I felt calm."
    assert turns.loc[1, "previous_turn"] == "Okay, first phase. How did you find it?"
    assert turns.loc[1, "n_segments"] == 2
    assert list(turns["n_question_segments"]) == [1, 0, 0]
    assert turns.loc[0, "previous_turn"] == ""


def test_unknown_does_not_split_a_turn():
    segments = pd.DataFrame([
        seg("r1", "A", 0, "Question?"),
        seg("r1", "B", 1, "First part"),
        seg("r1", "UNKNOWN", 2, "Yeah."),
        seg("r1", "B", 3, "second part."),
    ])
    turns = build_turns(segments, skip_speakers=["UNKNOWN"])
    assert len(turns) == 2
    assert turns.loc[1, "text"] == "First part second part."


def test_context_does_not_leak_between_recordings():
    segments = pd.DataFrame([
        seg("r1", "A", 0, "End of r1."),
        seg("r2", "A", 0, "Start of r2."),
    ])
    turns = build_turns(segments)
    assert len(turns) == 2
    assert turns.loc[1, "previous_turn"] == ""
    assert list(turns["turn"]) == [0, 0]


def test_load_segments_reads_files_and_skips_hidden(tmp_path):
    d = {"filename": "rec.WAV", "speaker": "SPEAKER_00", "language": "en", "text": "",
         "segments": [{"start": 0.0, "end": 1.0, "previous_other": "", "text": " Hi. "}]}
    (tmp_path / "rec.WAV.SPEAKER_00.transcription.json").write_text(json.dumps(d))
    (tmp_path / "._rec.WAV.SPEAKER_00.transcription.json").write_bytes(b"\x00\x05junk")

    segments = load_segments(tmp_path)
    assert len(segments) == 1
    assert segments.loc[0, "text"] == "Hi."


def test_is_filler():
    assert is_filler("Yeah. Okay.", STUDY["fillers"])
    assert is_filler("Mm-hmm", STUDY["fillers"])
    assert not is_filler("Yes, a bit, for a few seconds.", STUDY["fillers"])


# ---------------------------------------------------------------- metadata


def test_add_metadata_reads_the_recording_name():
    names = ["VM05-1-Sync.WAV", "VM05-2-Async.wav", "VM19-2-Sync.WAV", "VM19-2-Sync_2.WAV",
             "VM33-1-Sync-2.WAV"]
    turns = add_metadata(pd.DataFrame({"recording": names}), STUDY)

    assert list(turns["participant"]) == ["05", "05", "19", "19", "33"]
    assert list(turns["order"]) == [1, 2, 2, 2, 1]
    assert list(turns["condition"]) == ["sync", "async", "sync", "sync", "sync"]
    # the two halves of a split recording are one interview
    assert list(turns["interview"][2:]) == ["VM19-2-Sync", "VM19-2-Sync", "VM33-1-Sync"]


def test_add_metadata_fails_on_names_it_cannot_read():
    with pytest.raises(ValueError, match="filename_pattern"):
        add_metadata(pd.DataFrame({"recording": ["notes.WAV"]}), STUDY)
    with pytest.raises(ValueError, match="condition_labels"):
        add_metadata(pd.DataFrame({"recording": ["VM05-1-Mixed.WAV"]}), STUDY)


# ---------------------------------------------------------------- roles


def roles_of(turns):
    first = turns.drop_duplicates(["recording", "speaker"])
    return dict(zip(zip(first["recording"], first["speaker"]), first["role"]))


def test_interviewer_is_the_speaker_who_asks_most_often():
    # B asks more questions in total (3 vs 2) but A asks in a bigger share of its segments
    segments = pd.DataFrame([
        seg("r1", "A", 0, "How was it?"),
        seg("r1", "B", 1, "You mean the first one?"),
        seg("r1", "B", 2, "It was nice, I felt calm."),
        seg("r1", "B", 3, "Is that what you wanted?"),
        seg("r1", "A", 4, "And the second?"),
        seg("r1", "B", 5, "The second one?"),
        seg("r1", "B", 6, "Shorter, more visual."),
        seg("r1", "B", 7, "I liked it less."),
    ])
    roles = roles_of(add_roles(build_turns(segments), STUDY))
    assert roles == {("r1", "A"): "interviewer", ("r1", "B"): "participant"}


def test_single_and_extra_speakers_get_no_role():
    segments = pd.DataFrame([
        seg("r1", "A", 0, "Only one person here?"),
        seg("r1", "A", 1, "Yes."),
        seg("r2", "A", 0, "How was it?"),
        seg("r2", "B", 1, "Really nice, I was floating."),
        seg("r2", "C", 2, "Mm."),
    ])
    roles = roles_of(add_roles(build_turns(segments), STUDY))
    assert pd.isna(roles[("r1", "A")])
    assert roles[("r2", "A")] == "interviewer"
    assert roles[("r2", "B")] == "participant"
    assert pd.isna(roles[("r2", "C")])


def test_participant_override():
    segments = pd.DataFrame([
        seg("r1", "A", 0, "How was it?"),
        seg("r1", "B", 1, "Nice, really nice."),
    ])
    config = {"speakers": {"participant_overrides": {"r1": "A"}}}
    roles = roles_of(add_roles(build_turns(segments), config))
    assert roles == {("r1", "A"): "participant", ("r1", "B"): "interviewer"}


# ---------------------------------------------------------------- cleaning


def test_clean_turns():
    segments = pd.DataFrame([
        seg("r1", "A", 0, "How did you find it?"),
        seg("r1", "B", 1, "It was nice."),
        seg("r1", "A", 2, "Mm-hmm."), # backchannel inside the answer
        seg("r1", "B", 3, "I felt calm."),
        seg("r1", "A", 4, "Did you feel like floating?"),
        seg("r1", "B", 5, "Yeah."), # answer to a yes/no question, kept
        seg("r1", "A", 6, "Okay. And the water?"),
        seg("r1", "C", 7, "Hmm."), # extra speaker, dropped
        seg("r1", "A", 8, "Was it cold?"),
        seg("r1", "B", 9, "A bit cold, yes."),
    ])
    turns = clean_turns(add_roles(build_turns(segments), STUDY), STUDY["fillers"])

    assert list(turns["speaker"]) == ["A", "B", "A", "B", "A", "B"]
    assert list(turns["turn"]) == [0, 1, 2, 3, 4, 5]
    assert turns.loc[1, "text"] == "It was nice. I felt calm."
    assert turns.loc[1, "n_segments"] == 2
    assert turns.loc[3, "text"] == "Yeah."
    assert turns.loc[4, "text"] == "Okay. And the water? Was it cold?"
    assert turns.loc[5, "previous_turn"] == "Okay. And the water? Was it cold?"
