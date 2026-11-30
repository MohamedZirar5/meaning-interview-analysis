import json

import pandas as pd

from interview_analysis.preprocessing.turns import build_turns, load_segments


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
