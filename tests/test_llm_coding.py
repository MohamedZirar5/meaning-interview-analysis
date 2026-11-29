"""Tests for the LLM coding pipeline, on an invented interview (no real data, no Ollama)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from interview_analysis.config import load_llm_config, load_study
from interview_analysis.llm_coding.client import ChatResult
from interview_analysis.llm_coding.io import read_jsonl
from interview_analysis.llm_coding.prompts import (
    dimension_names,
    redact,
    scoring_system_prompt,
    scoring_user_prompt,
)
from interview_analysis.llm_coding.quotes import check_quote
from interview_analysis.llm_coding.schema import (
    build_answer_model,
    consistency_warnings,
    ollama_schema,
)
from interview_analysis.llm_coding.score import score_answers
from interview_analysis.llm_coding.summarize import load_summaries, summarize_interviews
from interview_analysis.preprocessing.qa_pairs import build_qa_pairs
from interview_analysis.preprocessing.transcripts import load_interviews, parse_filename

STUDY = load_study("sync_async")
LLM = load_llm_config()

# invented interview, same JSON shape as the real files.
# SPEAKER_00 is the INTERVIEWER here, to check roles are detected and not assumed.
FAKE = {
    "SPEAKER_00": [
        (0.0, "Subject number ninety nine, first condition."),
        (2.0, "Okay, let's start. How was the sync phase for you?"),
        (10.0, "Mm-hmm."),  # backchannel in the middle of the answer
        (20.0, "Did it ever feel like you were outside of it?"),
        (25.0, "And the water?"),
    ],
    "SPEAKER_01": [
        (5.0, "It was calm, I liked the lake a lot."),
        (12.0, "And I felt really light, like drifting."),
        (22.0, "Yes, a bit, for a few seconds. It was strange but nice."),
        (27.0, "Yeah."),
    ],
    "UNKNOWN": [(15.0, "something")],
}


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data" / "VM99"
    d.mkdir(parents=True)
    for spk, segs in FAKE.items():
        content = {
            "filename": "VM99-1-Sync.WAV",
            "speaker": spk,
            "language": "en",
            "segments": [
                {"start": s, "end": s + 1.5, "previous_other": "", "text": t} for s, t in segs
            ],
            "text": " ".join(t for _, t in segs),
        }
        (d / f"VM99-1-Sync.WAV.{spk}.transcription.json").write_text(json.dumps(content))
    (d / "._VM99-1-Sync.WAV.SPEAKER_00.transcription.json").write_bytes(b"\x00\x05junk")
    return tmp_path / "data"


@pytest.fixture
def pairs(data_dir):
    interviews = load_interviews(STUDY, data_dir)
    return [p for iv in interviews for p in build_qa_pairs(iv, STUDY)]


class FakeChat:
    model = "fake-model"

    def __init__(self):
        self.calls = []

    def model_digest(self):
        return "sha256:fake"

    def __call__(self, messages, *, format=None, options=None):
        self.calls.append({"messages": messages, "format": format, "options": options})
        if format is None:  # summary
            return ChatResult("The participant describes a calm lake.", 100, 10, 0.1)
        user = messages[-1]["content"]
        codes = {d: {"quote": "", "rationale": "not mentioned", "status": "absent", "score": 0}
                 for d in dimension_names(STUDY)}
        if "Participant: Yes, a bit" in user:
            codes["bodily_dissolution"] = {"quote": "Yes, a bit, for a few seconds",
                                           "rationale": "confirms the question",
                                           "status": "lived", "score": 2}
        return ChatResult(json.dumps(codes), 500, 50, 0.1)


# ---------------------------------------------------------------- preprocessing


@pytest.mark.parametrize("name, expected", [
    ("VM05-1-Sync.WAV.SPEAKER_00.transcription.json", ("VM05", "1", "Sync", None, "SPEAKER_00")),
    ("VM12-2-Async_2.WAV.SPEAKER_02.transcription.json", ("VM12", "2", "Async", "2", "SPEAKER_02")),
    ("VM12-1-Sync-2.WAV.UNKNOWN.transcription.json", ("VM12", "1", "Sync", "2", "UNKNOWN")),
    ("VM07-2-Async.wav.SPEAKER_01.transcription.json", ("VM07", "2", "Async", None, "SPEAKER_01")),
    ("._VM05-1-Sync.WAV.SPEAKER_00.transcription.json", None),
])
def test_parse_filename(name, expected):
    m = parse_filename(name, STUDY["files"]["filename_pattern"])
    if expected is None:
        assert m is None
    else:
        keys = ("participant", "order", "condition", "part", "speaker")
        assert tuple(m[k] for k in keys) == expected


def test_roles_and_pairs(data_dir, pairs):
    (iv,) = load_interviews(STUDY, data_dir)
    assert iv.interview_id == "VM99-1-sync" and iv.order == 1 and iv.condition == "sync"
    assert iv.roles[1] == {"participant_label": "SPEAKER_01", "method": "auto"}

    assert len(pairs) == 3
    # whole interviewer turn is the question; the backchannel did not split the answer
    assert pairs[0]["question"].endswith("How was the sync phase for you?")
    assert pairs[0]["answer"] == "It was calm, I liked the lake a lot. And I felt really light, like drifting."
    assert pairs[1]["question"] == "Did it ever feel like you were outside of it?"
    assert not pairs[1]["is_filler"]  # "Yes, a bit..." is short but NOT a filler
    assert pairs[2]["is_filler"]
    assert "something" not in " ".join(p["question"] + p["answer"] for p in pairs)  # UNKNOWN dropped


# ---------------------------------------------------------------- prompts / blinding


def test_redact():
    text = "Subject number ninety nine, first condition. The Sync one, not asynchronous."
    out = redact(text, STUDY)
    assert "sync" not in out.lower() and "ninety" not in out and "first condition" not in out


def test_prompts_are_blind_and_contain_protocol(pairs):
    system = scoring_system_prompt(STUDY, LLM)
    for d in dimension_names(STUDY):
        assert f"### {d}" in system
    assert "Did it ever feel like you were outside of it?" in system  # anchor example
    user = scoring_user_prompt(pairs[0], [], "summary", STUDY)
    assert "sync" not in user.lower() and "VM99" not in user


# ---------------------------------------------------------------- schema / checks


def test_schema():
    model = build_answer_model(["floating", "calm"])
    assert "$ref" not in json.dumps(ollama_schema(model))
    ok = {"quote": "", "rationale": "x", "status": "absent", "score": 0}
    model.model_validate({"floating": ok, "calm": ok})
    with pytest.raises(ValidationError):
        model.model_validate({"floating": {**ok, "score": 5}, "calm": ok})
    with pytest.raises(ValidationError):
        model.model_validate({"floating": {**ok, "status": "maybe"}, "calm": ok})
    with pytest.raises(ValidationError):
        model.model_validate({"floating": ok})  # every dimension is required


def test_consistency_warnings():
    assert consistency_warnings("f", {"quote": "", "rationale": "", "status": "absent", "score": 0}) == []
    assert consistency_warnings("f", {"quote": "x", "rationale": "", "status": "denied", "score": 2})
    assert consistency_warnings("f", {"quote": "", "rationale": "", "status": "lived", "score": 3})


def test_check_quote():
    answer = "Yes, a bit, for a few seconds. It was strange but nice."
    assert check_quote("a bit, for a few seconds", answer) == "exact"
    assert check_quote("Yes a bit for a few second", answer) == "fuzzy"
    assert check_quote("I was floating above my body", answer) == "not_found"
    assert check_quote("", answer) == "empty"


# ---------------------------------------------------------------- end to end


def test_pipeline_end_to_end(tmp_path, pairs):
    chat = FakeChat()
    summaries_path, scores_path = tmp_path / "summaries.jsonl", tmp_path / "scores.jsonl"

    # scoring needs summaries first
    with pytest.raises(RuntimeError):
        score_answers(pairs, STUDY, LLM, chat, scores_path, summaries={}, log=lambda _: None)

    assert summarize_interviews(pairs, STUDY, LLM, chat, summaries_path, log=lambda _: None) == 1
    assert "sync" not in chat.calls[0]["messages"][1]["content"].lower()  # summary input is blind
    summaries = load_summaries(summaries_path, chat.model)

    n = score_answers(pairs, STUDY, LLM, chat, scores_path, summaries, log=lambda _: None)
    assert n == 2  # the filler answer is skipped
    rows = read_jsonl(scores_path)
    assert [r["answer_id"] for r in rows] == ["VM99-1-sync#000", "VM99-1-sync#001"]
    r = rows[1]
    assert r["codes"]["bodily_dissolution"]["score"] == 2
    assert r["quote_match"]["bodily_dissolution"] == "exact"
    assert r["warnings"] == [] and r["error"] is None
    assert r["model_digest"] == "sha256:fake" and "condition" not in r
    assert chat.calls[-1]["options"]["num_ctx"] == LLM["scoring"]["num_ctx"]

    # resume: nothing left to do
    assert score_answers(pairs, STUDY, LLM, chat, scores_path, summaries, log=lambda _: None) == 0
    # stability run: other seed and temperature
    assert score_answers(pairs, STUDY, LLM, chat, scores_path, summaries, run=1,
                         log=lambda _: None) == 2
    opts = chat.calls[-1]["options"]
    assert opts["seed"] == LLM["seed"] + 1 and opts["temperature"] == LLM["stability"]["temperature"]


def test_review_two_models(tmp_path, pairs):
    from interview_analysis.llm_coding.review import collect, review_html, stats_text

    class OtherChat(FakeChat):
        model = "other-model"

        def __call__(self, messages, *, format=None, options=None):
            res = super().__call__(messages, format=format, options=options)
            if format is not None and "CODE:\nParticipant: It was calm" in messages[-1]["content"]:
                codes = json.loads(res.content)
                codes["calm"] = {"quote": "It was calm", "rationale": "calm",
                                 "status": "lived", "score": 2}
                res.content = json.dumps(codes)
            return res

    scores = tmp_path / "scores.jsonl"
    summaries = {"VM99-1-sync": "s"}
    for chat in (FakeChat(), OtherChat()):
        score_answers(pairs, STUDY, LLM, chat, scores, summaries, log=lambda _: None)

    variants, rows = collect(read_jsonl(scores), {p["answer_id"] for p in pairs})
    assert [v[0] for v in variants] == ["fake-model", "other-model"]
    dims = dimension_names(STUDY)
    stats = stats_text(variants, rows, dims)
    assert "calm: 1/2 same score" in stats and "floating: 2/2 same score" in stats
    page = review_html("VM99-1-sync", pairs, [], variants, rows, dims)
    assert "Did it ever feel like you were outside of it?" in page
    assert page.count('class="disagree"') == 1  # only calm on the first answer
    assert "filler, not scored" in page


def test_invalid_model_output_is_kept_as_error(tmp_path, pairs):
    class BrokenChat(FakeChat):
        def __call__(self, messages, *, format=None, options=None):
            return ChatResult('{"floating": "oops"}', 10, 5, 0.1)

    score_answers(pairs, STUDY, LLM, BrokenChat(), tmp_path / "s.jsonl", {"VM99-1-sync": "s"},
                  limit=1, log=lambda _: None)
    (row,) = read_jsonl(tmp_path / "s.jsonl")
    assert row["codes"] is None and row["error"]
