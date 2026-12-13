"""Tests for the LLM coding pipeline, on an invented interview (no real data, no Ollama)."""

from __future__ import annotations

import json
import re

import pandas as pd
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
from interview_analysis.preprocessing.turns import (
    INTERVIEWER,
    PARTICIPANT,
    add_metadata,
    add_roles,
    build_turns,
    clean_turns,
    load_segments,
)

STUDY = load_study("sync_async")
LLM = load_llm_config()


def make_pairs(segments):
    """Same steps as `prepare`."""
    fillers = STUDY["fillers"]
    turns = build_turns(segments, skip_speakers=[STUDY["speakers"]["unknown_label"]])
    turns = add_roles(add_metadata(turns, STUDY), STUDY)
    return build_qa_pairs(clean_turns(turns, fillers), fillers)

# invented interview, same JSON shape as the real files.
# SPEAKER_00 is the INTERVIEWER here, to check roles are detected and not assumed.
FAKE = {
    "SPEAKER_00": [
        (0.0, "Subject number ninety nine, first condition."),
        (2.0, "Okay, let's start. How was the sync phase for you?"),
        (10.0, "Mm-hmm."),  # backchannel in the middle of the answer
        (20.0, "Did it ever feel like you were outside of it?"),
        (25.0, "Okay, thank you."),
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
    return make_pairs(load_segments(data_dir)).to_dict("records")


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
            codes["sensation_of_body_disconnection"] = {"quote": "Yes, a bit, for a few seconds",
                                                        "rationale": "confirms the question",
                                                        "status": "lived", "score": 2}
        return ChatResult(json.dumps(codes), 500, 50, 0.1)


# ---------------------------------------------------------------- preprocessing


def test_roles_and_pairs(pairs):
    assert len(pairs) == 3
    assert pairs[0]["interview_id"] == "VM99-1-Sync"
    assert pairs[0]["order"] == 1
    assert pairs[0]["condition"] == "sync"
    # SPEAKER_00 is the interviewer here: the answers are SPEAKER_01's
    participant_text = " ".join(t for _, t in FAKE["SPEAKER_01"])
    assert all(pair["answer"] in participant_text for pair in pairs)
    # whole interviewer turn is the question; the backchannel did not split the answer
    assert pairs[0]["question"].endswith("How was the sync phase for you?")
    assert pairs[0]["answer"] == "It was calm, I liked the lake a lot. And I felt really light, like drifting."
    assert pairs[1]["question"] == "Did it ever feel like you were outside of it?"
    assert not pairs[1]["is_filler"]  # "Yes, a bit..." is short but NOT a filler
    assert pairs[2]["is_filler"]  # "Yeah." after "Okay, thank you."
    assert "something" not in " ".join(p["question"] + p["answer"] for p in pairs)  # UNKNOWN dropped


def test_yes_after_a_question_is_not_a_filler():
    turns = pd.DataFrame([
        ("interviewer", "Did you feel like floating?"), ("participant", "Yes."),
        ("interviewer", "Okay."), ("participant", "Yeah."),
        ("interviewer", "And the water? Hmm, okay."), ("participant", "Mm-hmm."),
    ], columns=["role", "text"]).assign(
        recording="VM99-1-Sync.WAV", interview="VM99-1-Sync", participant="VM99", order=1,
        condition="sync", start=0.0, end=1.0, turn=range(6))
    turns["role"] = turns["role"].map({"interviewer": INTERVIEWER, "participant": PARTICIPANT})
    pairs = build_qa_pairs(turns, STUDY["fillers"])
    assert pairs["is_filler"].tolist() == [False, True, True]


def test_pairs_follow_the_parts_of_a_split_recording():
    # part 2 is listed first on purpose
    rows = [
        ("VM19-2-Sync_2.WAV", "SPEAKER_00", 0.0, "And after that?"),
        ("VM19-2-Sync_2.WAV", "SPEAKER_01", 1.0, "It got calmer."),
        ("VM19-2-Sync.WAV", "SPEAKER_00", 0.0, "How was it?"),
        ("VM19-2-Sync.WAV", "SPEAKER_01", 1.0, "Strange at first."),
    ]
    segments = pd.DataFrame([
        {"recording": rec, "speaker": spk, "start": t, "end": t + 1, "text": text,
         "previous_other": ""}
        for rec, spk, t, text in rows
    ])
    pairs = make_pairs(segments)
    assert list(pairs["answer_id"]) == ["VM19-2-Sync#000", "VM19-2-Sync#001"]
    assert list(pairs["answer"]) == ["Strange at first.", "It got calmer."]
    assert list(pairs["question"]) == ["How was it?", "And after that?"]


# ---------------------------------------------------------------- prompts / blinding


def test_redact():
    text = "Subject number ninety nine, first condition. The Sync one, not asynchronous."
    out = redact(text, STUDY)
    assert "sync" not in out.lower()
    assert "ninety" not in out
    assert "first condition" not in out


def test_prompts_are_blind_and_contain_protocol(pairs):
    system = scoring_system_prompt(STUDY, LLM)
    for d in dimension_names(STUDY):
        assert f"### {d}" in system
    assert "Did it ever feel like you were outside of it?" in system  # anchor example
    user = scoring_user_prompt(pairs[0], [], "summary", STUDY)
    assert "sync" not in user.lower()
    assert "VM99" not in user
    # context left out on purpose is not the same as the start of the interview
    assert "start of the interview" in user
    no_ctx = scoring_user_prompt(pairs[1], None, None, STUDY)
    assert "start of the interview" not in no_ctx
    assert no_ctx.count("(not given)") == 2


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

    # with the summary in the context, scoring needs summaries first
    from interview_analysis.config import with_experiment
    with pytest.raises(RuntimeError):
        score_answers(pairs, STUDY, with_experiment(LLM, "with_context"), chat, scores_path,
                      summaries={}, log=lambda _: None)

    assert summarize_interviews(pairs, STUDY, LLM, chat, summaries_path, log=lambda _: None) == 1
    assert "sync" not in chat.calls[0]["messages"][1]["content"].lower()  # summary input is blind
    summaries = load_summaries(summaries_path, chat.model)

    n = score_answers(pairs, STUDY, LLM, chat, scores_path, summaries, log=lambda _: None)
    assert n == 2  # the filler answer is skipped
    rows = read_jsonl(scores_path)
    assert [r["answer_id"] for r in rows] == ["VM99-1-Sync#000", "VM99-1-Sync#001"]
    r = rows[1]
    assert r["codes"]["sensation_of_body_disconnection"]["score"] == 2
    assert r["quote_match"]["sensation_of_body_disconnection"] == "exact"
    assert r["warnings"] == []
    assert r["error"] is None
    assert r["model_digest"] == "sha256:fake"
    assert "condition" not in r
    assert chat.calls[-1]["options"]["num_ctx"] == LLM["scoring"]["num_ctx"]

    # resume: nothing left to do
    assert score_answers(pairs, STUDY, LLM, chat, scores_path, summaries, log=lambda _: None) == 0
    # stability run: other seed and temperature
    assert score_answers(pairs, STUDY, LLM, chat, scores_path, summaries, run=1,
                         log=lambda _: None) == 2
    opts = chat.calls[-1]["options"]
    assert opts["seed"] == LLM["seed"] + 1
    assert opts["temperature"] == LLM["stability"]["temperature"]


def test_review_two_models(tmp_path, pairs):
    from interview_analysis.llm_coding.review import collect, review_html, stats_text

    class OtherChat(FakeChat):
        model = "other-model"

        def __call__(self, messages, *, format=None, options=None):
            res = super().__call__(messages, format=format, options=options)
            if format is not None and "CODE:\nParticipant: It was calm" in messages[-1]["content"]:
                codes = json.loads(res.content)
                codes["increased_relaxation"] = {"quote": "It was calm", "rationale": "calm",
                                                 "status": "lived", "score": 2}
                res.content = json.dumps(codes)
            return res

    scores = tmp_path / "scores.jsonl"
    summaries = {"VM99-1-Sync": "s"}
    for chat in (FakeChat(), OtherChat()):
        score_answers(pairs, STUDY, LLM, chat, scores, summaries, log=lambda _: None)

    variants, rows = collect(read_jsonl(scores), {p["answer_id"] for p in pairs})
    assert [v[0] for v in variants] == ["fake-model", "other-model"]
    # a run with an older codebook (other dimensions) has no column on the page
    assert collect(read_jsonl(scores), {p["answer_id"] for p in pairs},
                   dims=["sensation_of_floating"])[0] == variants
    assert collect(read_jsonl(scores), {p["answer_id"] for p in pairs}, dims=["calm"])[0] == []
    dims = dimension_names(STUDY)
    stats = stats_text(variants, rows, dims)
    assert "increased_relaxation: 1/2 same score" in stats
    assert "sensation_of_floating: 2/2 same score" in stats
    page = review_html("VM99-1-Sync", {"VM99-1-Sync": pairs}, [], variants, rows, dims, STUDY)
    assert "Did it ever feel like you were outside of it?" in page
    assert page.count('class="disagree') == 1  # only increased_relaxation on the first answer
    assert page.count('class="found"') == 1  # body disconnection, both models agree
    assert "filler, not scored" in page
    assert "[...] phase" in page and "<details>" in page  # redacted text, original folded
    assert 'id="dim"' in page and 'data-dim="increased_relaxation"' in page

    # a second interview nobody scored: listed in the index, cells "not scored"
    other = [{**p, "interview_id": "VM99-2-Async", "answer_id": p["answer_id"].replace("1-Sync", "2-Async")}
             for p in pairs]
    page = review_html("pilot", {"VM99-1-Sync": pairs, "VM99-2-Async": other}, [], variants,
                       rows, dims, STUDY)
    assert 'href="#VM99-2-Async"' in page and "not scored" in page


def test_review_command_uses_pilot_interviews(tmp_path, monkeypatch, pairs):
    from argparse import Namespace

    from interview_analysis.llm_coding.__main__ import cmd_review
    from interview_analysis.llm_coding.io import write_jsonl

    monkeypatch.setenv("INTERVIEW_OUTPUTS_ROOT", str(tmp_path))
    out = tmp_path / STUDY["name"]
    out.mkdir()
    write_jsonl(out / "qa_pairs.jsonl", pairs)
    score_answers(pairs, STUDY, LLM, FakeChat(), out / "llm_scores.jsonl", {"VM99-1-Sync": "s"},
                  log=lambda _: None)
    args = Namespace(interview=None, model=None, check=False)

    with pytest.raises(SystemExit, match="pilot_interviews"):
        cmd_review(args, {**STUDY, "pilot_interviews": []}, LLM)
    cmd_review(args, {**STUDY, "pilot_interviews": ["VM99-1-Sync"]}, LLM)
    assert "Did it ever feel" in (out / "review" / "pilot.html").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="VM00"):
        cmd_review(Namespace(interview=["VM00-1-Sync"], model=None, check=False), STUDY, LLM)
    with pytest.raises(SystemExit, match="check_interviews"):
        cmd_review(Namespace(interview=None, model=None, check=True),
                   {**STUDY, "check_interviews": []}, LLM)


def test_pilot_and_check_sets_do_not_overlap():
    # per participant, read from the id with the study's own filename pattern
    pattern = re.compile(STUDY["filename_pattern"])

    def participants(ids):
        return {pattern.match(i)["participant"] for i in ids}  # fails on a malformed id

    assert participants(STUDY["pilot_interviews"]).isdisjoint(participants(STUDY["check_interviews"]))


def test_interview_ids_ignore_case_but_stop_on_a_typo(pairs):
    from interview_analysis.config import match_interview_ids

    # the file names are VM05-1-Sync on one machine, VM05-1-sync on another
    assert match_interview_ids(["VM99-1-sync"], pairs) == ["VM99-1-Sync"]
    with pytest.raises(SystemExit, match="not in the data"):
        match_interview_ids(["VM98-1-Sync"], pairs)




def test_invalid_model_output_is_kept_as_error(tmp_path, pairs):
    class BrokenChat(FakeChat):
        def __call__(self, messages, *, format=None, options=None):
            return ChatResult('{"floating": "oops"}', 10, 5, 0.1)

    score_answers(pairs, STUDY, LLM, BrokenChat(), tmp_path / "s.jsonl", {"VM99-1-Sync": "s"},
                  limit=1, log=lambda _: None)
    (row,) = read_jsonl(tmp_path / "s.jsonl")
    assert row["codes"] is None
    assert row["error"]


# ---------------------------------------------------------------- prompt experiments


def test_experiments_change_only_what_they_say():
    from interview_analysis.config import with_experiment
    from interview_analysis.llm_coding.prompts import scoring_prompt_version

    base = scoring_prompt_version(STUDY, LLM)
    # writing the defaults explicitly gives the same version as before the switches
    explicit = {**LLM, "scoring": {**LLM["scoring"], "few_shot": True, "reasoning_first": True}}
    assert scoring_prompt_version(STUDY, explicit) == base

    zero = with_experiment(LLM, "zero_shot")
    assert zero["scoring"]["few_shot"] is False and zero["scoring"]["num_ctx"] == LLM["scoring"]["num_ctx"]
    assert "Example:" in scoring_system_prompt(STUDY, LLM)
    assert "Example:" not in scoring_system_prompt(STUDY, zero)

    first = with_experiment(LLM, "score_first")
    assert scoring_system_prompt(STUDY, first) == scoring_system_prompt(STUDY, LLM)
    with_ctx = with_experiment(LLM, "with_context")
    assert with_ctx["context"]["previous_exchanges"] == 2
    assert with_ctx["context"]["use_interview_summary"] is True
    earlier = with_experiment(LLM, "earlier_question")
    assert earlier["context"]["short_question_words"] == 6
    assert earlier["context"]["previous_exchanges"] == LLM["context"]["previous_exchanges"]
    versions = {base, scoring_prompt_version(STUDY, zero), scoring_prompt_version(STUDY, first),
                scoring_prompt_version(STUDY, with_ctx), scoring_prompt_version(STUDY, earlier)}
    assert len(versions) == 5
    assert with_experiment(LLM, None) is LLM
    with pytest.raises(KeyError):
        with_experiment(LLM, "nope")


def test_field_order_of_the_schema():
    dims = dimension_names(STUDY)
    first = ollama_schema(build_answer_model(dims))["properties"]["increased_relaxation"]["properties"]
    assert list(first) == ["quote", "rationale", "status", "score"]
    last = ollama_schema(build_answer_model(dims, reasoning_first=False))["properties"]["increased_relaxation"]
    assert list(last["properties"]) == ["status", "score", "quote", "rationale"]


def test_score_first_experiment_runs_and_is_labelled(tmp_path, pairs):
    from interview_analysis.config import with_experiment
    from interview_analysis.llm_coding.prompts import scoring_prompt_version
    from interview_analysis.llm_coding.review import collect, review_html

    scores = tmp_path / "scores.jsonl"
    for name in (None, "score_first"):
        chat = FakeChat()
        cfg = with_experiment(LLM, name)
        assert score_answers(pairs, STUDY, cfg, chat, scores, {"VM99-1-Sync": "s"},
                             log=lambda _: None) == 2
    props = chat.calls[-1]["format"]["properties"]["increased_relaxation"]["properties"]
    assert next(iter(props)) == "status"  # the last run asked for the score first

    names = {scoring_prompt_version(STUDY, with_experiment(LLM, n)): n or "baseline"
             for n in (None, "score_first")}
    variants, rows = collect(read_jsonl(scores), {p["answer_id"] for p in pairs})
    page = review_html("x", {"VM99-1-Sync": pairs}, [], variants, rows, dimension_names(STUDY),
                       STUDY, names)
    assert "baseline prompt" in page and "score_first prompt" in page


def test_a_looping_model_is_cut_and_saved_as_an_error(tmp_path, pairs):
    class LoopingChat(FakeChat):
        def __call__(self, messages, *, format=None, options=None):
            self.calls.append({"options": options})
            limit = options["num_predict"]
            return ChatResult('{"floating": {"quote": "and and and and', 500, limit, 0.1)

    chat = LoopingChat()
    n = score_answers(pairs, STUDY, LLM, chat, tmp_path / "s.jsonl", {"VM99-1-Sync": "s"},
                      log=lambda _: None)
    assert n == 2  # the run did not stop on the first answer
    assert chat.calls[0]["options"]["num_predict"] == LLM["scoring"]["max_output_tokens"]
    rows = read_jsonl(tmp_path / "s.jsonl")
    assert all(r["codes"] is None and "looping" in r["error"] for r in rows)


def test_a_short_question_gets_the_earlier_one():
    from interview_analysis.llm_coding.prompts import earlier_question
    from interview_analysis.llm_coding.score import _todo

    answers = [
        {"answer_id": "VM99-1-Sync#000", "interview_id": "VM99-1-Sync", "index": 0,
         "question": "Did you have a feeling of floating at some point?", "answer": "A bit.",
         "is_filler": False},
        {"answer_id": "VM99-1-Sync#001", "interview_id": "VM99-1-Sync", "index": 1,
         "question": "No worries.", "answer": "Like I was drifting.", "is_filler": False},
    ]
    assert earlier_question(answers, 0, 6) is None  # a real question
    assert earlier_question(answers, 1, 6) == answers[0]["question"]
    assert earlier_question(answers, 1, 0) is None  # off
    short_real_question = [answers[0], {**answers[1], "question": "And how did you feel?"}]
    assert earlier_question(short_real_question, 1, 6) is None

    todo = _todo(answers, set(), 0, None, None, short_question_words=6)
    (_, prev0, earlier0), (_, prev1, earlier1) = todo
    assert prev0 is None and prev1 is None  # still no previous exchanges
    assert earlier0 is None
    user = scoring_user_prompt(answers[1], prev1, None, STUDY, earlier1)
    assert "still answering was" in user
    assert "floating at some point" in user
    assert "A bit." not in user  # only the question, not the earlier answer


def test_topics_become_dimensions_the_scoring_can_use(tmp_path, pairs):
    """The hand-off: frozen topics (topics dimensions) -> coding_dimensions -> score."""
    from interview_analysis.topics.name import to_dimensions

    topic = {"definition": "The body feels light.", "include_if": ["feeling light"],
             "exclude_if": ["objects that float"]}
    dims, _ = to_dimensions([{"topic_id": "t02", "name": "Sensation of Floating", **topic},
                             {"topic_id": "t08", "name": "Increased Relaxation", **topic}])
    study = {**STUDY, "coding_dimensions": dims}
    assert dimension_names(study) == ["sensation_of_floating", "increased_relaxation"]
    assert "### sensation_of_floating" in scoring_system_prompt(study, LLM)

    class TwoDimChat(FakeChat):
        def __call__(self, messages, *, format=None, options=None):
            code = {"quote": "", "rationale": "x", "status": "absent", "score": 0}
            return ChatResult(json.dumps({d["name"]: code for d in dims}), 100, 50, 0.1)

    n = score_answers(pairs, study, LLM, TwoDimChat(), tmp_path / "s.jsonl", {},
                      log=lambda _: None)
    assert n == 2
    assert set(read_jsonl(tmp_path / "s.jsonl")[0]["codes"]) == set(dimension_names(study))


def test_too_many_dimensions_stop_before_the_run(tmp_path, pairs):
    many = [{"name": f"topic_{i}", "definition": "d"} for i in range(163)]
    with pytest.raises(ValueError, match="163 dimensions"):
        score_answers(pairs, {**STUDY, "coding_dimensions": many}, LLM, FakeChat(),
                      tmp_path / "s.jsonl", {}, log=lambda _: None)



# ---------------------------------------------------------------- results per interview, export


def test_a_made_up_quote_counts_as_zero():
    from interview_analysis.llm_coding.results import main_codes

    code = {"quote": "I flew over the lake", "rationale": "x", "status": "lived", "score": 3}
    row = {"answer_id": "VM99-1-Sync#000", "model": "m", "prompt_version": "v", "run": 0,
           "codes": {"sensation_of_floating": code},
           "quote_match": {"sensation_of_floating": "not_found"}}
    codes = main_codes([row], "m", "v", ["sensation_of_floating"])
    assert codes["VM99-1-Sync#000"]["sensation_of_floating"]["score"] == 0
    row["quote_match"]["sensation_of_floating"] = "fuzzy"
    assert main_codes([row], "m", "v", ["sensation_of_floating"])[
        "VM99-1-Sync#000"]["sensation_of_floating"]["score"] == 3
    assert main_codes([row], "other-model", "v", ["sensation_of_floating"]) == {}


def test_topic_table_and_topic_summaries(tmp_path, pairs):
    from interview_analysis.llm_coding.prompts import scoring_prompt_version
    from interview_analysis.llm_coding.results import main_codes, mentions, topic_table
    from interview_analysis.llm_coding.summarize import load_topic_summaries, summarize_topics

    chat = FakeChat()
    dims = dimension_names(STUDY)
    version = scoring_prompt_version(STUDY, LLM)
    score_answers(pairs, STUDY, LLM, chat, tmp_path / "scores.jsonl", {}, log=lambda _: None)
    codes = main_codes(read_jsonl(tmp_path / "scores.jsonl"), chat.model, version, dims)

    table = topic_table(pairs, codes, dims)
    assert len(table) == len(dims)  # one interview, one row per topic
    row = next(r for r in table if r["topic"] == "sensation_of_body_disconnection")
    assert (row["level"], row["mentions"], row["answers"], row["share_pct"], row["rank"]) == (2, 1, 2, 50.0, 1)
    assert row["best_quote"] == "Yes, a bit, for a few seconds"
    assert row["condition"] == "sync" and row["order"] == 1
    other = next(r for r in table if r["topic"] == "sensation_of_floating")
    assert (other["level"], other["mentions"], other["rank"]) == (0, 0, None)

    # one summary, only from the answer that mentions the topic
    found = mentions(pairs, codes, dims)
    assert list(found) == [("VM99-1-Sync", "sensation_of_body_disconnection")]
    path = tmp_path / "topic_summaries.jsonl"
    chat.calls.clear()
    assert summarize_topics(found, STUDY, LLM, chat, path, version, log=lambda _: None) == 1
    user = chat.calls[0]["messages"][1]["content"]
    assert "Yes, a bit" in user and "It was calm" not in user
    assert summarize_topics(found, STUDY, LLM, chat, path, version, log=lambda _: None) == 0
    # other scores, other answers: the summary is made again
    assert summarize_topics(found, STUDY, LLM, chat, path, "other", log=lambda _: None) == 1
    summaries = load_topic_summaries(path, chat.model, STUDY, version)
    assert list(summaries.values()) == ["The participant describes a calm lake."]


def test_export_command_writes_the_excel_file(tmp_path, monkeypatch, pairs):
    from argparse import Namespace

    from openpyxl import load_workbook

    from interview_analysis.llm_coding.__main__ import cmd_export
    from interview_analysis.llm_coding.io import write_jsonl
    from interview_analysis.llm_coding.prompts import scoring_prompt_version
    from interview_analysis.llm_coding.results import main_codes, mentions
    from interview_analysis.llm_coding.summarize import summarize_topics

    monkeypatch.setenv("INTERVIEW_OUTPUTS_ROOT", str(tmp_path))
    out = tmp_path / STUDY["name"]
    out.mkdir()
    write_jsonl(out / "qa_pairs.jsonl", pairs)
    chat = FakeChat()
    args = Namespace(model=chat.model, out=None)
    with pytest.raises(SystemExit, match="run `score` first"):
        cmd_export(args, STUDY, LLM)
    score_answers(pairs, STUDY, LLM, chat, out / "llm_scores.jsonl", {}, log=lambda _: None)
    dims = dimension_names(STUDY)
    version = scoring_prompt_version(STUDY, LLM)
    codes = main_codes(read_jsonl(out / "llm_scores.jsonl"), chat.model, version, dims)
    summarize_topics(mentions(pairs, codes, dims), STUDY, LLM, chat,
                     out / "topic_summaries.jsonl", version, log=lambda _: None)

    cmd_export(args, STUDY, LLM)
    wb = load_workbook(out / "coding_results.xlsx")
    assert wb.sheetnames == ["interviews", "answers", "README"]
    rows = list(wb["interviews"].iter_rows(values_only=True))
    header = rows[0]
    assert header[:5] == ("interview", "participant", "condition", "order", "topic")
    by_topic = {r[header.index("topic")]: dict(zip(header, r)) for r in rows[1:]}
    assert len(by_topic) == len(dims)
    r = by_topic["sensation_of_body_disconnection"]
    assert (r["level"], r["share_pct"], r["rank"]) == (2, 50, 1)  # numbers, not text
    assert r["summary"] == "The participant describes a calm lake."
    assert by_topic["sensation_of_floating"]["summary"] == "not mentioned"
    answers = list(wb["answers"].iter_rows(values_only=True))
    assert len(answers) == 3  # header + 2 answers, the filler is left out
    readme = [c for (c,) in wb["README"].iter_rows(values_only=True) if c]
    assert any("Not done yet" in line for line in readme)
    assert any("### sensation_of_floating" in line for line in readme)  # the codebook

    # once the validation is done (notebook 09), the README tab shows the decision
    (out / "validation").mkdir()
    (out / "validation" / "decision.csv").write_text(
        "dimension,n_present,humans,model,decision\nsensation_of_floating,12,0.8,0.75,keep\n")
    cmd_export(args, STUDY, LLM)
    readme = [c for (c,) in load_workbook(out / "coding_results.xlsx")["README"].iter_rows(values_only=True) if c]
    assert "sensation_of_floating: keep (humans 0.8, model 0.75)" in readme
