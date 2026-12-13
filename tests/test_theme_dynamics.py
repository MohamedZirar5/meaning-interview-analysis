import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from interview_analysis.analysis.theme_dynamics import (
    LexicalJudge,
    OllamaJudge,
    check_inputs,
    run,
    solicitations,
    theme_profiles,
)

THEMES = pd.DataFrame(
    {
        "theme_id": ["float", "lake", "self", "dizzy"],
        "name": ["floating", "lake", "seeing myself", "dizziness"],
    }
)


def synthetic_corpus(n_people=30, n_answers=20, seed=0):
    """Planted profiles: 'float' shared and asked, 'lake' shared and spontaneous,
    'self' rare and spontaneous, 'dizzy' rare and asked."""
    rng = np.random.default_rng(seed)
    answers, mentions = [], []
    for p in range(n_people):
        for s in (1, 2):
            iv = f"P{p:02d}-{s}"
            for i in range(n_answers):
                asked = rng.choice(["float", "dizzy", None], p=[0.15, 0.1, 0.75])
                q = {"float": "Did you feel floating?", "dizzy": "Any dizziness?"}.get(
                    asked, "How was it?"
                )
                aid = f"{iv}#{i:03d}"
                answers.append(
                    {
                        "answer_id": aid,
                        "interview_id": iv,
                        "participant": f"P{p:02d}",
                        "index": i,
                        "question": q,
                    }
                )
                if asked == "float" and rng.random() < 0.8:
                    mentions.append((aid, "float"))
                if asked == "dizzy" and p < 6 and rng.random() < 0.8:
                    mentions.append((aid, "dizzy"))
                if asked is None and rng.random() < 0.12:
                    mentions.append((aid, "lake"))
                if asked is None and p < 5 and rng.random() < 0.3:
                    mentions.append((aid, "self"))
    m = pd.DataFrame(mentions, columns=["answer_id", "theme_id"])
    return pd.DataFrame(answers), m


def keyword_judge(questions, themes):
    return [
        ["float"] if "floating" in q else ["dizzy"] if "dizziness" in q else [] for q in questions
    ]


def test_profiles_recover_planted_structure():
    answers, mentions = synthetic_corpus()
    sol = solicitations(answers, THEMES, keyword_judge)
    prof = theme_profiles(answers, mentions, sol, THEMES).set_index("theme_id")
    assert prof.loc["lake", "spontaneity"] == pytest.approx(1.0)
    assert prof.loc["float", "spontaneity"] == pytest.approx(0.0)
    assert prof.loc["lake", "coverage"] > 0.8
    assert prof.loc["self", "coverage"] < 0.3
    assert prof.loc["self", "concentration"] > prof.loc["lake", "concentration"]
    assert prof.loc["float", "elicitation_lift"] > 10


def test_first_mention_before_question():
    answers = pd.DataFrame(
        {
            "answer_id": ["a0", "a1", "a2"],
            "interview_id": "I",
            "participant": "P",
            "index": [0, 1, 2],
            "question": ["How was it?", "Did you float?", "And then?"],
        }
    )
    themes = pd.DataFrame({"theme_id": ["f"], "name": ["floating"]})
    sol = pd.DataFrame({"answer_id": ["a1"], "theme_id": ["f"]})
    early = pd.DataFrame({"answer_id": ["a0", "a2"], "theme_id": "f"})
    late = pd.DataFrame({"answer_id": ["a1", "a2"], "theme_id": "f"})
    assert theme_profiles(answers, early, sol, themes)["first_spontaneous"].item() == 1.0
    assert theme_profiles(answers, late, sol, themes)["first_spontaneous"].item() == 0.0


def test_run_end_to_end_with_lexical_judge():
    answers, mentions = synthetic_corpus(n_people=20)
    out, info = run(answers, mentions, THEMES, LexicalJudge(), n_boot=20, k=2)
    assert set(out["theme_id"]) == set(THEMES["theme_id"])
    assert info["k"] == 2
    assert out["stability"].between(0, 1).all()
    assert (out["spontaneity_lo"] <= out["spontaneity"] + 1e-9).all()


def test_ollama_judge_uses_cache(tmp_path):
    calls = []

    def fake_chat(messages, format=None, options=None):
        calls.append(messages)
        q = messages[-1]["content"]
        return SimpleNamespace(
            content=json.dumps(
                {"theme_ids": ["float"] if "float" in q.split("Question:")[-1] else []}
            )
        )

    judge = OllamaJudge(fake_chat, "fake", cache=tmp_path / "cache.jsonl")
    texts = {"float": "floating", "lake": "lake"}
    assert judge(["Did you float?", "How was it?", "Did you float?"], texts) == [
        ["float"],
        [],
        ["float"],
    ]
    assert len(calls) == 2  # the repeated question is asked once
    judge2 = OllamaJudge(fake_chat, "fake", cache=tmp_path / "cache.jsonl")
    judge2(["Did you float?"], texts)
    assert len(calls) == 2  # read from the cache file


def test_check_inputs_names_missing_columns():
    answers, mentions = synthetic_corpus(n_people=2)
    with pytest.raises(ValueError, match="question"):
        check_inputs(answers.drop(columns="question"), mentions, THEMES)


def test_hierarchical_judge_asks_topics_only_inside_picked_groups():
    from interview_analysis.analysis.theme_dynamics import HierarchicalJudge

    seen = []

    def stage1(texts, options):
        return [["G1"] if "float" in t else [] for t in texts]

    def stage2(texts, options):
        seen.append(sorted(options))
        return [["t1"] for _ in texts]

    judge = HierarchicalJudge(
        stage1, stage2, {"G1": ["t1", "t2"], "G2": ["t3"]}, {"G1": "a", "G2": "b"}
    )
    items = {"t1": "floating", "t2": "lightness", "t3": "lake"}
    assert judge(["I could float", "nothing"], items) == [["t1"], []]
    assert seen == [["t1", "t2"]]  # G2 never asked, G1 asked once


def test_topic_tables_filters_small_topics(tmp_path):
    from interview_analysis.analysis.theme_dynamics import topic_tables

    csv = tmp_path / "topics.csv"
    pd.DataFrame(
        {
            "theme_id": ["T1", "T1", "T2"],
            "theme": ["Body", "Body", "Lake"],
            "topic_id": ["t1", "t2", "t3"],
            "topic": ["Floating", "Rare thing", "Being in the lake"],
            "n_participants": [30, 4, 25],
        }
    ).to_csv(csv, index=False)
    table, groups, group_text = topic_tables(csv, min_participants=20)
    assert list(table["theme_id"]) == ["t1", "t3"]
    assert groups == {"T1": ["t1"], "T2": ["t3"]}
    assert "Floating" in group_text["T1"]


def test_topic_judge_variants_use_their_prompt():
    from types import SimpleNamespace

    from interview_analysis.analysis.theme_dynamics import (
        JUDGE_SYSTEM,
        STRICT_JUDGE_SYSTEM,
        topic_judge,
    )

    systems = []

    def chat(messages, format=None, options=None):
        systems.append(messages[0]["content"])
        return SimpleNamespace(content='{"theme_ids": []}')

    groups, group_text = {"G": ["t1"]}, {"G": "Body (topics: Floating)"}
    for variant, prompt in [
        ("default", JUDGE_SYSTEM),
        ("strict", STRICT_JUDGE_SYSTEM),
        ("strict-flat", STRICT_JUDGE_SYSTEM),
    ]:
        systems.clear()
        topic_judge(variant, chat, "m", groups, group_text)(["Did you float?"], {"t1": "Floating"})
        assert systems == [prompt]
    with pytest.raises(ValueError):
        topic_judge("other", chat, "m", groups, group_text)


def test_ollama_host_prefers_the_job_port(monkeypatch):
    from interview_analysis.analysis.theme_dynamics import ollama_host

    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert ollama_host({"host": "http://localhost:11434"}) == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:21234")
    assert ollama_host({"host": "http://localhost:11434"}) == "http://127.0.0.1:21234"


def test_theme_profiles_keeps_its_columns_when_nothing_is_mentioned():
    from interview_analysis.analysis.theme_dynamics import theme_profiles

    answers = pd.DataFrame(
        {"answer_id": ["a"], "interview_id": ["i"], "participant": ["p"], "index": [0]}
    )
    none = pd.DataFrame(columns=["answer_id", "theme_id"])
    themes = pd.DataFrame({"theme_id": ["t1"], "name": ["Floating"]})
    out = theme_profiles(answers, none, none, themes)
    assert {"spontaneity", "coverage"} <= set(out.columns)
    assert out["spontaneity"].isna().all()
