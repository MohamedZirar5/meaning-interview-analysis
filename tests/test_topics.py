"""Tests for the topic exploration, on invented answers (no real data, no Ollama)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from interview_analysis.config import load_llm_config, load_study
from interview_analysis.llm_coding.client import ChatResult
from interview_analysis.llm_coding.io import read_jsonl
from interview_analysis.topics import cluster, extract, review

STUDY = load_study("sync_async")
LLM = load_llm_config()


def make_pair(idx, question, answer, filler=False):
    return {"answer_id": f"VM99-1-sync#{idx:03d}", "interview_id": "VM99-1-sync",
            "participant": "VM99", "order": 1, "condition": "sync", "index": idx,
            "question": question, "answer": answer, "start": float(idx), "end": idx + 1.0,
            "part": None, "is_filler": filler}


PAIRS = [
    make_pair(0, "Subject number ninety nine. How was the sync phase for you?",
              "It was calm, I liked the lake a lot. And I felt really light, like drifting."),
    make_pair(1, "Did it ever feel like you were outside of it?",
              "Yes, a bit, for a few seconds. It was strange but nice."),
    make_pair(2, "And the water?", "Yeah.", filler=True),
]
SUMMARIES = {"VM99-1-sync": "The participant describes a calm lake."}


def unit(quote, label, prompted=False):
    return {"quote": quote, "label": label, "description": "d", "status": "lived",
            "prompted": prompted, "valence": "positive", "kind": "body"}


class FakeChat:
    model = "fake-model"

    def __init__(self):
        self.calls = []

    def model_digest(self):
        return "sha256:fake"

    def __call__(self, messages, *, format=None, options=None):
        self.calls.append({"messages": messages, "format": format, "options": options})
        if "ANALYSE:\nParticipant: It was calm" in messages[-1]["content"]:
            units = [unit("It was calm", "calm"), unit("I felt really light", "feeling light"),
                     unit("I was flying over mountains", "flying")]  # made-up quote
        else:
            units = [unit("Yes, a bit, for a few seconds", "outside of it", prompted=True)]
        return ChatResult(json.dumps({"notes": "n", "units": units}), 800, 120, 0.1)


def run(chat, path, **kw):
    return extract.extract(PAIRS, STUDY, LLM, chat, path, SUMMARIES, log=lambda _: None, **kw)


def test_prompt_is_blind_and_has_no_topics():
    # nothing from the study (conditions, scoring dimensions) is in the instructions
    words = STUDY["conditions"] + [d["name"] for d in STUDY.get("coding_dimensions", [])]
    for w in words:
        assert not re.search(rf"\b{re.escape(w)}\b", extract.SYSTEM_PROMPT, re.IGNORECASE)
    text = extract.user_prompt(PAIRS[0], [], "a summary", STUDY)
    assert "sync" not in text.lower() and "ninety" not in text and "VM99" not in text


def test_check_unit():
    q = "Did it ever feel like you were outside of your body?"
    assert extract.check_unit(unit("a bit", "calm"), "yes a bit", q, 0.9) == []
    assert extract.check_unit(unit("not there", "calm"), "yes a bit", q, 0.9)  # quote missing
    assert extract.check_unit(unit("a bit", "outside body"), "yes a bit", q, 0.9)  # copies q
    assert extract.check_unit(unit("a bit", "outside body", True), "yes a bit", q, 0.9) == []


def test_extract(tmp_path):
    chat, path = FakeChat(), tmp_path / "units_raw.jsonl"
    with pytest.raises(RuntimeError):  # no summaries
        extract.extract(PAIRS, STUDY, LLM, chat, path, {}, log=lambda _: None)

    assert run(chat, path) == 2  # the filler is skipped
    rows = read_jsonl(path)
    assert [u["quote_match"] for u in rows[0]["units"]] == ["exact", "exact", "not_found"]
    assert "condition" not in rows[0]
    assert chat.calls[0]["options"]["num_ctx"] == LLM["topics"]["num_ctx"]
    # the second answer gets the first one as context, blinded
    assert "It was calm" in chat.calls[1]["messages"][1]["content"]
    assert "sync" not in chat.calls[1]["messages"][1]["content"].lower()

    assert run(chat, path) == 0  # resume: nothing left
    assert run(chat, path, run=1) == 2  # stability run
    assert chat.calls[-1]["options"]["seed"] == LLM["seed"] + 1

    version = extract.prompt_version(STUDY, LLM)
    latest = extract.latest_rows(read_jsonl(path), "fake-model", 0, version)
    units = extract.load_units(latest, PAIRS)
    assert [u["label"] for u in units] == ["calm", "feeling light", "outside of it"]
    assert units[0]["condition"] == "sync" and units[0]["unit_id"] == "VM99-1-sync#000/00"

    text = extract.stats(read_jsonl(path))
    assert "units: 8" in text and "quote found: 6/8" in text and "It was calm" not in text
    assert rows[0]["notes"] == "n" and rows[0]["prompt_name"] == extract.PROMPT_NAME


def test_only_some_answers_and_compare(tmp_path):
    chat, path = FakeChat(), tmp_path / "u.jsonl"
    assert run(chat, path, answer_ids={"VM99-1-sync#001"}) == 1
    # the skipped first answer is still shown as context
    assert "It was calm" in chat.calls[0]["messages"][1]["content"]
    words = {p["answer_id"]: len(p["answer"].split()) for p in PAIRS}
    table = extract.compare(read_jsonl(path), words, {"VM99-1-sync#001": "missed"})
    assert "missed: 1 answers" in table and extract.PROMPT_NAME in table


def test_bad_model_output_is_kept_as_error(tmp_path):
    class BrokenChat(FakeChat):
        def __call__(self, messages, *, format=None, options=None):
            return ChatResult('{"units": "oops"}', 10, 5, 0.1)

    run(BrokenChat(), tmp_path / "u.jsonl", limit=1)
    (row,) = read_jsonl(tmp_path / "u.jsonl")
    assert row["units"] is None and row["error"] and row["raw"]


def test_review(tmp_path):
    path = tmp_path / "u.jsonl"
    run(FakeChat(), path)
    rows = {r["answer_id"]: r for r in read_jsonl(path)}
    page = review.interview_page("VM99-1-sync", PAIRS, "summary", rows)
    assert "<mark>It was calm</mark>" in page and "filler, skipped" in page
    assert "has-warning" in page  # the made-up quote
    data = review.answers_json(PAIRS, rows)
    assert len(data["VM99-1-sync"]["answers"]) == 2
    assert review.highlight("a <b> c d", ["<b> c", "c d"]) == "a <mark>&lt;b&gt; c d</mark>"


# ---------------------------------------------------------------- clustering

WORDS = ["light", "lake", "hot"]  # fake embedding: one direction per word


def fake_embed(texts):
    fake_embed.calls += len(texts)
    return [[1.0 if w in t else 0.0 for w in WORDS] for t in texts]


def fake_units():
    # "light" said by 4 participants, "lake" by 3, "hot" by 1 participant only
    spec = [("light", p) for p in "ABCD"] + [("lake", p) for p in "ABC"] + [("hot", "A")] * 3
    return [{"unit_id": f"u{i}", "participant": p, "interview_id": p, "label": f"{w} {i}",
             "description": w, "quote": f"q{i}"} for i, (w, p) in enumerate(spec)]


def test_embed_cache(tmp_path):
    fake_embed.calls = 0
    units = fake_units()
    x = cluster.embed_units(units, fake_embed, tmp_path / "e.npz")
    assert x.shape == (10, 3) and np.allclose(np.linalg.norm(x, axis=1), 1)
    n = fake_embed.calls
    assert np.allclose(cluster.embed_units(units, fake_embed, tmp_path / "e.npz"), x)
    assert fake_embed.calls == n  # second time everything comes from the cache


def test_clusters(tmp_path):
    units = fake_units()
    x = cluster.embed_units(units, fake_embed, tmp_path / "e.npz")
    clusters = cluster.make_clusters(x, units, 0.3, min_participants=3, min_units=3)
    assert [(c["n_units"], c["n_participants"], c["candidate"]) for c in clusters] == [
        (4, 4, True), (3, 3, True), (3, 1, False)]  # "hot": one person only
    assert [c["cluster_id"] for c in clusters] == ["c000", "c001", "c002"]
    assert "threshold" in cluster.sweep(x, units, 3, 3)
    page = review.clusters_page("t", clusters, {u["unit_id"]: u for u in units}, "s")
    assert "rare" in page and "q0" in page


def test_short_question_shows_the_earlier_one():
    answers = [make_pair(0, "Can you describe what you felt in your body during it?", "a"),
               make_pair(1, "No worries.", "long answer"),
               make_pair(2, "Yes, please elaborate?", "longer answer")]
    assert extract.earlier_question(answers, 0) is None  # a real question
    earlier = extract.earlier_question(answers, 2)
    assert earlier == answers[0]["question"]
    text = extract.user_prompt(answers[2], answers[:2], "s", STUDY, earlier)
    assert "Interviewer: Yes, please elaborate?\n(Only a short prompt" in text
    assert "still answering was: \"Can you describe" in text


def test_validation_sheet_and_score(tmp_path):
    import csv

    from interview_analysis.topics import validate

    path = tmp_path / "u.jsonl"
    run(FakeChat(), path)
    rows = read_jsonl(path)
    sample = validate.sample_answers(rows, PAIRS, n=5)
    assert len(sample) == 2  # only 2 answers were processed
    assert validate.sample_answers(rows, PAIRS, n=5, exclude_interviews=["VM99-1-sync"]) == []
    codes = validate.item_codes(sample)
    assert sorted(codes.values()) == ["A01", "A02"]
    for coder, verdicts in [("a", ["yes", "no", "yes", "yes"]), ("b", ["yes", "yes", "yes", "yes"])]:
        validate.write_sheet(tmp_path / f"sheet_{coder}.csv", sample, PAIRS, STUDY, codes)
        with open(tmp_path / f"sheet_{coder}.csv", encoding="utf-8") as f:
            lines = list(csv.DictReader(f))
        units = [r for r in lines if r["row"] == "unit"]
        assert len(units) == 4 and lines[0]["row"] == "answer"
        for r, v in zip(units, verdicts):
            r["correct"] = v
        for r in lines:
            if r["row"] == "answer":
                r["missing"] = "no"
        with open(tmp_path / f"sheet_{coder}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=validate.COLUMNS)
            w.writeheader()
            w.writerows(lines)
    sheets = {c: validate.read_sheet(tmp_path / f"sheet_{c}.csv") for c in "ab"}
    report = validate.score(sheets)
    assert "units correct: yes 3 (75%)" in report
    assert "a vs b, correct: 3/4 same" in report
    assert "It was calm" not in report  # counts only
    assert validate.kappa(["yes", "no"], ["yes", "no"]) == 1.0
    assert validate.kappa(["yes", "yes"], ["yes", "yes"]) == 1.0


def test_validation_sheet_is_blind(tmp_path):
    from interview_analysis.topics import validate

    path = tmp_path / "u.jsonl"
    run(FakeChat(), path)
    sample = validate.sample_answers(read_jsonl(path), PAIRS, n=5)
    codes = validate.item_codes(sample)
    validate.write_sheet(tmp_path / "sheet.csv", sample, PAIRS, STUDY, codes)
    validate.write_key(tmp_path / "key.csv", codes)
    sheet = (tmp_path / "sheet.csv").read_text(encoding="utf-8").lower()
    assert "sync" not in sheet and "vm99" not in sheet  # no answer_id, condition redacted
    assert "how was the [...] phase" in sheet
    key = (tmp_path / "key.csv").read_text(encoding="utf-8")
    assert "VM99-1-sync#000" in key


def test_prompt_version_covers_schema_and_short_question(monkeypatch):
    before = extract.prompt_version(STUDY, LLM)
    monkeypatch.setattr(extract, "SHORT_QUESTION", extract.SHORT_QUESTION + 1)
    assert extract.prompt_version(STUDY, LLM) != before
    monkeypatch.undo()
    monkeypatch.setattr(extract, "ollama_schema", lambda model: {"changed": True})
    assert extract.prompt_version(STUDY, LLM) != before


def test_compare_without_seconds():
    rows = [{"answer_id": "a", "error": None, "prompt_version": "x" * 10, "units": [],
             "seconds": None}]
    assert "nan" in extract.compare(rows, {"a": 40})


def test_to_dimensions():
    from interview_analysis.topics import name

    base = {"definition": "d", "include_if": ["i"], "exclude_if": ["e"]}
    topics = [{"topic_id": "t01", "name": "Feeling light!", "keep": True, "merge_into": None, **base},
              {"topic_id": "t02", "name": "Other", "keep": False, "merge_into": None, **base},
              {"topic_id": "t03", "name": "Same", "keep": True, "merge_into": "t01", **base}]
    dims, skipped = name.to_dimensions(topics)
    assert [d["name"] for d in dims] == ["feeling_light"] and skipped == ["t02", "t03"]
    assert dims[0]["includes"] == ["i"] and dims[0]["excludes"] == ["e"]


# ---------------------------------------------------------------- naming (2c)


class NamingChat(FakeChat):
    def __call__(self, messages, *, format=None, options=None):
        self.calls.append({"messages": messages, "format": format, "options": options})
        out = {"notes": "all about feeling light", "name": "Feeling light",
               "definition": "The body feels light.", "include_if": ["body light"],
               "exclude_if": ["only seeing things float"], "coherent": True, "split_into": [],
               "example_units": ["u00", "u01", "u99"]}  # u99 does not exist
        return ChatResult(json.dumps(out), 300, 80, 0.1)


def test_pick_units_spreads_over_participants():
    from interview_analysis.topics import name

    units = {f"x{i}": {"participant": "A" if i < 15 else "B"} for i in range(20)}
    c = {"unit_ids": [f"x{i}" for i in range(20)]}
    chosen = name.pick_units(c, units, n=12)
    assert chosen[:6] == ["x0", "x1", "x2", "x3", "x4", "x5"]  # closest first
    assert "x15" in chosen and "x16" in chosen  # then participant B gets a turn


def test_name_clusters(tmp_path):
    from interview_analysis.topics import name

    units = fake_units()
    x = cluster.embed_units(units, fake_embed, tmp_path / "e.npz")
    clusters = cluster.make_clusters(x, units, 0.3, min_participants=3, min_units=3)
    by_id = {u["unit_id"]: u for u in units}
    chat = NamingChat()
    topics = name.name_clusters(clusters, by_id, chat, LLM, log=lambda _: None)
    assert len(topics) == 2  # only the 2 candidates, not the "hot" cluster
    t = topics[0]
    assert t["topic_id"] == "t01" and t["name"] == "Feeling light" and t["keep"] is True
    assert len(t["example_unit_ids"]) == 2 and "warning" in t  # u99 dropped
    prompt = chat.calls[0]["messages"][1]["content"]
    assert prompt.startswith("UNITS") and '"q' in prompt  # quotes go to the model
    page = review.topics_page("t", topics, by_id)
    assert "Feeling light" in page and "q" in page


# ---------------------------------------------------------------- themes (higher level)


def theme_data():
    # 3 topics on a circle: A at 0-5 degrees, B at 20-25, C at 90-95
    angles = {"A": [0, 5], "B": [20, 25], "C": [90, 95]}
    units, x, topics = [], [], []
    for k, (name_, degs) in enumerate(angles.items()):
        ids = []
        for j, d in enumerate(degs):
            uid = f"{name_}{j}"
            units.append({"unit_id": uid, "participant": f"P{j}{name_}", "interview_id": f"I{j}",
                          "label": f"label {uid}", "quote": f"quote {uid}"})
            x.append([np.cos(np.radians(d)), np.sin(np.radians(d))])
            ids.append(uid)
        topics.append({"topic_id": f"t{k + 1:02d}", "cluster_id": f"c00{k}", "unit_ids": ids,
                       "name": f"Topic {name_}", "definition": f"About {name_}.",
                       "n_units": 2, "n_participants": 2, "example_unit_ids": ids})
    return units, np.array(x), topics


def test_themes_cut_the_same_tree_higher():
    units, x, topics = theme_data()
    low, _ = cluster.make_themes(x, units, topics, 0.01)
    assert [th["topic_ids"] for th in low] == [["t01"], ["t02"], ["t03"]]
    themes, problems = cluster.make_themes(x, units, topics, 0.2)
    assert [th["topic_ids"] for th in themes] == [["t01", "t02"], ["t03"]]  # A+B, C alone
    assert themes[0]["theme_id"] == "T01" and themes[0]["n_units"] == 4
    assert themes[0]["n_participants"] == 4 and problems == {"missing": [], "split": []}
    gone = [{**topics[0], "unit_ids": ["nope"]}] + topics[1:]
    assert cluster.make_themes(x, units, gone, 0.2)[1]["missing"] == ["t01"]
    assert "split_topics" in cluster.theme_sweep(x, units, topics, [0.01, 0.2])


class ThemeChat(FakeChat):
    def __call__(self, messages, *, format=None, options=None):
        self.calls.append({"messages": messages, "format": format, "options": options})
        out = {"notes": "n", "name": "A and B", "definition": "Both.", "coherent": True}
        return ChatResult(json.dumps(out), 200, 40, 0.1)


def test_name_themes():
    from interview_analysis.topics import name

    units, x, topics = theme_data()
    themes, _ = cluster.make_themes(x, units, topics, 0.2)
    by_id = {t["topic_id"]: t for t in topics}
    chat = ThemeChat()
    named = name.name_themes(themes, by_id, chat, LLM, log=lambda _: None)
    assert len(chat.calls) == 1  # the one-topic theme needs no model call
    prompt = chat.calls[0]["messages"][1]["content"]
    assert "Topic A: About A." in prompt and "quote" not in prompt  # names only, no quotes
    assert named[0]["name"] == "A and B" and named[1]["name"] == "Topic C"
    assert named[0]["keep"] is True
    rows = name.themes_table(named, by_id)
    assert [(r["theme_id"], r["topic_id"]) for r in rows] == [
        ("T01", "t01"), ("T01", "t02"), ("T02", "t03")]
    page = review.themes_page("t", named, by_id, {u["unit_id"]: u for u in units})
    assert "A and B" in page and "quote A0" in page


# ---------------------------------------------------------------- topic checks


def check_data(n_people=8, per_topic=3):
    """Three clear groups of units (A, B, C), every participant talks about each one."""
    from interview_analysis.topics import check_topics

    rng = np.random.default_rng(0)
    base = np.eye(3)
    units, vectors, topics = [], [], []
    for k, letter in enumerate("ABC"):
        ids = []
        for p in range(n_people):
            for j in range(per_topic):
                uid = f"VM{p:02d}-1-sync#{k}{j:02d}/00"
                units.append({"unit_id": uid, "participant": f"VM{p:02d}",
                              "interview_id": f"VM{p:02d}-1-sync",
                              "label": f"{letter} label", "description": f"{letter} sync desc",
                              "quote": f"{letter} quote"})
                vectors.append(base[k] + 0.05 * rng.normal(size=3))
                ids.append(uid)
        topics.append({"topic_id": f"t0{k + 1}", "cluster_id": f"c00{k}", "name": f"Topic {letter}",
                       "definition": f"About {letter}.", "coherent": k != 2,
                       "n_participants": n_people, "keep": True, "merge_into": None})
        topics[-1]["_ids"] = ids
    x = np.array(vectors)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    clusters = [{"cluster_id": t["cluster_id"], "unit_ids": t.pop("_ids")} for t in topics]
    return check_topics, units, x, check_topics.load_topics(topics, clusters), clusters, topics


def test_load_topics_applies_drop_and_merge():
    check_topics, _units, _x, _, clusters, topics = check_data()
    edited = [{**topics[0], "merge_into": "t02"}, topics[1], {**topics[2], "keep": False}]
    kept = check_topics.load_topics(edited, clusters)
    assert [t["topic_id"] for t in kept] == ["t02"] and len(kept[0]["unit_ids"]) == 48
    with pytest.raises(ValueError):
        check_topics.load_topics([{**topics[0], "merge_into": "t03"}, topics[1],
                                  {**topics[2], "keep": False}], clusters)


def test_stability_clear_topics_are_stable():
    check_topics, units, x, topics, _, _ = check_data()
    members = check_topics.members(topics, units)
    scores = check_topics.subsample_stability(x, units, members, 0.3, repeats=5)
    assert all(s > 0.99 for s in scores.values())
    halves = check_topics.split_half(x, units, 0.3, 3, 3, repeats=3)
    assert all(own == 1 and other == 1 and n == 3 for own, other, n in halves)
    report = check_topics.stability_report(scores, topics, halves, 1.0)
    assert "dissolve (< 0.5): 0" in report and "other half fits them: 100%" in report
    # a "topic" made of random units of all three groups does not survive
    mixed = {"tx": np.array([0, 30, 60, 1, 31, 61])}
    assert check_topics.subsample_stability(x, units, mixed, 0.3, repeats=5)["tx"] < 0.5


def test_intruder_sheet_and_score(tmp_path):
    check_topics, units, x, topics, _, _ = check_data()
    members = check_topics.members(topics, units)
    items = check_topics.intruder_items(topics, members, x, n_topics=3)
    assert [i["item"] for i in items] == ["T01", "T02", "T03"]
    for item in items:
        mine = set(members[item["topic_id"]].tolist())
        assert len(item["positions"]) == 5 and len(set(item["positions"])) == 5
        inside = [p in mine for p in item["positions"]]
        assert inside.count(False) == 1 and not inside[item["intruder_unit"] - 1]
        assert item["intruder_topic"] != item["topic_id"]

    sheet, key = tmp_path / "topics_a.csv", tmp_path / "topics_key.csv"
    check_topics.write_intruder_sheet(sheet, items, topics, units, STUDY)
    check_topics.write_intruder_key(key, items)
    text = sheet.read_text(encoding="utf-8")
    assert "t01" not in text and "VM0" not in text  # no topic or answer ids
    assert " sync " not in text  # redacted
    assert "intruder_unit" not in text

    rows = list(csv_rows(sheet))
    keyed = check_topics.read_intruder_key(key)
    perfect, wrong = [], []
    for r in rows:
        if r["row"] == "unit":
            is_intr = r["unit"] == keyed[r["item"]]["intruder_unit"]
            perfect.append({**r, "fits": "no" if is_intr else "yes", "intruder": "x" if is_intr else ""})
            decoy = "2" if keyed[r["item"]]["intruder_unit"] == "1" else "1"
            wrong.append({**r, "fits": "yes", "intruder": "x" if r["unit"] == decoy else ""})
        else:
            perfect.append(r)
            wrong.append(r)
    pa, pb = tmp_path / "topics_a.csv", tmp_path / "topics_b.csv"
    write_rows(pa, perfect)
    write_rows(pb, wrong)
    report = check_topics.intruder_score({"a": check_topics.read_intruder_sheet(pa),
                                          "b": check_topics.read_intruder_sheet(pb)}, keyed)
    assert "intruder found: 3/3 (100%" in report
    assert "intruder found: 0/3 (0%" in report
    assert "real members that fit: 12/12" in report
    assert "model said coherent false: 1/1" in report
    assert "a vs b, same intruder picked: 0/3" in report
    assert "quote" not in report


def csv_rows(path):
    import csv

    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def write_rows(path, rows):
    import csv

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
