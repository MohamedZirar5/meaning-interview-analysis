"""Stage 2c: the model names each candidate cluster and writes a definition + criteria.

One call per candidate cluster, with up to 20 of its units. The result goes to
topics_draft.yaml, which the team then edits by hand (stage 2e): rename, merge, drop.
The yaml has no quotes, only names, definitions, criteria, counts and unit ids.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ValidationError

from interview_analysis.llm_coding.schema import ollama_schema

NAME_PROMPT = (Path(__file__).parent / "name_prompt.txt").read_text(encoding="utf-8").strip()


class Topic(BaseModel):
    notes: str  # first, like in the extraction
    name: str
    definition: str
    include_if: list[str]
    exclude_if: list[str]
    coherent: bool
    split_into: list[str]
    example_units: list[str]


def pick_units(cluster, units, n=20):
    """Up to n units: half closest to the centre, the rest spread over participants."""
    ids = [i for i in cluster["unit_ids"] if i in units]  # already sorted by closeness
    chosen = ids[:n // 2]
    rest = ids[n // 2:]
    # round-robin over participants, so one talkative person does not fill the list
    by_person = {}
    for i in rest:
        by_person.setdefault(units[i]["participant"], []).append(i)
    while len(chosen) < n and any(by_person.values()):
        for person in sorted(by_person):
            if by_person[person] and len(chosen) < n:
                chosen.append(by_person[person].pop(0))
    return chosen


def units_text(unit_ids, units):
    """Lines "u00 | label | description | quote". Returns the text and short id -> unit id."""
    short = {f"u{k:02d}": uid for k, uid in enumerate(unit_ids)}
    lines = [f"{s} | {units[u]['label']} | {units[u]['description']} | \"{units[u]['quote']}\""
             for s, u in short.items()]
    return "UNITS (id | label | description | quote):\n" + "\n".join(lines), short


def name_clusters(clusters, units, chat, llm_cfg, log=print):
    """Name every candidate cluster. Returns a list of draft topics (dicts)."""
    schema = ollama_schema(Topic)
    options = {"temperature": 0, "seed": llm_cfg.get("seed", 42),
               "num_ctx": llm_cfg["topics"]["num_ctx"]}
    candidates = [c for c in clusters if c["candidate"]]
    topics = []
    for n, c in enumerate(candidates, 1):
        text, short = units_text(pick_units(c, units), units)
        res = chat([{"role": "system", "content": NAME_PROMPT},
                    {"role": "user", "content": text}], format=schema, options=options)
        topic = {"topic_id": f"t{n:02d}", "cluster_id": c["cluster_id"],
                 "n_units": c["n_units"], "n_participants": c["n_participants"]}
        try:
            t = Topic.model_validate_json(res.content)
        except ValidationError as e:
            topic.update(name="(error)", error=str(e).splitlines()[0])
        else:
            examples = [short[s] for s in t.example_units if s in short]
            topic.update(
                name=t.name, definition=t.definition, include_if=t.include_if,
                exclude_if=t.exclude_if, coherent=t.coherent, split_into=t.split_into,
                example_unit_ids=examples, model_notes=t.notes,
            )
            if len(examples) < len(t.example_units):
                topic["warning"] = "some example ids were not in the list"
        # filled in by the team during the review (stage 2e)
        topic.update(keep=True, merge_into=None, team_notes="")
        topics.append(topic)
        log(f"[name {n}/{len(candidates)}] {c['cluster_id']} ({c['n_units']} units) "
            f"{res.seconds or 0:.0f}s")
    return topics


def draft_header(model, settings):
    return (f"# Draft topic list, made by {model} on "
            f"{datetime.now(timezone.utc):%Y-%m-%d} from clusters ({settings}).\n"
            "# Team review: rename (name), fix definitions and criteria, set keep: false to\n"
            "# drop a topic, merge_into: t05 to merge it into another one, notes in team_notes.\n")


def slug(name):
    """'Confirmed Vertical Body Motion' -> 'confirmed_vertical_body_motion'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def to_dimensions(topics):
    """Frozen topics -> coding_dimensions entries for the study config (stage 3).

    Only kept topics that are not merged into another one. No quotes, no unit ids:
    names, definitions and criteria only, safe to commit.
    """
    dims, skipped = [], []
    for t in topics:
        if not t.get("keep", True) or t.get("merge_into") or "error" in t:
            skipped.append(t["topic_id"])
            continue
        dims.append({"name": slug(t["name"]), "status": "draft", "topic_id": t["topic_id"],
                     "definition": t["definition"], "includes": list(t["include_if"]),
                     "excludes": list(t["exclude_if"])})
    names = [d["name"] for d in dims]
    if len(set(names)) < len(names):
        raise ValueError("two topics give the same dimension name: rename one")
    return dims, skipped


# ---------------------------------------------------------------- themes (higher level)

THEME_PROMPT = (Path(__file__).parent / "theme_prompt.txt").read_text(encoding="utf-8").strip()


class Theme(BaseModel):
    notes: str
    name: str
    definition: str
    coherent: bool


def topics_text(topic_ids, topics):
    """Lines "- name: definition", for the theme prompt. No quotes."""
    lines = [f"- {topics[t]['name']}: {topics[t].get('definition', '')}" for t in topic_ids]
    return "TOPICS (name: definition):\n" + "\n".join(lines)


def name_themes(themes, topics, chat, llm_cfg, log=print):
    """Name each theme from the names and definitions of its topics.

    topics: topic_id -> draft topic. A theme with one topic takes that topic's name and
    definition (no model call). Returns the themes with name, definition etc. added.
    """
    schema = ollama_schema(Theme)
    options = {"temperature": 0, "seed": llm_cfg.get("seed", 42),
               "num_ctx": llm_cfg["topics"]["num_ctx"]}
    named = []
    for n, th in enumerate(themes, 1):
        th = dict(th)
        if len(th["topic_ids"]) == 1:
            t = topics[th["topic_ids"][0]]
            th.update(name=t["name"], definition=t.get("definition", ""), coherent=True,
                      model_notes="one topic only: same name as the topic")
        else:
            res = chat([{"role": "system", "content": THEME_PROMPT},
                        {"role": "user", "content": topics_text(th["topic_ids"], topics)}],
                       format=schema, options=options)
            try:
                t = Theme.model_validate_json(res.content)
            except ValidationError as e:
                th.update(name="(error)", error=str(e).splitlines()[0])
            else:
                th.update(name=t.name, definition=t.definition, coherent=t.coherent,
                          model_notes=t.notes)
            log(f"[theme {n}/{len(themes)}] {th['theme_id']} ({len(th['topic_ids'])} topics) "
                f"{res.seconds or 0:.0f}s")
        th.update(keep=True, team_notes="")  # filled in by the team
        named.append(th)
    return named


def themes_table(themes, topics):
    """One row per topic, with its theme: for topics.csv. Names and counts only."""
    rows = []
    for th in themes:
        for tid in th["topic_ids"]:
            t = topics[tid]
            rows.append({"theme_id": th["theme_id"], "theme": th["name"],
                         "topic_id": tid, "topic": t["name"], "cluster_id": t["cluster_id"],
                         "n_units": t["n_units"], "n_participants": t["n_participants"],
                         "theme_units": th["n_units"],
                         "theme_participants": th["n_participants"]})
    return rows
