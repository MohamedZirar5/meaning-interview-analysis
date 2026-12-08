"""Stage 1: ask the model for the experience units of each answer.

One call per answer. The model gets a definition of what a unit is (prompt.txt),
never a list of topics. Each answer gives one line in units_raw.jsonl, so a run can
be stopped and started again.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from interview_analysis.llm_coding.client import truncation_warning
from interview_analysis.llm_coding.io import append_jsonl, read_jsonl
from interview_analysis.llm_coding.prompts import redact
from interview_analysis.llm_coding.quotes import check_quote, normalize, quote_found
from interview_analysis.llm_coding.schema import ollama_schema
from interview_analysis.llm_coding.summarize import group_by_interview

SYSTEM_PROMPT = (Path(__file__).parent / "prompt.txt").read_text(encoding="utf-8").strip()
PROMPT_NAME = "v3"  # change it when you edit prompt.txt, USER_PROMPT or user_prompt()
# v2: rule 4 reworded (v1 gave up too fast on long answers), short "questions" handled
# v3: "notes" field before the units, so the model reads the answer before it can
#     close an empty list (v2 still answered some long answers with [] in ~1.5 s)

# an interviewer turn this short ("No worries", "Yes, please elaborate") is not the real
# question: the participant is going on about an earlier one, which we show as well
SHORT_QUESTION = 6  # words

USER_PROMPT = """INTERVIEW SUMMARY (context only):
{summary}

PREVIOUS EXCHANGES (context only):
{previous}

CURRENT QUESTION:
Interviewer: {question}

ANSWER TO ANALYSE:
Participant: {answer}"""


# what the model must return (sent to Ollama as a JSON schema)
class Unit(BaseModel):
    quote: str  # first, so the model picks the evidence before naming it
    label: str
    description: str
    status: Literal["lived", "hypothetical", "denied"]
    prompted: bool
    valence: Literal["positive", "negative", "neutral", "mixed"]
    kind: Literal["perception", "body", "emotion", "thought", "action", "evaluation", "comparison"]


class Answer(BaseModel):
    notes: str  # first: what the answer talks about, written before the units
    units: list[Unit]


def user_prompt(pair, previous, summary, study, earlier_question=None):
    # everything goes through redact() so the model never sees the condition
    question = redact(pair["question"], study) or "(nothing)"
    if earlier_question:
        question += ("\n(Only a short prompt to go on. The question the participant is "
                     f'still answering was: "{redact(earlier_question, study)}")')
    prev = "\n".join(
        f"Interviewer: {redact(p['question'], study) or '(nothing)'}\n"
        f"Participant: {redact(p['answer'], study)}"
        for p in previous
    )
    return USER_PROMPT.format(
        summary=summary or "(none)",
        previous=prev or "(none, this is the start of the interview)",
        question=question,
        answer=redact(pair["answer"], study),
    )


def context_settings(llm_cfg):
    """What the extraction sees besides the answer: `topics.context`, else the shared `context`.

    The scoring turned its context off (notebooks/05_mohamed_prompt-ablation.ipynb), the
    extraction was tuned with it, so it has its own and the two don't change each other.
    """
    return {**llm_cfg.get("context", {}), **(llm_cfg.get("topics", {}).get("context") or {})}


def prompt_version(study, llm_cfg):
    """Short hash of everything that changes what the model sees."""
    ctx = context_settings(llm_cfg)
    parts = [PROMPT_NAME, SYSTEM_PROMPT, USER_PROMPT, str(ctx.get("previous_exchanges")),
             str(ctx.get("use_interview_summary")), str(study.get("blind")),
             json.dumps(ollama_schema(Answer), sort_keys=True), str(SHORT_QUESTION)]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:10]


def earlier_question(answers, i):
    """If the question of answers[i] is a short phrase, the last real question before it."""
    if len(answers[i]["question"].split()) > SHORT_QUESTION:
        return None
    for p in reversed(answers[:i]):
        if len(p["question"].split()) > SHORT_QUESTION:
            return p["question"]
    return None


def check_unit(unit, answer, question, threshold):
    """Check the quote (sets unit["quote_match"]) and return a list of warnings."""
    unit["quote_match"] = check_quote(unit["quote"], answer, threshold)
    warnings = []
    if not quote_found(unit["quote_match"]):
        warnings.append(f"'{unit['label']}': quote {unit['quote_match']}")
    # a label made only of the interviewer's words: the model probably named the question
    label_words = [w for w in normalize(unit["label"]).split() if len(w) > 3]
    question_words = set(normalize(question).split())
    if label_words and all(w in question_words for w in label_words) and not unit["prompted"]:
        warnings.append(f"'{unit['label']}': label copies the question but prompted=false")
    return warnings


def extract(pairs, study, llm_cfg, chat, out_path, summaries,
            run=0, interview_ids=None, answer_ids=None, limit=None, log=print):
    """Process the answers that are not done yet. Returns how many were done now."""
    cfg = llm_cfg["topics"]
    ctx = context_settings(llm_cfg)
    n_prev = ctx["previous_exchanges"]
    use_summary = ctx["use_interview_summary"]
    version = prompt_version(study, llm_cfg)
    # run 0 = main run; runs 1, 2... = stability runs with another seed and temperature
    seed = llm_cfg["seed"] + run
    temperature = llm_cfg["temperature"] if run == 0 else llm_cfg["stability"]["temperature"]

    done = {r["answer_id"] for r in read_jsonl(out_path)
            if r["model"] == chat.model and r["prompt_version"] == version and r["run"] == run}
    todo = []
    for iid, answers in group_by_interview(pairs).items():
        if interview_ids and iid not in interview_ids:
            continue
        for i, p in enumerate(answers):
            if answer_ids and p["answer_id"] not in answer_ids:
                continue  # still used as context for the others
            if not p["is_filler"] and p["answer_id"] not in done:
                todo.append((p, answers[max(0, i - n_prev):i], earlier_question(answers, i)))
    todo = todo[:limit]

    missing = {p["interview_id"] for p, _, _ in todo} - set(summaries)
    if use_summary and missing:
        raise RuntimeError(
            f"no summary made by {chat.model} for {len(missing)} interviews. Run first:\n"
            f"python -m interview_analysis.llm_coding summarize --model {chat.model} "
            "(with the same --interview / --limit-interviews)")

    schema = ollama_schema(Answer)
    digest = chat.model_digest()
    start = time.perf_counter()
    for n, (pair, previous, earlier) in enumerate(todo, 1):
        summary = summaries.get(pair["interview_id"]) if use_summary else None
        res = chat(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": user_prompt(pair, previous, summary, study, earlier)}],
            format=schema,
            options={"temperature": temperature, "seed": seed, "num_ctx": cfg["num_ctx"]},
        )
        row = {
            "answer_id": pair["answer_id"], "run": run, "model": chat.model,
            "model_digest": digest, "prompt_name": PROMPT_NAME, "prompt_version": version,
            "temperature": temperature, "seed": seed,
            "units": None, "warnings": truncation_warning(res, cfg["num_ctx"]),
            "error": None, "raw": None,
            "prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens,
            "seconds": res.seconds,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        try:
            output = Answer.model_validate_json(res.content)
        except ValidationError as e:
            row["error"] = str(e).splitlines()[0]
            row["raw"] = res.content
        else:
            units = output.model_dump()["units"]
            row["notes"] = output.notes
            # check against the text the model actually saw (redacted)
            answer = redact(pair["answer"], study)
            question = redact(pair["question"], study)
            for u in units:
                row["warnings"] += check_unit(u, answer, question, cfg["fuzzy_quote_threshold"])
            row["units"] = units
        append_jsonl(out_path, row)

        eta = (time.perf_counter() - start) / n * (len(todo) - n)
        result = "ERROR" if row["error"] else f"{len(row['units'])} unit(s)"
        log(f"[extract run {run} {n}/{len(todo)}] {pair['answer_id']} "
            f"{res.seconds or 0:.1f}s  ETA {eta / 60:.0f} min  {result}")
    return len(todo)


def latest_rows(rows, model, run, version):
    """The last row of each answer for this model / run / prompt version."""
    latest = {}
    for r in rows:
        if r["model"] == model and r["run"] == run and r["prompt_version"] == version:
            latest[r["answer_id"]] = r
    return list(latest.values())


def load_units(rows, pairs, keep_unfound=False):
    """One dict per unit, with the answer's info (condition, order...) joined back.

    Units whose quote is not in the answer are dropped, unless keep_unfound.
    """
    info = {p["answer_id"]: p for p in pairs}
    units = []
    for r in rows:
        if r["error"] or r["answer_id"] not in info:
            continue
        p = info[r["answer_id"]]
        for i, u in enumerate(r["units"]):
            if keep_unfound or quote_found(u["quote_match"]):
                units.append({
                    "unit_id": f"{r['answer_id']}/{i:02d}",
                    "answer_id": r["answer_id"],
                    "interview_id": p["interview_id"],
                    "participant": p["participant"],
                    "condition": p["condition"],
                    "order": p["order"],
                    "index": p["index"],
                    **u,
                })
    return units


def stats(rows):
    """Counts only (no interview text), safe to paste anywhere."""
    if not rows:
        return "no rows"
    ok = [r for r in rows if not r["error"]]
    units = [u for r in ok for u in r["units"]]
    lines = [
        f"answers: {len(rows)} ({len(rows) - len(ok)} errors)",
        (f"units: {len(units)} ({len(units) / max(1, len(ok)):.1f} per answer, "
        f"{sum(not r['units'] for r in ok)} answers with none)"),
    ]
    if units:
        found = sum(quote_found(u["quote_match"]) for u in units)
        lines.append(f"quote found: {found}/{len(units)} ({100 * found / len(units):.0f}%)")
        for key in ["quote_match", "status", "prompted", "valence", "kind"]:
            counts = Counter(str(u[key]) for u in units).most_common()
            lines.append(f"{key}: " + ", ".join(f"{k} {v}" for k, v in counts))
    secs = [r["seconds"] for r in rows if r["seconds"]]
    if secs:
        lines.append(f"time per answer: mean {sum(secs) / len(secs):.1f}s, max {max(secs):.1f}s")
    lines.append(f"warnings: {sum(len(r['warnings']) for r in rows)}")
    return "\n".join(lines)


def mean_seconds(rows):
    """Mean time per answer; rows without a time (None) are left out."""
    secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
    return sum(secs) / len(secs) if secs else float("nan")


def compare(rows, words, groups=None):
    """Counts per prompt version, on the answers every version has done. No text.

    words = {answer_id: number of words}; groups = {answer_id: group name} (optional).
    """
    by_version = {}
    for r in rows:
        if not r["error"]:
            name = r.get("prompt_name", "v?") + " " + r["prompt_version"][:6]
            by_version.setdefault(name, {})[r["answer_id"]] = r
    if not by_version:
        return "no rows"
    common = set.intersection(*(set(v) for v in by_version.values()))
    groups = groups or {a: "all" for a in common}
    lines = []
    for group in sorted({groups[a] for a in common if a in groups}):
        ids = [a for a in common if groups.get(a) == group]
        lines.append(f"{group}: {len(ids)} answers")
        lines.append("  version            units  empty  long empty  quotes found  s/answer")
        for name, done in sorted(by_version.items()):
            units = [u for a in ids for u in done[a]["units"]]
            long_ids = [a for a in ids if words[a] >= 30]
            found = sum(quote_found(u["quote_match"]) for u in units)
            lines.append(
                f"  {name:<17} {len(units):>6}  {sum(not done[a]['units'] for a in ids):>5}"
                f"  {sum(not done[a]['units'] for a in long_ids):>4}/{len(long_ids):<5}"
                f"  {found:>5}/{len(units):<6}"
                f"  {mean_seconds([done[a] for a in ids]):>8.1f}")
    return "\n".join(lines)
