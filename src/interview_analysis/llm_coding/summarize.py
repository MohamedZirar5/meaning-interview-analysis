"""Summaries.

Stage 2: one blind, neutral summary per interview (used as context when scoring).
After scoring: one short summary per interview and topic, for the export.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from interview_analysis.llm_coding.client import truncation_warning
from interview_analysis.llm_coding.io import append_jsonl, read_jsonl
from interview_analysis.llm_coding.prompts import (
    summary_prompt_version,
    summary_system_prompt,
    summary_user_prompt,
    topic_summary_prompt_version,
    topic_summary_system_prompt,
    topic_summary_user_prompt,
)


def group_by_interview(pairs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        groups[p["interview_id"]].append(p)
    for g in groups.values():
        g.sort(key=lambda p: p["index"])
    return dict(groups)


def summarize_interviews(
    pairs: list[dict[str, Any]],
    study: dict[str, Any],
    llm_cfg: dict[str, Any],
    chat: Any,
    out_path: Path,
    interview_ids: list[str] | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Summarize the interviews that don't have a summary yet. Returns how many were done."""
    version = summary_prompt_version(study, llm_cfg)
    model = chat.model
    done = {
        r["interview_id"]
        for r in read_jsonl(out_path)
        if r["prompt_version"] == version and r["model"] == model
    }
    digest = chat.model_digest()
    num_ctx = llm_cfg.get("summary", {}).get("num_ctx", 16384)
    max_out = llm_cfg.get("summary", {}).get("max_output_tokens", 800)
    system = summary_system_prompt(llm_cfg)

    todo = [
        (iid, ps)
        for iid, ps in group_by_interview(pairs).items()
        if iid not in done and (interview_ids is None or iid in interview_ids)
    ]
    for i, (iid, ps) in enumerate(todo, 1):
        res = chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": summary_user_prompt(ps, study)}],
            options={"temperature": 0, "seed": llm_cfg.get("seed", 42), "num_ctx": num_ctx,
                     "num_predict": max_out},
        )
        warnings = truncation_warning(res, num_ctx)
        if res.output_tokens is not None and res.output_tokens >= max_out:
            warnings.append(f"summary cut at {max_out} tokens (the model was probably looping)")
        append_jsonl(out_path, {
            "interview_id": iid,
            "summary": res.content.strip(),
            "model": model,
            "model_digest": digest,
            "prompt_version": version,
            "prompt_tokens": res.prompt_tokens,
            "seconds": res.seconds,
            "warnings": warnings,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        log(f"[summary {i}/{len(todo)}] {iid} {res.seconds or 0:.0f}s"
            + (f"  WARNING {warnings}" if warnings else ""))
    return len(todo)


def summarize_topics(
    found: dict[tuple[str, str], list[dict[str, Any]]],
    study: dict[str, Any],
    llm_cfg: dict[str, Any],
    chat: Any,
    out_path: Path,
    scores_version: str,
    log: Callable[[str], None] = print,
) -> int:
    """One short summary per interview and topic, from the answers that mention the topic.

    found: (interview_id, dimension) -> those answers (results.mentions). A summary is made
    again when the answers change (another scoring prompt, or a new run). Returns how many.
    """
    dims = {d["name"]: d for d in study.get("coding_dimensions", [])}
    model = chat.model
    done = {
        (r["interview_id"], r["topic"], tuple(r["answer_ids"]))
        for r in read_jsonl(out_path)
        if r["model"] == model and r["scores_version"] == scores_version
        and r["topic"] in dims and r["prompt_version"] == topic_summary_prompt_version(dims[r["topic"]], study)
    }
    todo = [(key, ps) for key, ps in sorted(found.items())
            if (*key, tuple(p["answer_id"] for p in ps)) not in done]
    digest = chat.model_digest() if todo else None
    num_ctx = llm_cfg.get("summary", {}).get("num_ctx", 16384)
    max_out = llm_cfg.get("summary", {}).get("max_output_tokens", 800)
    system = topic_summary_system_prompt()

    for i, ((iid, d), ps) in enumerate(todo, 1):
        res = chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": topic_summary_user_prompt(dims[d], ps, study)}],
            options={"temperature": 0, "seed": llm_cfg.get("seed", 42), "num_ctx": num_ctx,
                     "num_predict": max_out},
        )
        warnings = truncation_warning(res, num_ctx)
        if res.output_tokens is not None and res.output_tokens >= max_out:
            warnings.append(f"summary cut at {max_out} tokens (the model was probably looping)")
        append_jsonl(out_path, {
            "interview_id": iid,
            "topic": d,
            "answer_ids": [p["answer_id"] for p in ps],
            "summary": res.content.strip(),
            "model": model,
            "model_digest": digest,
            "prompt_version": topic_summary_prompt_version(dims[d], study),
            "scores_version": scores_version,
            "prompt_tokens": res.prompt_tokens,
            "seconds": res.seconds,
            "warnings": warnings,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        log(f"[topic summary {i}/{len(todo)}] {iid} {d} {res.seconds or 0:.0f}s"
            + (f"  WARNING {warnings}" if warnings else ""))
    return len(todo)


def load_topic_summaries(
    path: Path, model: str, study: dict[str, Any], scores_version: str
) -> dict[tuple[str, str, tuple[str, ...]], str]:
    """(interview_id, dimension, answer_ids) -> summary, for this model and scoring prompt."""
    dims = {d["name"]: d for d in study.get("coding_dimensions", [])}
    out = {}
    for r in read_jsonl(path):
        if (r["model"] == model and r["scores_version"] == scores_version and r["topic"] in dims
                and r["prompt_version"] == topic_summary_prompt_version(dims[r["topic"]], study)):
            out[(r["interview_id"], r["topic"], tuple(r["answer_ids"]))] = r["summary"]
    return out


def load_summaries(path: Path, model: str, prompt_version: str | None = None) -> dict[str, str]:
    """interview_id -> summary (latest one for this model / prompt version)."""
    out = {}
    for r in read_jsonl(path):
        if r["model"] == model and (prompt_version is None or r["prompt_version"] == prompt_version):
            out[r["interview_id"]] = r["summary"]
    return out
