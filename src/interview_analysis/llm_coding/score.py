"""Stage 3: score every answer on all dimensions in one call.

Each output line = one answer x one run, with provenance (model + digest, prompt
version, seed, temperature) and checks (quote match, consistency, truncation).
The condition is NOT written here: join with qa_pairs.jsonl on answer_id afterwards.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from interview_analysis.llm_coding.client import truncation_warning
from interview_analysis.llm_coding.io import append_jsonl, read_jsonl
from interview_analysis.llm_coding.prompts import (
    dimension_names,
    earlier_question,
    redact,
    scoring_prompt_version,
    scoring_system_prompt,
    scoring_user_prompt,
)
from interview_analysis.llm_coding.quotes import check_quote, quote_found
from interview_analysis.llm_coding.schema import (
    DEFAULT_STATUSES,
    build_answer_model,
    consistency_warnings,
    ollama_schema,
)
from interview_analysis.llm_coding.summarize import group_by_interview

# output tokens one dimension costs (quote, rationale, status, score): median 45, 95th
# percentile 67 with qwen2.5:7b on 156 answers (notebooks/05_mohamed_prompt-ablation.ipynb)
TOKENS_PER_DIMENSION = 70


def check_output_budget(n_dims: int, max_out: int) -> None:
    """Stop before a run where every answer would be cut at max_output_tokens."""
    needed = n_dims * TOKENS_PER_DIMENSION
    if needed > max_out:
        raise ValueError(
            f"{n_dims} dimensions need about {needed} output tokens per answer, more than "
            f"scoring.max_output_tokens ({max_out}): every answer would be cut. Keep fewer "
            f"dimensions (each one also needs human coding), or raise max_output_tokens.")


def run_settings(llm_cfg: dict[str, Any], run: int) -> tuple[float, int]:
    """Run 0 = main deterministic run; runs 1..n = stability runs (other seed, temperature)."""
    seed = llm_cfg.get("seed", 42) + run
    if run == 0:
        return llm_cfg.get("temperature", 0), seed
    return llm_cfg.get("stability", {}).get("temperature", 0.3), seed


def score_answers(
    pairs: list[dict[str, Any]],
    study: dict[str, Any],
    llm_cfg: dict[str, Any],
    chat: Any,
    out_path: Path,
    summaries: dict[str, str] | None = None,
    run: int = 0,
    answer_ids: set[str] | None = None,
    interview_ids: list[str] | None = None,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Score the answers not scored yet (for this model / prompt / run). Returns how many."""
    scoring = llm_cfg.get("scoring", {})
    ctx = llm_cfg.get("context", {})
    dims = dimension_names(study)
    if not dims:
        raise ValueError("no coding_dimensions in the study config")
    answer_model = build_answer_model(dims, scoring.get("status", DEFAULT_STATUSES),
                                      scoring.get("scale", (0, 4)),
                                      scoring.get("reasoning_first", True))
    schema = ollama_schema(answer_model)
    system = scoring_system_prompt(study, llm_cfg)
    version = scoring_prompt_version(study, llm_cfg)
    temperature, seed = run_settings(llm_cfg, run)
    num_ctx = scoring.get("num_ctx", 8192)
    max_out = scoring.get("max_output_tokens", 1500)
    check_output_budget(len(dims), max_out)
    n_prev = ctx.get("previous_exchanges", 2)
    use_summary = ctx.get("use_interview_summary", True)
    threshold = scoring.get("fuzzy_quote_threshold", 0.9)
    model = chat.model

    done = {
        r["answer_id"]
        for r in read_jsonl(out_path)
        if r["run"] == run and r["prompt_version"] == version and r["model"] == model
    }

    todo = _todo(pairs, done, n_prev, answer_ids, interview_ids,
                 ctx.get("short_question_words") or 0)
    if limit is not None:
        todo = todo[:limit]
    if use_summary:
        _check_summaries(todo, summaries)

    provenance = {"run": run, "model": model, "model_digest": chat.model_digest(),
                  "prompt_version": version, "temperature": temperature, "seed": seed}
    t_start = time.perf_counter()
    for n, (pair, previous, earlier) in enumerate(todo, 1):
        summary = summaries.get(pair["interview_id"]) if use_summary and summaries else None
        res = chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": scoring_user_prompt(pair, previous, summary, study, earlier)}],
            format=schema,
            options={"temperature": temperature, "seed": seed, "num_ctx": num_ctx,
                     "num_predict": max_out},
        )
        row = {"answer_id": pair["answer_id"], **provenance,
               **_check_reply(res.content, answer_model, redact(pair["answer"], study), threshold)}
        row["warnings"] = truncation_warning(res, num_ctx) + row["warnings"]
        if row["error"] and res.output_tokens is not None and res.output_tokens >= max_out:
            row["error"] = f"output cut at {max_out} tokens (the model was probably looping)"
        row.update({"prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens,
                    "seconds": res.seconds,
                    "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        append_jsonl(out_path, row)

        eta = (time.perf_counter() - t_start) / n * (len(todo) - n)
        log(f"[score run {run} {n}/{len(todo)}] {_progress(row, eta)}")
    return len(todo)


def _check_summaries(todo: list[tuple[dict[str, Any], Any, Any]],
                     summaries: dict[str, str] | None) -> None:
    missing = {p["interview_id"] for p, *_ in todo} - set(summaries or {})
    if missing:
        raise RuntimeError(f"no summary for {len(missing)} interviews: run `summarize` first "
                           "(or set context.use_interview_summary: false)")


def _progress(row: dict[str, Any], eta: float) -> str:
    line = f"{row['answer_id']} {row['seconds'] or 0:.1f}s  ETA {eta / 60:.0f} min"
    if row["error"]:
        line += "  ERROR"
    if row["warnings"]:
        line += f"  {len(row['warnings'])} warning(s)"
    return line


def _todo(
    pairs: list[dict[str, Any]],
    done: set[str],
    n_prev: int,
    answer_ids: set[str] | None,
    interview_ids: list[str] | None,
    short_question_words: int = 0,
) -> list[tuple[dict[str, Any], list[dict[str, Any]] | None, str | None]]:
    """Answers still to score, each with its previous exchanges and, if its question is
    short, the earlier question it answers (None when off)."""
    todo = []
    for iid, ps in group_by_interview(pairs).items():
        if interview_ids is not None and iid not in interview_ids:
            continue
        for i, p in enumerate(ps):
            wanted = answer_ids is None or p["answer_id"] in answer_ids
            if wanted and not p["is_filler"] and p["answer_id"] not in done:
                # None: the context is left out on purpose (not the start of the interview)
                previous = ps[max(0, i - n_prev):i] if n_prev else None
                todo.append((p, previous, earlier_question(ps, i, short_question_words)))
    return todo


def _check_reply(
    content: str, answer_model: Any, seen_answer: str, threshold: float
) -> dict[str, Any]:
    """Parse the model's JSON and run the checks. seen_answer = the answer as the model saw it."""
    try:
        codes = answer_model.model_validate_json(content).model_dump()
    except ValidationError as e:
        # raw stays local (outputs/ is gitignored)
        return {"codes": None, "quote_match": None, "warnings": [],
                "error": str(e).splitlines()[0], "raw": content}
    quote_match = {d: check_quote(c["quote"], seen_answer, threshold) for d, c in codes.items()}
    warnings = []
    for d, c in codes.items():
        warnings += consistency_warnings(d, c)
        if c["quote"].strip() and not quote_found(quote_match[d]):
            warnings.append(f"{d}: quote not found in the answer")
    return {"codes": codes, "quote_match": quote_match, "warnings": warnings,
            "error": None, "raw": None}
