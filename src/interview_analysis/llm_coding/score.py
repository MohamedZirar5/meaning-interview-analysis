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
    n_prev = ctx.get("previous_exchanges", 2)
    use_summary = ctx.get("use_interview_summary", True)
    threshold = scoring.get("fuzzy_quote_threshold", 0.9)
    model = chat.model

    done = {
        r["answer_id"]
        for r in read_jsonl(out_path)
        if r["run"] == run and r["prompt_version"] == version and r["model"] == model
    }

    todo = []
    for iid, ps in group_by_interview(pairs).items():
        if interview_ids is not None and iid not in interview_ids:
            continue
        for i, p in enumerate(ps):
            if p["is_filler"] or p["answer_id"] in done:
                continue
            if answer_ids is not None and p["answer_id"] not in answer_ids:
                continue
            todo.append((p, ps[max(0, i - n_prev):i] if n_prev else None))
    if limit is not None:
        todo = todo[:limit]
    if use_summary:
        missing = {p["interview_id"] for p, _ in todo} - set(summaries or {})
        if missing:
            raise RuntimeError(f"no summary for {len(missing)} interviews: run `summarize` first "
                               "(or set context.use_interview_summary: false)")

    digest = chat.model_digest()
    t_start = time.perf_counter()
    for n, (pair, previous) in enumerate(todo, 1):
        summary = summaries.get(pair["interview_id"]) if use_summary and summaries else None
        res = chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": scoring_user_prompt(pair, previous, summary, study)}],
            format=schema,
            options={"temperature": temperature, "seed": seed, "num_ctx": num_ctx,
                     "num_predict": max_out},
        )
        row: dict[str, Any] = {
            "answer_id": pair["answer_id"],
            "run": run,
            "model": model,
            "model_digest": digest,
            "prompt_version": version,
            "temperature": temperature,
            "seed": seed,
            "codes": None,
            "quote_match": None,
            "warnings": truncation_warning(res, num_ctx),
            "error": None,
            "raw": None,
            "prompt_tokens": res.prompt_tokens,
            "output_tokens": res.output_tokens,
            "seconds": res.seconds,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        try:
            codes = answer_model.model_validate_json(res.content).model_dump()
        except ValidationError as e:
            row["error"] = str(e).splitlines()[0]
            if res.output_tokens is not None and res.output_tokens >= max_out:
                row["error"] = f"output cut at {max_out} tokens (the model was probably looping)"
            row["raw"] = res.content  # stays local (outputs/ is gitignored)
        else:
            seen_answer = redact(pair["answer"], study)  # the text the model actually saw
            row["codes"] = codes
            row["quote_match"] = {
                d: check_quote(c["quote"], seen_answer, threshold) for d, c in codes.items()
            }
            for d, c in codes.items():
                row["warnings"] += consistency_warnings(d, c)
                if c["quote"].strip() and not quote_found(row["quote_match"][d]):
                    row["warnings"].append(f"{d}: quote not found in the answer")
        append_jsonl(out_path, row)

        elapsed = time.perf_counter() - t_start
        eta = elapsed / n * (len(todo) - n)
        log(f"[score run {run} {n}/{len(todo)}] {pair['answer_id']} "
            f"{res.seconds or 0:.1f}s  ETA {eta / 60:.0f} min"
            + ("  ERROR" if row["error"] else "")
            + (f"  {len(row['warnings'])} warning(s)" if row["warnings"] else ""))
    return len(todo)
