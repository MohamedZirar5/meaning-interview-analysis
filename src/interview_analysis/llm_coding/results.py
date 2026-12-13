"""The coding results per interview and topic, from the answer codes of the main run.

A mention is an answer with a score > 0 whose quote is found in the answer. A score whose
quote isn't in the answer counts as 0 (the model made up its evidence), the same rule as
the validation and the condition comparison (notebooks 09 and 10).
"""

from __future__ import annotations

from typing import Any

from interview_analysis.llm_coding.quotes import quote_found
from interview_analysis.llm_coding.summarize import group_by_interview


def main_codes(
    scores: list[dict[str, Any]], model: str, prompt_version: str, dims: list[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """answer_id -> dimension -> {status, score, quote}, run 0 of this model and prompt.

    The latest row of an answer wins, rows that failed (no codes) are skipped.
    """
    out = {}
    for r in scores:
        if r["model"] != model or r["prompt_version"] != prompt_version or r["run"] != 0:
            continue
        if not r["codes"]:
            continue
        codes = {}
        for d in dims:
            code = r["codes"][d]
            if code["score"] > 0 and not quote_found(r["quote_match"][d]):
                code = {"status": "absent", "score": 0, "quote": ""}
            codes[d] = {"status": code["status"], "score": code["score"], "quote": code["quote"]}
        out[r["answer_id"]] = codes
    return out


def mentions(
    pairs: list[dict[str, Any]], codes: dict[str, dict[str, dict[str, Any]]], dims: list[str]
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(interview_id, dimension) -> the answers that mention it, in interview order."""
    out = {}
    for iid, ps in group_by_interview(pairs).items():
        for d in dims:
            found = [p for p in ps if p["answer_id"] in codes and codes[p["answer_id"]][d]["score"] > 0]
            if found:
                out[(iid, d)] = found
    return out


def topic_table(
    pairs: list[dict[str, Any]], codes: dict[str, dict[str, dict[str, Any]]], dims: list[str]
) -> list[dict[str, Any]]:
    """One row per interview and dimension: level, mentions, share and rank.

    level = the highest score (the strongest mention), share = % of the scored answers with
    a mention, rank = 1 for the interview where the dimension is strongest (level, then
    mentions, then share), only among the interviews that mention it.
    """
    rows = []
    for iid, ps in sorted(group_by_interview(pairs).items()):
        scored = [p for p in ps if not p["is_filler"] and p["answer_id"] in codes]
        first = ps[0]
        for d in dims:
            found = [(p, codes[p["answer_id"]][d]) for p in scored if codes[p["answer_id"]][d]["score"] > 0]
            # strongest mention, the longer quote when two have the same score
            best = max(found, key=lambda x: (x[1]["score"], len(x[1]["quote"])), default=None)
            rows.append({
                "interview": iid,
                "participant": first.get("participant"),
                "condition": first.get("condition"),
                "order": first.get("order"),
                "topic": d,
                "level": best[1]["score"] if best else 0,
                "mentions": len(found),
                "answers": len(scored),
                "share_pct": round(100 * len(found) / len(scored), 1) if scored else None,
                "rank": None,
                "best_quote": best[1]["quote"] if best else "",
                "best_answer_id": best[0]["answer_id"] if best else None,
            })
    for d in dims:
        ranked = sorted((r for r in rows if r["topic"] == d and r["mentions"]),
                        key=lambda r: (-r["level"], -r["mentions"], -(r["share_pct"] or 0),
                                       r["interview"]))
        for i, r in enumerate(ranked, 1):
            r["rank"] = i
    return rows
