"""Excel file with the coding results, for people who don't use Python.

Each tab is one plain table (headers in the first row, one row per thing, numbers stored as
numbers, no merged cells), so a chart or a pivot table takes a few clicks:
- interviews: one row per interview and topic (level, mentions, share, rank, summary, quote)
- answers: one row per answer, with the score of each topic and the quotes
- README: how the numbers were made, the human validation, the codebook

It contains interview text, so it stays local (outputs/ is gitignored).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from interview_analysis.llm_coding.prompts import render_codebook
from interview_analysis.llm_coding.summarize import group_by_interview

META = ["participant", "condition", "order"]
NOT_MENTIONED = "not mentioned"
TEXT_COLUMNS = {"question", "answer", "summary", "best_quote", "quotes"}
MAX_CELL = 32000  # Excel's limit is 32,767 characters


def interviews_sheet(
    table: list[dict[str, Any]],
    found: dict[tuple[str, str], list[dict[str, Any]]],
    summaries: dict[tuple[str, str, tuple[str, ...]], str],
) -> list[dict[str, Any]]:
    """The rows of results.topic_table, with the summary of each topic (empty if missing)."""
    rows = []
    for r in table:
        key = (r["interview"], r["topic"])
        if not r["mentions"]:
            summary = NOT_MENTIONED
        else:
            ids = tuple(p["answer_id"] for p in found.get(key, []))
            summary = summaries.get((*key, ids), "")
        rows.append({
            **{c: r[c] for c in ["interview", *META, "topic", "level", "mentions", "answers",
                                 "share_pct", "rank"]},
            "summary": summary,
            "best_quote": r["best_quote"],
            "best_answer_id": r["best_answer_id"],
        })
    return rows


def answers_sheet(
    pairs: list[dict[str, Any]], codes: dict[str, dict[str, dict[str, Any]]], dims: list[str]
) -> list[dict[str, Any]]:
    """One row per answer (fillers left out), the score of each topic, empty if not scored."""
    rows = []
    for iid, ps in sorted(group_by_interview(pairs).items()):
        for p in ps:
            if p["is_filler"]:
                continue
            c = codes.get(p["answer_id"])
            rows.append({
                "interview": iid,
                **{m: p.get(m) for m in META},
                "answer_id": p["answer_id"],
                "question": p["question"],
                "answer": p["answer"],
                **{d: c[d]["score"] if c else None for d in dims},
                "quotes": " | ".join(f"{d}: {c[d]['quote']}" for d in dims if c and c[d]["score"] > 0),
            })
    return rows


def readme_lines(
    study: dict[str, Any], llm_cfg: dict[str, Any], info: dict[str, Any],
    decision: list[dict[str, str]] | None,
) -> list[str]:
    lo, hi = llm_cfg.get("scoring", {}).get("scale", [0, 4])
    pivot = ("topic in rows, condition in columns, average of level" if study.get("conditions")
             else "topic in rows, average of level")
    lines = [
        f"Coding results: {study['name']}",
        "",
        f"Made with: {info['command']}",
        f"Date: {info['created']}",
        (f"Model: {info['model']} ({info['model_digest']}), scoring prompt version "
        f"{info['prompt_version']}, main run (temperature 0)"),
        f"Data: {info['n_interviews']} interviews, {info['n_scored']} answers scored"
        + (f", {info['n_not_scored']} not scored (the model's output could not be read)"
           if info["n_not_scored"] else ""),
        "",
        "TABS",
        ("interviews: one row per interview and topic. The main tab, to filter, sort and plot "
        f"(Insert > PivotTable: {pivot})."),
        ("answers: one row per answer, the score of each topic and the quotes. To check where a "
        "number comes from."),
        "",
        "HOW THE NUMBERS ARE MADE",
        (f"Each answer is scored on each topic by the model, from {lo} (not there) to {hi} "
        "(intense or central), with a quote from the answer as evidence (codebook below)."),
        ("A mention is an answer with a score above 0 whose quote is really in the answer. A "
        "score whose quote isn't in the answer counts as 0: the model made up its evidence."),
        (f"level ({lo}-{hi}): the strongest mention of the topic in the interview, the same scale "
        "as the codebook."),
        "mentions: how many answers mention the topic. answers: how many answers were scored.",
        "share_pct: mentions / answers x 100, to compare interviews of different lengths.",
        ("rank: 1 = the interview where the topic is strongest (level, then mentions, then "
        "share), per topic. Filter rank <= 3 to get the top 3 of each topic."),
        ("summary: written by the model from the answers that mention the topic, and only those. "
        "Not checked by a human: compare it with the answers before using it. To quote a "
        "participant, use best_quote, their own words."),
        ("best_quote / best_answer_id: the quote of the strongest mention and its answer (see "
        "the answers tab)."),
        "",
        "HUMAN VALIDATION",
    ]
    if decision:
        lines.append("The model's scores compared with hand coding of the same answers, per "
                     "topic (weighted kappa, 1 = perfect agreement, 0 = chance):")
        lines += [f"{r['dimension']}: {r['decision']} (humans {r['humans']}, model {r['model']})"
                  for r in decision]
    else:
        lines.append("Not done yet: the scores have not been compared with hand coding.")
    lines += ["", "CODEBOOK (the text the model was given)", ""]
    lines += render_codebook(study, llm_cfg.get("scoring", {}).get("status")).splitlines()
    return lines


def read_decision(path: Path) -> list[dict[str, str]] | None:
    """The decision per topic of the validation (notebook 09), if it was made."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _cell(value: Any) -> Any:
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str):
        value = ILLEGAL_CHARACTERS_RE.sub("", value)[:MAX_CELL]
        if value.startswith("="):  # else Excel reads it as a formula
            value = " " + value
    return value


def _fill_table(ws: Any, rows: list[dict[str, Any]]) -> None:
    """One plain table: bold headers, filters, the first row frozen, long text wrapped."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    # a column empty everywhere (no condition in this study, say) is left out
    cols = [c for c in (rows[0] if rows else []) if any(_cell(r[c]) is not None for r in rows)]
    ws.append(cols)
    for r in rows:
        ws.append([_cell(r[c]) for c in cols])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for i, c in enumerate(cols, 1):
        letter = get_column_letter(i)
        if c not in TEXT_COLUMNS:
            ws.column_dimensions[letter].width = max(len(c) + 4, 12)
            continue
        ws.column_dimensions[letter].width = 60
        for cell in ws[letter][1:]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")


def write_excel(path: Path, sheets: dict[str, list[dict[str, Any]]], readme: list[str]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        _fill_table(wb.create_sheet(name), rows)
    ws = wb.create_sheet("README")
    for line in readme:
        ws.append([_cell(line)])
    ws["A1"].font = Font(bold=True, size=14)
    ws.column_dimensions["A"].width = 120
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
