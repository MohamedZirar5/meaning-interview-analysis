"""Side by side review of one interview: question, answer, and the coding of every
variant (model x prompt version x run) that scored it.

Writes a self-contained HTML file under outputs/<study>/review/ (gitignored, contains
interview text: never commit or share it). The terminal summary only prints counts.
"""

from __future__ import annotations

import html
from collections import defaultdict
from itertools import combinations
from typing import Any

Variant = tuple[str, str, int]  # model, prompt_version, run


def variant_label(v: Variant) -> str:
    return f"{v[0]} · prompt {v[1][:6]} · run {v[2]}"


def collect(
    score_rows: list[dict[str, Any]],
    answer_ids: set[str],
    models: list[str] | None = None,
) -> tuple[list[Variant], dict[Variant, dict[str, dict[str, Any]]]]:
    """Variants that scored these answers (oldest first) and their rows by answer_id."""
    by_variant: dict[Variant, dict[str, dict[str, Any]]] = defaultdict(dict)
    first_seen: dict[Variant, str] = {}
    for r in score_rows:
        if r["answer_id"] not in answer_ids or (models and r["model"] not in models):
            continue
        v = (r["model"], r["prompt_version"], r["run"])
        by_variant[v][r["answer_id"]] = r  # latest row wins
        first_seen.setdefault(v, r["created"])
    variants = sorted(by_variant, key=lambda v: first_seen[v])
    return variants, dict(by_variant)


# ---------------------------------------------------------------- terminal stats (no text)


def stats_text(
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
) -> str:
    out = []
    for v in variants:
        rs = [r for r in rows[v].values() if r["codes"]]
        n_err = sum(1 for r in rows[v].values() if r["error"])
        n_warn = sum(len(r["warnings"]) for r in rows[v].values())
        secs = [r["seconds"] for r in rows[v].values() if r.get("seconds")]
        nonzero = {d: sum(r["codes"][d]["score"] > 0 for r in rs) for d in dims}
        out.append(
            f"{variant_label(v)}\n"
            f"  {len(rs)} scored, {n_err} errors, {n_warn} warnings, "
            f"{(sum(secs) / len(secs)) if secs else 0:.1f} s/answer\n"
            f"  answers with score > 0: {nonzero}"
        )
    for a, b in combinations(variants, 2):
        common = [i for i in rows[a] if i in rows[b] and rows[a][i]["codes"] and rows[b][i]["codes"]]
        if not common:
            continue
        same = {}
        for d in dims:
            sa = [rows[a][i]["codes"][d]["score"] for i in common]
            sb = [rows[b][i]["codes"][d]["score"] for i in common]
            exact = sum(x == y for x, y in zip(sa, sb))
            present = sum((x > 0) == (y > 0) for x, y in zip(sa, sb))
            same[d] = f"{exact}/{len(common)} same score, {present}/{len(common)} same present/absent"
        out.append(f"agreement  [{variant_label(a)}]  vs  [{variant_label(b)}]")
        out += [f"  {d}: {s}" for d, s in same.items()]
    return "\n".join(out)


# ---------------------------------------------------------------- HTML

_CSS = """
body{font:15px/1.45 -apple-system,system-ui,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#1d1d1f}
h1{font-size:20px} .muted{color:#6e6e73} .warn{color:#b25000}
.summary{background:#f5f5f7;border-radius:8px;padding:10px 14px;margin:8px 0}
.pair{border-top:1px solid #d2d2d7;padding:14px 0} .pair.filler{opacity:.45}
.q{color:#6e6e73;margin:4px 0} .a{margin:4px 0 10px}
table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:13px}
th,td{border:1px solid #e5e5ea;padding:6px 8px;vertical-align:top;text-align:left}
th{background:#fafafa;font-weight:600} td.dim{width:140px;font-weight:600}
tr.disagree td.dim{background:#fff4d6}
.s0{color:#8e8e93} .s1,.s2{background:#eef6ff} .s3,.s4{background:#d9ecff}
.score{font-weight:700} .quote{font-style:italic;margin:3px 0} .why{color:#6e6e73}
.qbad{color:#c00} label{user-select:none}
body.only-disagree .pair:not(.has-disagree){display:none}
"""


def _cell(row: dict[str, Any] | None, dim: str) -> str:
    if row is None:
        return '<td class="muted">not scored</td>'
    if row["error"]:
        return f'<td class="warn">error: {html.escape(row["error"])}</td>'
    c = row["codes"][dim]
    match = (row.get("quote_match") or {}).get(dim, "")
    warns = [w for w in row["warnings"] if w.startswith(f"{dim}:")]
    parts = [f'<div class="score">{c["score"]} · {html.escape(c["status"])}</div>']
    if c["quote"]:
        bad = "" if match in ("exact", "fuzzy") else " qbad"
        parts.append(f'<div class="quote{bad}">“{html.escape(c["quote"])}” '
                     f'<span class="muted">({match})</span></div>')
    parts.append(f'<div class="why">{html.escape(c["rationale"])}</div>')
    parts += [f'<div class="warn">⚠ {html.escape(w.split(": ", 1)[-1])}</div>' for w in warns]
    return f'<td class="s{c["score"]}">{"".join(parts)}</td>'


def review_html(
    interview_id: str,
    pairs: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
) -> str:
    h = [f"<!doctype html><meta charset=utf-8><title>review {html.escape(interview_id)}</title>",
         f"<style>{_CSS}</style>",
         f"<h1>Review: {html.escape(interview_id)}</h1>",
         '<p class="muted">Local only: contains interview text. Do not commit or share.</p>',
         ('<p><label><input type=checkbox onchange="document.body.classList.toggle('
          "'only-disagree',this.checked)\"> show only answers where the variants disagree"
          "</label></p>")]
    for s in summaries:
        h.append(f'<div class="summary"><b>Summary</b> <span class="muted">({html.escape(s["model"])}'
                 f' · prompt {s["prompt_version"][:6]})</span><br>{html.escape(s["summary"])}</div>')

    head = "".join(f"<th>{html.escape(variant_label(v))}</th>" for v in variants)
    for p in sorted(pairs, key=lambda p: p["index"]):
        h.append(_pair_html(p, variants, rows, dims, head))
    return "\n".join(h)


def _dimension_rows(
    aid: str,
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
) -> tuple[list[str], bool]:
    """One table row per dimension, and whether any dimension has different scores."""
    body, any_disagree = [], False
    for d in dims:
        scores = {rows[v][aid]["codes"][d]["score"] for v in variants
                  if aid in rows[v] and rows[v][aid]["codes"]}
        dis = len(scores) > 1
        any_disagree |= dis
        cells = "".join(_cell(rows[v].get(aid), d) for v in variants)
        body.append(f'<tr class="{"disagree" if dis else ""}"><td class="dim">{d}</td>{cells}</tr>')
    return body, any_disagree


def _pair_html(
    p: dict[str, Any],
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
    head: str,
) -> str:
    body, any_disagree = ([], False) if p["is_filler"] else _dimension_rows(
        p["answer_id"], variants, rows, dims)
    cls = "pair" + (" filler" if p["is_filler"] else "") + (" has-disagree" if any_disagree else "")
    h = [
        (f'<div class="{cls}"><div class="muted">#{p["index"]:03d}'
         f'{" · filler, not scored" if p["is_filler"] else ""}</div>'),
        f'<div class="q"><b>Q:</b> {html.escape(p["question"]) or "<i>(none)</i>"}</div>',
        f'<div class="a"><b>A:</b> {html.escape(p["answer"])}</div>',
    ]
    if body:
        h.append(f'<table><tr><th class="dim">dimension</th>{head}</tr>{"".join(body)}</table>')
    h.append("</div>")
    return "\n".join(h)
