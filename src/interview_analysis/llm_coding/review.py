"""Side by side review of one or more interviews (by default the pilot interviews of the
study yaml): question, answer, and the coding of every variant (model x prompt version
x run) that scored them. This is what we use to tune the prompt.

Writes a self-contained HTML file under outputs/<study>/review/ (gitignored, contains
interview text: never commit or share it). The terminal summary only prints counts.
"""

from __future__ import annotations

import html
from collections import defaultdict
from itertools import combinations
from typing import Any

from interview_analysis.llm_coding.prompts import redact

Variant = tuple[str, str, int]  # model, prompt_version, run


def variant_label(v: Variant, names: dict[str, str] | None = None) -> str:
    """names: prompt_version -> experiment name (baseline, zero_shot...), if known."""
    name = (names or {}).get(v[1])
    return f"{v[0]} · {name + ' ' if name else ''}prompt {v[1][:6]} · run {v[2]}"


def collect(
    score_rows: list[dict[str, Any]],
    answer_ids: set[str],
    models: list[str] | None = None,
    dims: list[str] | None = None,
) -> tuple[list[Variant], dict[Variant, dict[str, dict[str, Any]]]]:
    """Variants that scored these answers (oldest first) and their rows by answer_id.

    With dims, a variant scored with other dimensions (an older codebook) is left out: its
    scores don't fit in these columns.
    """
    by_variant: dict[Variant, dict[str, dict[str, Any]]] = defaultdict(dict)
    first_seen: dict[Variant, str] = {}
    for r in score_rows:
        if r["answer_id"] not in answer_ids or (models and r["model"] not in models):
            continue
        v = (r["model"], r["prompt_version"], r["run"])
        by_variant[v][r["answer_id"]] = r  # latest row wins
        first_seen.setdefault(v, r["created"])
    if dims:
        by_variant = defaultdict(dict, {
            v: rs for v, rs in by_variant.items()
            if all(set(dims) <= set(r["codes"]) for r in rs.values() if r["codes"])})
    variants = sorted(by_variant, key=lambda v: first_seen[v])
    return variants, dict(by_variant)


# ---------------------------------------------------------------- terminal stats (no text)


def stats_text(
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
    names: dict[str, str] | None = None,
) -> str:
    out = []
    for v in variants:
        rs = [r for r in rows[v].values() if r["codes"]]
        n_err = sum(1 for r in rows[v].values() if r["error"])
        n_warn = sum(len(r["warnings"]) for r in rows[v].values())
        secs = [r["seconds"] for r in rows[v].values() if r.get("seconds")]
        nonzero = {d: sum(r["codes"][d]["score"] > 0 for r in rs) for d in dims}
        out.append(
            f"{variant_label(v, names)}\n"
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
        out.append(f"agreement  [{variant_label(a, names)}]  vs  [{variant_label(b, names)}]")
        out += [f"  {d}: {s}" for d, s in same.items()]
    return "\n".join(out)


# ---------------------------------------------------------------- HTML

_CSS = """
body{font:15px/1.45 -apple-system,system-ui,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#1d1d1f}
h1{font-size:20px} h2{font-size:17px;margin-top:32px} .muted{color:#6e6e73} .warn{color:#b25000}
.summary{background:#f5f5f7;border-radius:8px;padding:10px 14px;margin:8px 0}
.controls{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #d2d2d7;z-index:1}
.controls label{margin-right:18px}
.pair{border-top:1px solid #d2d2d7;padding:14px 0} .pair.filler{opacity:.45}
.q{color:#6e6e73;margin:4px 0} .a{margin:4px 0 10px} details{font-size:13px;margin:0 0 8px}
table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:13px}
table.counts{width:auto;table-layout:auto;margin:8px 0 16px} table.counts td{text-align:right}
table.counts td:first-child{text-align:left}
th,td{border:1px solid #e5e5ea;padding:6px 8px;vertical-align:top;text-align:left}
th{background:#fafafa;font-weight:600} td.dim{width:140px;font-weight:600}
tr.disagree td.dim{background:#fff4d6}
.s0{color:#8e8e93} .s1,.s2{background:#eef6ff} .s3,.s4{background:#d9ecff}
.score{font-weight:700} .quote{font-style:italic;margin:3px 0} .why{color:#6e6e73}
.qbad{color:#c00} label{user-select:none}
"""

# hides the dimension rows that are not selected, then the answers with nothing left to show
_JS = """
function applyFilters(){
  const dim = document.getElementById('dim').value;
  const onlyDis = document.getElementById('only-disagree').checked;
  const onlyFound = document.getElementById('only-found').checked;
  document.querySelectorAll('.pair').forEach(p => {
    let dis = false, found = false;
    p.querySelectorAll('tr[data-dim]').forEach(r => {
      const show = !dim || r.dataset.dim === dim;
      r.hidden = !show;
      if (show) { dis ||= r.classList.contains('disagree'); found ||= r.classList.contains('found'); }
    });
    p.hidden = (onlyDis && !dis) || (onlyFound && !found);
  });
}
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


def _scores(
    aid: str, dim: str, variants: list[Variant], rows: dict[Variant, dict[str, dict[str, Any]]]
) -> list[int]:
    return [rows[v][aid]["codes"][dim]["score"] for v in variants
            if aid in rows[v] and rows[v][aid]["codes"]]


def _counts_html(
    interviews: dict[str, list[dict[str, Any]]],
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
    names: dict[str, str] | None = None,
) -> str:
    """Counts at the top of the page: per variant, then per interview (links to the sections)."""
    ids = [p["answer_id"] for ps in interviews.values() for p in ps if not p["is_filler"]]
    dim_head = "".join(f"<th>{html.escape(d)}</th>" for d in dims)
    h = ["<h2>Counts</h2>", '<p class="muted">Answers with a score &gt; 0, per dimension.</p>',
         (f"<table class=counts><tr><th>variant</th><th>scored</th><th>errors</th>"
          f"<th>warnings</th>{dim_head}</tr>")]
    for v in variants:
        rs = [rows[v][i] for i in ids if i in rows[v]]
        ok = [r for r in rs if r["codes"]]
        n_found = "".join(f"<td>{sum(r['codes'][d]['score'] > 0 for r in ok)}</td>" for d in dims)
        h.append(f"<tr><td>{html.escape(variant_label(v, names))}</td><td>{len(ok)}/{len(ids)}</td>"
                 f"<td>{sum(1 for r in rs if r['error'])}</td>"
                 f"<td>{sum(len(r['warnings']) for r in rs)}</td>{n_found}</tr>")
    if len(variants) > 1:
        n_dis = "".join(f"<td>{sum(len(set(_scores(i, d, variants, rows))) > 1 for i in ids)}</td>"
                        for d in dims)
        h.append(f'<tr><td><b>variants disagree</b></td><td colspan=3></td>{n_dis}</tr>')
    h.append("</table>")

    if len(interviews) > 1:
        h.append("<table class=counts><tr><th>interview</th><th>answers to score</th>"
                 "<th>score &gt; 0 somewhere</th><th>variants disagree</th></tr>")
        for iid, ps in interviews.items():
            own = [p["answer_id"] for p in ps if not p["is_filler"]]
            found = sum(any(s > 0 for d in dims for s in _scores(i, d, variants, rows)) for i in own)
            dis = sum(any(len(set(_scores(i, d, variants, rows))) > 1 for d in dims) for i in own)
            h.append(f'<tr><td><a href="#{html.escape(iid)}">{html.escape(iid)}</a></td>'
                     f"<td>{len(own)}</td><td>{found}</td><td>{dis}</td></tr>")
        h.append("</table>")
    return "\n".join(h)


def _text_html(label: str, original: str, seen: str, css: str) -> str:
    """The text as the model saw it (redacted), the original only if it differs."""
    out = f'<div class="{css}"><b>{label}:</b> {html.escape(seen) or "<i>(none)</i>"}</div>'
    if seen != original:
        out += f"<details><summary class=muted>original</summary>{html.escape(original)}</details>"
    return out


def review_html(
    title: str,
    interviews: dict[str, list[dict[str, Any]]],
    summaries: list[dict[str, Any]],
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
    study: dict[str, Any],
    names: dict[str, str] | None = None,
) -> str:
    """One page for several interviews: counts, filters, then every answer with its codes.

    `interviews` maps interview_id -> its Q/A pairs, in the order of the page.
    """
    options = "".join(f'<option value="{html.escape(d)}">{html.escape(d)}</option>' for d in dims)
    h = [f"<!doctype html><meta charset=utf-8><title>review {html.escape(title)}</title>",
         f"<style>{_CSS}</style><script>{_JS}</script>",
         f"<h1>Review: {html.escape(title)}</h1>",
         ('<p class="muted">Local only: contains interview text. Do not commit or share. '
          "Questions and answers are shown as the model saw them, [...] = removed words.</p>"),
         _counts_html(interviews, variants, rows, dims, names),
         ('<div class="controls">'
          f'<label>dimension <select id="dim" onchange="applyFilters()">'
          f'<option value="">all</option>{options}</select></label>'
          '<label><input type=checkbox id="only-disagree" onchange="applyFilters()"> '
          "only answers where the variants disagree</label>"
          '<label><input type=checkbox id="only-found" onchange="applyFilters()"> '
          "only answers with a score &gt; 0</label></div>")]

    head = "".join(f"<th>{html.escape(variant_label(v, names))}</th>" for v in variants)
    for iid, pairs in interviews.items():
        h.append(f'<h2 id="{html.escape(iid)}">{html.escape(iid)}</h2>')
        h += [_summary_html(s) for s in summaries if s["interview_id"] == iid]
        for p in sorted(pairs, key=lambda p: p["index"]):
            h.append(_pair_html(p, variants, rows, dims, head, study))
    return "\n".join(h)


def _summary_html(s: dict[str, Any]) -> str:
    return (f'<div class="summary"><b>Summary</b> <span class="muted">'
            f'({html.escape(s["model"])} · prompt {s["prompt_version"][:6]})</span>'
            f'<br>{html.escape(s["summary"])}</div>')


def _dimension_rows(
    aid: str,
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
) -> list[str]:
    """One table row per dimension, with the classes the filters use (disagree, found)."""
    body = []
    for d in dims:
        scores = _scores(aid, d, variants, rows)
        cls = " ".join(c for c, on in (("disagree", len(set(scores)) > 1),
                                       ("found", any(s > 0 for s in scores))) if on)
        cells = "".join(_cell(rows[v].get(aid), d) for v in variants)
        body.append(f'<tr class="{cls}" data-dim="{html.escape(d)}">'
                    f'<td class="dim">{html.escape(d)}</td>{cells}</tr>')
    return body


def _pair_html(
    p: dict[str, Any],
    variants: list[Variant],
    rows: dict[Variant, dict[str, dict[str, Any]]],
    dims: list[str],
    head: str,
    study: dict[str, Any],
) -> str:
    body = [] if p["is_filler"] else _dimension_rows(p["answer_id"], variants, rows, dims)
    h = [
        (f'<div class="pair{" filler" if p["is_filler"] else ""}">'
         f'<div class="muted">#{p["index"]:03d}'
         f'{" · filler, not scored" if p["is_filler"] else ""}</div>'),
        _text_html("Q", p["question"], redact(p["question"], study), "q"),
        _text_html("A", p["answer"], redact(p["answer"], study), "a"),
    ]
    if body:
        h.append(f'<table><tr><th class="dim">dimension</th>{head}</tr>{"".join(body)}</table>')
    h.append("</div>")
    return "\n".join(h)
