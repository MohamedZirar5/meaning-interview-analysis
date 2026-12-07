"""HTML pages to read the results, and a JSON export.

These files contain interview text: they stay in outputs/ (gitignored), never commit
or share them.
"""

from __future__ import annotations

import html
import re
from collections import Counter

from interview_analysis.llm_coding.quotes import quote_found

esc = html.escape

CSS = """
body{font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:1300px;margin:24px auto;padding:0 16px}
.muted{color:#6e6e73} .warn{color:#b25000} .bad{color:#c00;text-decoration:line-through}
.summary{background:#f5f5f7;border-radius:8px;padding:10px 14px}
.answer,.cluster{border-top:1px solid #d2d2d7;padding:12px 0} .q{color:#6e6e73}
mark{background:#fff1a8}
table{border-collapse:collapse;width:100%;font-size:13px;margin-top:6px}
th,td{border:1px solid #e5e5ea;padding:5px 8px;text-align:left;vertical-align:top}
.tag{display:inline-block;border-radius:10px;padding:0 7px;font-size:12px;background:#eef0f3}
.hide{display:none}
"""

WARNING = '<p class="muted">Local only: contains interview text. Do not commit or share.</p>'


def page(title, body):
    return (f"<!doctype html><meta charset=utf-8><title>{esc(title)}</title>"
            f"<style>{CSS}</style><h1>{esc(title)}</h1>{WARNING}{body}")


def filter_box(label, css_class):
    # a checkbox that hides every answer without this class
    js = (f"document.querySelectorAll('.answer:not(.{css_class})')"
          ".forEach(e => e.classList.toggle('hide', this.checked))")
    return f'<label><input type=checkbox onchange="{js}"> {label}</label> &nbsp; '


def highlight(answer, quotes):
    """Escape the answer and put <mark> around every quote found in it."""
    spans = []
    for q in quotes:
        if q.strip():
            spans += [m.span() for m in re.finditer(re.escape(q.strip()), answer, re.IGNORECASE)]
    merged = []  # merge overlapping quotes
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    out, pos = "", 0
    for start, end in merged:
        out += esc(answer[pos:start]) + f"<mark>{esc(answer[start:end])}</mark>"
        pos = end
    return out + esc(answer[pos:])


def units_table(row):
    if row["error"]:
        return f'<p class="warn">error: {esc(row["error"])}</p>'
    if not row["units"]:
        return '<p class="muted">no units</p>'
    lines = ""
    for u in row["units"]:
        quote_class = "" if quote_found(u["quote_match"]) else ' class="bad"'
        tags = [u["status"], "prompted" if u["prompted"] else "spontaneous", u["valence"], u["kind"]]
        lines += (
            f"<tr><td><b>{esc(u['label'])}</b></td><td>{esc(u['description'])}</td>"
            f"<td{quote_class}><i>“{esc(u['quote'])}”</i> "
            f"<span class=muted>({u['quote_match']})</span></td>"
            f"<td>{' '.join(f'<span class=tag>{esc(t)}</span>' for t in tags)}</td></tr>")
    warnings = "".join(f'<div class="warn">⚠ {esc(w)}</div>' for w in row["warnings"])
    return ("<table><tr><th>label</th><th>description</th><th>quote</th><th>tags</th></tr>"
            f"{lines}</table>{warnings}")


def interview_page(interview_id, pairs, summary, rows):
    """All answers of one interview. rows = {answer_id: row} for one model."""
    body = '<p><a href="index.html">← all interviews</a></p><p>'
    body += filter_box("only answers with warnings", "has-warning")
    body += filter_box("only answers with 0 units", "empty") + "</p>"
    if summary:
        body += f'<div class="summary"><b>Summary</b><br>{esc(summary)}</div>'

    for p in sorted(pairs, key=lambda p: p["index"]):
        row = rows.get(p["answer_id"])
        classes = ["answer"]
        info = f"#{p['index']:03d} · {len(p['answer'].split())} words"
        if p["is_filler"]:
            info += " · filler, skipped"
        elif row is None:
            info += " · not processed yet"
        else:
            if row["warnings"] or row["error"]:
                classes.append("has-warning")
            if row["units"] == []:
                classes.append("empty")
                info += " · <b>0 units</b>"
        quotes = [u["quote"] for u in row["units"]] if row and row["units"] else []
        body += (f'<div class="{" ".join(classes)}"><div class="muted">{info}</div>'
                 f'<div class="q"><b>Q:</b> {esc(p["question"]) or "<i>(none)</i>"}</div>'
                 f'<div><b>A:</b> {highlight(p["answer"], quotes)}</div>'
                 f'{units_table(row) if row else ""}</div>')
    return page(f"Experience units: {interview_id}", body)


def index_page(title, counts):
    """counts = [(interview_id, answers done, units, warnings), ...]"""
    rows = "".join(f'<tr><td><a href="{esc(i)}.html">{esc(i)}</a></td>'
                   f"<td>{a}</td><td>{u}</td><td>{w}</td></tr>" for i, a, u, w in counts)
    return page(title, "<table><tr><th>interview</th><th>answers done</th><th>units</th>"
                       f"<th>warnings</th></tr>{rows}</table>")


def clusters_page(title, clusters, units, settings_text):
    """One block per cluster: counts, most frequent labels, quotes closest to the centre."""
    body = f'<p class="muted">{esc(settings_text)}</p>'
    for c in clusters:
        members = [units[i] for i in c["unit_ids"]]
        labels = Counter(u["label"].strip().lower() for u in members).most_common(12)
        kind = "candidate" if c["candidate"] else "rare"
        body += (f'<div class="cluster" style="opacity:{1 if c["candidate"] else .55}">'
                 f'<b>{c["cluster_id"]}</b> <span class=tag>{kind}</span> '
                 f'<span class=muted>{c["n_units"]} units · {c["n_participants"]} participants'
                 f' · {c["n_interviews"]} interviews · cohesion {c["cohesion"]}</span><div>')
        body += " ".join(f"<span class=tag>{esc(lab)}{f' ×{n}' if n > 1 else ''}</span>"
                         for lab, n in labels)
        body += "</div><ul>"
        for u in members[:5]:
            body += (f"<li><i>“{esc(u['quote'])}”</i> "
                     f"<span class=muted>— {esc(u['description'])}</span></li>")
        body += "</ul></div>"
    return page(title, body)


def answers_json(pairs, rows):
    """interview -> answers -> units, for reading in an editor."""
    out = {}
    for p in sorted(pairs, key=lambda p: (p["interview_id"], p["index"])):
        row = rows.get(p["answer_id"])
        if row is None:
            continue
        interview = out.setdefault(p["interview_id"], {
            "participant": p["participant"], "condition": p["condition"],
            "order": p["order"], "answers": []})
        interview["answers"].append({
            "answer_id": p["answer_id"], "question": p["question"], "answer": p["answer"],
            "units": row["units"], "warnings": row["warnings"], "error": row["error"]})
    return out


def topics_page(title, topics, units):
    """One block per draft topic: name, definition, criteria, example quotes."""
    body = ""
    for t in topics:
        flag = "" if t.get("coherent", True) else " <span class=warn>mixed: " + esc(
            ", ".join(t.get("split_into", []))) + "</span>"
        body += (f'<div class="cluster"><b>{t["topic_id"]} · {esc(t["name"])}</b>{flag} '
                 f'<span class=muted>{t["cluster_id"]} · {t["n_units"]} units · '
                 f'{t["n_participants"]} participants</span>')
        if "error" in t:
            body += f'<p class="warn">error: {esc(t["error"])}</p></div>'
            continue
        body += f'<p>{esc(t["definition"])}</p>'
        body += "<p><b>include if:</b> " + "; ".join(esc(x) for x in t["include_if"])
        body += "<br><b>exclude if:</b> " + "; ".join(esc(x) for x in t["exclude_if"]) + "</p><ul>"
        for uid in t["example_unit_ids"]:
            if uid in units:
                body += (f"<li><i>“{esc(units[uid]['quote'])}”</i> "
                         f"<span class=muted>— {esc(units[uid]['label'])}</span></li>")
        body += f'</ul><p class="muted">model notes: {esc(t["model_notes"])}</p></div>'
    return page(title, body)


def themes_page(title, themes, topics, units):
    """One block per theme: name, definition, then its topics with two example quotes each."""
    body = ""
    for th in themes:
        flag = "" if th.get("coherent", True) else ' <span class=warn>model: topics do not fit</span>'
        body += (f'<div class="cluster"><h3>{th["theme_id"]} · {esc(th["name"])}{flag}</h3>'
                 f'<span class=muted>{len(th["topic_ids"])} topics · {th["n_units"]} units · '
                 f'{th["n_participants"]} participants · {th["n_interviews"]} interviews</span>')
        if "error" in th:
            body += f'<p class="warn">error: {esc(th["error"])}</p>'
        else:
            body += f'<p>{esc(th["definition"])}</p>'
        body += "<ul>"
        for tid in th["topic_ids"]:
            t = topics[tid]
            body += (f'<li><b>{tid} · {esc(t["name"])}</b> <span class=muted>{t["n_units"]} '
                     f'units · {t["n_participants"]} participants</span><ul>')
            for uid in [u for u in t.get("example_unit_ids", []) if u in units][:2]:
                body += (f"<li><i>“{esc(units[uid]['quote'])}”</i> "
                         f"<span class=muted>— {esc(units[uid]['label'])}</span></li>")
            body += "</ul></li>"
        body += "</ul></div>"
    return page(title, body)
