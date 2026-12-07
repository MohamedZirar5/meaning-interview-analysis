"""Human check of the extraction (stage 1): is each unit correct, and is anything missing?

sheet: picks a sample of answers (mixed lengths and sessions, all participants, never the
       pilot interviews used to tune the prompt) and writes one CSV per coder. One "answer"
       row per answer, followed by one "unit" row per unit.
       Blind: each answer gets a neutral code (A01, A02... in random order) instead of its
       answer_id, which contains the condition, and all text goes through redact(). The
       code -> answer_id table is written to a separate key file that coders don't open.
       Coders fill in:
         unit rows:   correct = yes / no / partly, problem = what is wrong (free text,
                      e.g. "label", "status", "prompted", "not a unit")
         answer rows: missing = no / minor / important (something the model did not list)
score: reads the filled sheets and prints counts (no text): precision, misses, problems,
       and agreement between coders when there are several.

The sheets contain interview text: local only, like everything in outputs/.
"""

from __future__ import annotations

import csv
import random
from collections import Counter

from sklearn.metrics import cohen_kappa_score

from interview_analysis.llm_coding.prompts import redact

COLUMNS = ["item", "row", "unit", "correct", "problem", "missing", "question", "answer",
           "quote", "label", "description", "status", "prompted", "valence", "kind", "comment"]


def length_group(words):
    return "short" if words <= 15 else "medium" if words <= 40 else "long"


def sample_answers(rows, pairs, n=30, seed=0, exclude_interviews=()):
    """About n answers, spread evenly over length group x session, all participants.

    exclude_interviews: interview ids never sampled (the pilot, see the study config).
    """
    info = {p["answer_id"]: p for p in pairs}
    excluded = set(exclude_interviews)
    strata = {}
    for r in rows:
        if r["error"]:
            continue
        p = info[r["answer_id"]]
        if p["interview_id"] in excluded:
            continue
        key = (length_group(len(p["answer"].split())), p["order"])
        strata.setdefault(key, []).append(r)
    rng = random.Random(seed)
    for group in strata.values():
        rng.shuffle(group)
    # take one from each stratum in turn until we have n
    chosen = []
    while len(chosen) < n and any(strata.values()):
        for key in sorted(strata):
            if strata[key] and len(chosen) < n:
                chosen.append(strata[key].pop())
    return sorted(chosen, key=lambda r: r["answer_id"])


def item_codes(sample, seed=0):
    """{answer_id: neutral code}, codes given in a random order (A01, A02...)."""
    ids = [r["answer_id"] for r in sample]
    random.Random(seed).shuffle(ids)
    return {a: f"A{i:02d}" for i, a in enumerate(ids, 1)}


def write_sheet(path, sample, pairs, study, codes):
    """One blind sheet: neutral codes, redacted text, rows sorted by code."""
    info = {p["answer_id"]: p for p in pairs}
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in sorted(sample, key=lambda r: codes[r["answer_id"]]):
            p = info[r["answer_id"]]
            item = codes[r["answer_id"]]
            writer.writerow({"item": item, "row": "answer",
                             "question": redact(p["question"], study),
                             "answer": redact(p["answer"], study)})
            for i, u in enumerate(r["units"]):
                writer.writerow({"item": item, "row": "unit", "unit": i,
                                 **{k: u[k] for k in ["status", "prompted", "valence", "kind"]},
                                 **{k: redact(u[k], study)
                                    for k in ["quote", "label", "description"]}})


def write_key(path, codes):
    """code -> answer_id, to join the judgements back after coding. Coders don't open it."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "answer_id"])
        writer.writerows(sorted((c, a) for a, c in codes.items()))


def read_sheet(path):
    """Only the judgement columns are kept (never the text).

    Old sheets (before blinding) have answer_id instead of item: read the same way.
    """
    with open(path, encoding="utf-8", newline="") as f:
        return [{"item": (row.get("item") or row.get("answer_id") or "").strip(),
                 **{k: (row.get(k) or "").strip().lower()
                    for k in ["row", "unit", "correct", "problem", "missing"]}}
                for row in csv.DictReader(f)]


def kappa(a, b):
    """Cohen's kappa between two lists of labels (nan if empty or undefined)."""
    if not a:
        return float("nan")
    if len(set(a) | set(b)) == 1:
        return 1.0  # both coders always gave the same single label
    return float(cohen_kappa_score(a, b))


def score(sheets):
    """sheets = {coder: rows from read_sheet}. Returns a text report with counts only."""
    lines = []
    for coder, rows in sheets.items():
        units = [r for r in rows if r["row"] == "unit" and r["correct"]]
        answers = [r for r in rows if r["row"] == "answer" and r["missing"]]
        correct = Counter(r["correct"] for r in units)
        missing = Counter(r["missing"] for r in answers)
        problems = Counter(r["problem"] for r in units if r["problem"])
        n_units = max(1, len(units))
        lines += [
            f"{coder}: {len(units)} units judged, {len(answers)} answers judged",
            (f"  units correct: yes {correct['yes']} ({100 * correct['yes'] / n_units:.0f}%), "
            f"partly {correct['partly']}, no {correct['no']}"),
            (f"  answers with something missing: important {missing['important']}, "
            f"minor {missing['minor']}, none {missing['no']}"),
            "  problems: " + (", ".join(f"{k} {v}" for k, v in problems.most_common()) or "none"),
        ]
    coders = list(sheets)
    for i in range(len(coders)):
        for j in range(i + 1, len(coders)):
            a = {(r["item"], r["row"], r["unit"]): r for r in sheets[coders[i]]}
            b = {(r["item"], r["row"], r["unit"]): r for r in sheets[coders[j]]}
            for field, row_type in [("correct", "unit"), ("missing", "answer")]:
                keys = [k for k in a if k in b and k[1] == row_type
                        and a[k][field] and b[k][field]]
                x, y = [a[k][field] for k in keys], [b[k][field] for k in keys]
                same = sum(p == q for p, q in zip(x, y))
                lines.append(f"{coders[i]} vs {coders[j]}, {field}: {same}/{len(keys)} same, "
                             f"Cohen's kappa {kappa(x, y):.2f}")
    return "\n".join(lines)
