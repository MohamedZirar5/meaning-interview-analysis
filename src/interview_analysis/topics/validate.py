"""Human check of the extraction (stage 1): is each unit correct, and is anything missing?

sheet: picks a sample of answers (mixed lengths and sessions, all participants) and writes
       one CSV per coder. One "answer" row per answer, followed by one "unit" row per unit.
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

COLUMNS = ["answer_id", "row", "unit", "correct", "problem", "missing", "question", "answer",
           "quote", "label", "description", "status", "prompted", "valence", "kind", "comment"]


def length_group(words):
    return "short" if words <= 15 else "medium" if words <= 40 else "long"


def sample_answers(rows, pairs, n=30, seed=0):
    """About n answers, spread evenly over length group x session, all participants."""
    info = {p["answer_id"]: p for p in pairs}
    strata = {}
    for r in rows:
        if r["error"]:
            continue
        p = info[r["answer_id"]]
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


def write_sheet(path, sample, pairs):
    info = {p["answer_id"]: p for p in pairs}
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in sample:
            p = info[r["answer_id"]]
            writer.writerow({"answer_id": r["answer_id"], "row": "answer",
                             "question": p["question"], "answer": p["answer"]})
            for i, u in enumerate(r["units"]):
                writer.writerow({"answer_id": r["answer_id"], "row": "unit", "unit": i,
                                 **{k: u[k] for k in ["quote", "label", "description", "status",
                                                      "prompted", "valence", "kind"]}})


def read_sheet(path):
    """Only the judgement columns are kept (never the text)."""
    with open(path, encoding="utf-8", newline="") as f:
        return [{k: (row.get(k) or "").strip().lower()
                 for k in ["answer_id", "row", "unit", "correct", "problem", "missing"]}
                for row in csv.DictReader(f)]


def kappa(a, b):
    """Cohen's kappa between two lists of labels."""
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n ** 2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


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
            a = {(r["answer_id"], r["row"], r["unit"]): r for r in sheets[coders[i]]}
            b = {(r["answer_id"], r["row"], r["unit"]): r for r in sheets[coders[j]]}
            for field, row_type in [("correct", "unit"), ("missing", "answer")]:
                keys = [k for k in a if k in b and k[1] == row_type
                        and a[k][field] and b[k][field]]
                x, y = [a[k][field] for k in keys], [b[k][field] for k in keys]
                same = sum(p == q for p, q in zip(x, y))
                lines.append(f"{coders[i]} vs {coders[j]}, {field}: {same}/{len(keys)} same, "
                             f"Cohen's kappa {kappa(x, y):.2f}")
    return "\n".join(lines)
