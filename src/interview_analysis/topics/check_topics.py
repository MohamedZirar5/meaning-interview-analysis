"""Stage 2d: is the topic list any good? Checks of the topics, all blind to the condition.

stability (automatic, no LLM, prints counts only)
    Subsampling: recluster random 80% subsets of the participants with the same settings.
    For each topic, the best Jaccard overlap with a cluster of the subset, averaged over the
    repeats (Hennig 2007: >= 0.75 stable, 0.5-0.75 a pattern but fuzzy, < 0.5 the topic
    dissolves). Topics that only exist through one lucky cut of the tree come out low.
    Split-half: cluster half of the participants, then count how many units of the other
    half fit one of its topics (average distance to the topic's units under the threshold:
    the rule average linkage uses to merge). If topics only describe the people they were
    built on, the other half falls into "other" much more often than the first half.

intruder sheet (humans)
    Per topic: its name and definition, then 5 units in random order: 4 random units of the
    topic and 1 intruder, a random unit of one of the 5 closest other topics (a hard test on
    purpose: a missed intruder often means two topics should be merged). Coders write
    fits = yes / no for every unit and put an x in "intruder" on the one that does not
    belong. Topics are sampled evenly over the model's coherent flag, so we also learn if
    that flag means anything. Neutral item codes, text through redact(); which unit is the
    intruder is only in key.csv, which coders don't open.
score
    Counts only: intruder found (chance = 1 in 5), share of real members that fit, per
    coherent flag, the topic ids to look at, agreement between coders.
"""

from __future__ import annotations

import csv
import random
from collections import Counter

import numpy as np

from interview_analysis.llm_coding.prompts import redact
from interview_analysis.topics import cluster
from interview_analysis.topics.validate import kappa

SHEET_COLUMNS = ["item", "row", "unit", "fits", "intruder", "topic", "definition", "label",
                 "description", "quote", "comment"]
KEY_COLUMNS = ["item", "topic_id", "coherent", "intruder_unit", "intruder_topic"]


def load_topics(topics, clusters):
    """Kept topics with their unit ids. A topic merged into another gives it its units."""
    unit_ids = {c["cluster_id"]: c["unit_ids"] for c in clusters}
    kept = {t["topic_id"]: {**t, "unit_ids": list(unit_ids[t["cluster_id"]])}
            for t in topics
            if t.get("keep", True) and not t.get("merge_into") and "error" not in t}
    for t in topics:
        target = t.get("merge_into")
        if t.get("keep", True) and target:
            if target not in kept:
                raise ValueError(f"{t['topic_id']} is merged into {target}, which is not kept")
            kept[target]["unit_ids"] += unit_ids[t["cluster_id"]]
    return list(kept.values())


def members(topics, units):
    """{topic_id: positions of its units in units / x}."""
    pos = {u["unit_id"]: i for i, u in enumerate(units)}
    return {t["topic_id"]: np.array([pos[u] for u in t["unit_ids"] if u in pos], dtype=int)
            for t in topics}


# ------------------------------------------------------------------ stability


def subsample_stability(x, units, topic_members, threshold, repeats=20, share=0.8, seed=0):
    """{topic_id: mean best Jaccard over the repeats} (nan if never in a subset)."""
    rng = np.random.default_rng(seed)
    person = np.array([u["participant"] for u in units])
    people = np.array(sorted(set(person)))
    scores = {t: [] for t in topic_members}
    for _ in range(repeats):
        chosen = rng.choice(people, size=max(2, round(share * len(people))), replace=False)
        idx = np.where(np.isin(person, chosen))[0]
        labels = cluster.cut(x[idx], threshold)
        sizes = np.bincount(labels)
        local = np.full(len(units), -1)
        local[idx] = np.arange(len(idx))
        for tid, m in topic_members.items():
            kept = local[m[local[m] >= 0]]
            if len(kept) == 0:
                continue
            inter = np.bincount(labels[kept], minlength=len(sizes))
            jaccard = inter / (len(kept) + sizes - inter)
            scores[tid].append(float(jaccard.max()))
    return {t: float(np.mean(s)) if s else float("nan") for t, s in scores.items()}


def fits_topics(x_new, x, cand_members, threshold):
    """Which new units fit one of the topics (average cosine distance < threshold)."""
    if not cand_members:
        return np.zeros(len(x_new), dtype=bool)
    mean_dist = np.stack([1 - (x_new @ x[m].T).mean(axis=1) for m in cand_members], axis=1)
    return mean_dist.min(axis=1) < threshold


def split_half(x, units, threshold, min_participants, min_units, repeats=10, seed=0):
    """[(share of own half in topics, share of other half that fits them, n topics)]."""
    rng = np.random.default_rng(seed)
    person = np.array([u["participant"] for u in units])
    people = np.array(sorted(set(person)))
    results = []
    for _ in range(repeats):
        half = rng.permutation(people)[:len(people) // 2]
        a = np.where(np.isin(person, half))[0]
        b = np.where(~np.isin(person, half))[0]
        clusters = cluster.make_clusters(x[a], [units[i] for i in a], threshold,
                                         min_participants, min_units)
        pos = {units[i]["unit_id"]: i for i in a}
        cand = [np.array([pos[u] for u in c["unit_ids"]]) for c in clusters if c["candidate"]]
        own = sum(len(m) for m in cand) / len(a)
        other = float(fits_topics(x[b], x, cand, threshold).mean())
        results.append((own, other, len(cand)))
    return results


def stability_report(scores, topics, halves, all_share):
    """Text with counts only (topic ids, no names or text)."""
    by_id = {t["topic_id"]: t for t in topics}
    values = [s for s in scores.values() if not np.isnan(s)]
    stable = sum(s >= 0.75 for s in values)
    fuzzy = sum(0.5 <= s < 0.75 for s in values)
    lines = [(f"subsampling: {len(values)} topics, mean Jaccard {np.mean(values):.2f}, "
             f"median {np.median(values):.2f}"),
             (f"  stable (>= 0.75): {stable}, fuzzy (0.5-0.75): {fuzzy}, "
             f"dissolve (< 0.5): {len(values) - stable - fuzzy}")]
    for flag in [True, False]:
        v = [s for t, s in scores.items() if not np.isnan(s) and by_id[t].get("coherent") is flag]
        if v:
            lines.append(f"  coherent: {str(flag).lower():<5} {len(v):>3} topics, "
                         f"mean Jaccard {np.mean(v):.2f}, dissolve {sum(s < 0.5 for s in v)}")
    big = sorted(((s, t) for t, s in scores.items() if not np.isnan(s)
                  and by_id[t]["n_participants"] >= 10), reverse=True)
    if big:
        lines.append(f"  topics with >= 10 participants: {len(big)}, mean Jaccard "
                     f"{np.mean([s for s, _ in big]):.2f}, dissolve "
                     f"{', '.join(t for s, t in big if s < 0.5) or 'none'}")
    own, other, n = (np.array(v) for v in zip(*halves))
    lines += [f"split-half ({len(halves)} random splits of the participants):",
              f"  all participants: {100 * all_share:.0f}% of units in a topic",
              (f"  own half: {100 * own.mean():.0f}% in a topic ({n.mean():.0f} topics), "
              f"other half fits them: {100 * other.mean():.0f}% "
              f"(range {100 * other.min():.0f}-{100 * other.max():.0f}%)")]
    return "\n".join(lines)


# ------------------------------------------------------------- intruder sheet


def intruder_items(topics, topic_members, x, n_topics=40, n_members=4, n_near=5, seed=0):
    """Pick the topics and the units of each item. Returns a list of dicts (no text)."""
    rng = random.Random(seed)
    usable = [t for t in topics if len(topic_members[t["topic_id"]]) >= n_members]
    centres = {t["topic_id"]: x[topic_members[t["topic_id"]]].mean(axis=0) for t in usable}
    centres = {k: v / np.linalg.norm(v) for k, v in centres.items()}
    # evenly over the model's coherent flag
    groups = [[t for t in usable if t.get("coherent", True) is flag] for flag in [True, False]]
    for g in groups:
        rng.shuffle(g)
    chosen = []
    while len(chosen) < n_topics and any(groups):
        for g in groups:
            if g and len(chosen) < n_topics:
                chosen.append(g.pop())

    items = []
    for t in sorted(chosen, key=lambda t: t["topic_id"]):
        tid = t["topic_id"]
        near = sorted((o for o in centres if o != tid),
                      key=lambda o: -float(centres[o] @ centres[tid]))[:n_near]
        other = rng.choice(near)
        intruder = int(rng.choice(list(topic_members[other])))
        rows = rng.sample(list(topic_members[tid]), n_members) + [intruder]
        rng.shuffle(rows)
        items.append({"topic_id": tid, "coherent": t.get("coherent", True),
                      "intruder_topic": other, "positions": [int(i) for i in rows],
                      "intruder_unit": rows.index(intruder) + 1})
    codes = list(range(1, len(items) + 1))
    rng.shuffle(codes)
    for item, code in zip(items, codes):
        item["item"] = f"T{code:02d}"
    return sorted(items, key=lambda i: i["item"])


def write_intruder_sheet(path, items, topics, units, study):
    by_id = {t["topic_id"]: t for t in topics}
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        for item in items:
            t = by_id[item["topic_id"]]
            writer.writerow({"item": item["item"], "row": "topic",
                             "topic": redact(t["name"], study),
                             "definition": redact(t["definition"], study)})
            for k, i in enumerate(item["positions"], 1):
                u = units[i]
                writer.writerow({"item": item["item"], "row": "unit", "unit": k,
                                 **{c: redact(u[c], study)
                                    for c in ["label", "description", "quote"]}})


def write_intruder_key(path, items):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=KEY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(items)


def read_intruder_sheet(path):
    """Only the judgement columns (never the text)."""
    with open(path, encoding="utf-8", newline="") as f:
        return [{k: (row.get(k) or "").strip().lower() for k in ["row", "unit", "fits", "intruder"]}
                | {"item": (row.get("item") or "").strip()}
                for row in csv.DictReader(f)]


def read_intruder_key(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {row["item"]: {**row, "coherent": row["coherent"].strip().lower() == "true"}
                for row in csv.DictReader(f)}


def intruder_score(sheets, key):
    """sheets = {coder: rows from read_intruder_sheet}. Text with counts and topic ids."""
    lines = []
    for coder, rows in sheets.items():
        units = [r for r in rows if r["row"] == "unit" and r["item"] in key]
        picked = {r["item"]: r["unit"] for r in units if r["intruder"]}
        judged = sorted(picked)
        lines.append(f"{coder}: {len(judged)} topics judged")
        if not judged:
            continue
        found = {i for i in judged if picked[i] == key[i]["intruder_unit"]}
        lines.append(f"  intruder found: {len(found)}/{len(judged)} "
                     f"({100 * len(found) / len(judged):.0f}%, chance 20%)")
        for flag in [True, False]:
            ids = [i for i in judged if key[i]["coherent"] is flag]
            if ids:
                n = sum(i in found for i in ids)
                lines.append(f"    model said coherent {str(flag).lower():<5}: {n}/{len(ids)}")
        is_intruder = [r["unit"] == key[r["item"]]["intruder_unit"] for r in units]
        member = Counter(r["fits"] for r, intr in zip(units, is_intruder) if r["fits"] and not intr)
        intr = Counter(r["fits"] for r, intr in zip(units, is_intruder) if r["fits"] and intr)
        n_member = max(1, member["yes"] + member["no"])
        lines.append(f"  real members that fit: {member['yes']}/{n_member} "
                     f"({100 * member['yes'] / n_member:.0f}%); intruders marked as fitting: "
                     f"{intr['yes']}/{intr['yes'] + intr['no']}")
        missed = sorted(f"{key[i]['topic_id']}~{key[i]['intruder_topic']}"
                        for i in judged if i not in found)
        bad_fit = Counter(r["item"] for r, intr in zip(units, is_intruder)
                          if r["fits"] == "no" and not intr)
        weak = sorted(key[i]["topic_id"] for i, n in bad_fit.items() if n >= 2)
        lines.append(f"  intruder missed, topic~neighbour (merge?): {', '.join(missed) or 'none'}")
        lines.append(f"  >= 2 real members don't fit (split or drop?): {', '.join(weak) or 'none'}")
    coders = list(sheets)
    for i in range(len(coders)):
        for j in range(i + 1, len(coders)):
            a = {(r["item"], r["unit"]): r for r in sheets[coders[i]] if r["row"] == "unit"}
            b = {(r["item"], r["unit"]): r for r in sheets[coders[j]] if r["row"] == "unit"}
            keys = [k for k in a if k in b and a[k]["fits"] and b[k]["fits"]]
            x, y = [a[k]["fits"] for k in keys], [b[k]["fits"] for k in keys]
            lines.append(f"{coders[i]} vs {coders[j]}, fits: {sum(p == q for p, q in zip(x, y))}"
                         f"/{len(keys)} same, Cohen's kappa {kappa(x, y):.2f}")
            pick_a = {k[0]: k[1] for k in a if a[k]["intruder"]}
            pick_b = {k[0]: k[1] for k in b if b[k]["intruder"]}
            both = [it for it in pick_a if it in pick_b]
            same = sum(pick_a[it] == pick_b[it] for it in both)
            lines.append(f"{coders[i]} vs {coders[j]}, same intruder picked: {same}/{len(both)}")
    return "\n".join(lines)
