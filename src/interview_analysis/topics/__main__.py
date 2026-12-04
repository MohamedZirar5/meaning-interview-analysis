"""Command line for the topic exploration.

First make the Q/A pairs and the summaries with the llm_coding package:

    python -m interview_analysis.llm_coding prepare   --study sync_async
    python -m interview_analysis.llm_coding summarize --study sync_async --model qwen3.5:9b

Then:

    python -m interview_analysis.topics extract --study sync_async --model qwen3.5:9b --limit-interviews 2
    python -m interview_analysis.topics stats   --study sync_async --model qwen3.5:9b
    python -m interview_analysis.topics review  --study sync_async --model qwen3.5:9b
    python -m interview_analysis.topics units   --study sync_async --model qwen3.5:9b
    python -m interview_analysis.topics cluster --study sync_async --model qwen3.5:9b --sweep
    python -m interview_analysis.topics cluster --study sync_async --model qwen3.5:9b
    python -m interview_analysis.topics name    --study sync_async --model qwen3.5:9b

Human check of the extraction (one CSV per coder, then counts):

    python -m interview_analysis.topics validation-sheet --study sync_async --model qwen3.5:9b --coders ema mohamed
    python -m interview_analysis.topics validation-score --study sync_async

Testing a prompt change on a fixed set of answers (one answer_id per line, optionally a
tab and a group name, e.g. "missed" / "control"):

    python -m interview_analysis.topics extract --study sync_async --model qwen3.5:9b --answers ids.txt
    python -m interview_analysis.topics compare --study sync_async --model qwen3.5:9b --answers ids.txt

--model defaults to the model in configs/llm.yaml. Everything is written to
outputs/<study>/topics/ (gitignored: it contains interview text).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from collections import defaultdict

from interview_analysis.config import load_llm_config, load_study, study_outputs_dir
from interview_analysis.llm_coding.io import read_jsonl
from interview_analysis.topics import cluster, extract, name, review, validate


def load_pairs(out):
    pairs = read_jsonl(out / "qa_pairs.jsonl")
    if not pairs:
        raise SystemExit("no Q/A pairs: run `python -m interview_analysis.llm_coding prepare`")
    return pairs


def load_rows(args, study, llm_cfg, out):
    """Latest result of each answer, for this model / run / prompt version."""
    version = extract.prompt_version(study, llm_cfg)
    rows = extract.latest_rows(read_jsonl(out / "topics" / "units_raw.jsonl"),
                               args.model, args.run, version)
    if not rows:
        raise SystemExit(f"no results for {args.model} (run {args.run}): run `extract` first")
    return rows


def cmd_extract(args, study, llm_cfg, out):
    from interview_analysis.llm_coding.client import OllamaChat
    from interview_analysis.llm_coding.prompts import summary_prompt_version
    from interview_analysis.llm_coding.summarize import load_summaries

    pairs = load_pairs(out)
    chat = OllamaChat(args.model, llm_cfg.get("host"), llm_cfg.get("keep_alive"),
                      llm_cfg.get("think"))
    summaries = load_summaries(out / "summaries.jsonl", args.model,
                               summary_prompt_version(study, llm_cfg))
    interview_ids = args.interview
    if args.limit_interviews:
        interview_ids = sorted({p["interview_id"] for p in pairs})[:args.limit_interviews]
    answer_ids = set(read_answer_ids(args.answers)) if args.answers else None
    if answer_ids:
        interview_ids = sorted({a.split("#")[0] for a in answer_ids})
    n = extract.extract(pairs, study, llm_cfg, chat, out / "topics" / "units_raw.jsonl",
                        summaries, run=args.run, interview_ids=interview_ids,
                        answer_ids=answer_ids, limit=args.limit)
    print(f"{n} answers done")


def read_answer_ids(path):
    """{answer_id: group} from a text file: one id per line, optionally tab + group."""
    groups = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            parts = line.split("\t")
            groups[parts[0].strip()] = parts[1].strip() if len(parts) > 1 else "all"
    return groups


def cmd_compare(args, study, llm_cfg, out):
    rows = [r for r in read_jsonl(out / "topics" / "units_raw.jsonl")
            if r["model"] == args.model and r["run"] == args.run]
    groups = read_answer_ids(args.answers) if args.answers else None
    if groups:
        rows = [r for r in rows if r["answer_id"] in groups]
    words = {p["answer_id"]: len(p["answer"].split()) for p in load_pairs(out)}
    print(extract.compare(rows, words, groups))  # counts only


def cmd_name(args, study, llm_cfg, out):
    import yaml

    from interview_analysis.llm_coding.client import OllamaChat

    folder = out / "topics"
    draft = folder / "topics_draft.yaml"
    if draft.exists():
        raise SystemExit(f"{draft} exists: rename it first, the team may have edited it")
    if not (folder / "clusters.json").exists():
        raise SystemExit("no clusters.json: run `cluster` first")
    saved = json.loads((folder / "clusters.json").read_text(encoding="utf-8"))
    units = {u["unit_id"]: u for u in extract.load_units(load_rows(args, study, llm_cfg, out),
                                                          load_pairs(out))}
    chat = OllamaChat(args.model, llm_cfg.get("host"), llm_cfg.get("keep_alive"),
                      llm_cfg.get("think"))
    topics = name.name_clusters(saved["clusters"], units, chat, llm_cfg)
    settings = ", ".join(f"{k} {v}" for k, v in saved["settings"].items())
    text = name.draft_header(args.model, settings) + yaml.safe_dump(
        {"topics": topics}, sort_keys=False, allow_unicode=True, width=100)
    draft.write_text(text, encoding="utf-8")
    (folder / "review").mkdir(exist_ok=True)
    page = folder / "review" / "topics.html"
    page.write_text(review.topics_page("Draft topics", topics, units), encoding="utf-8")
    n_mixed = sum(not t.get("coherent", True) for t in topics)
    print(f"{len(topics)} topics named ({n_mixed} flagged as mixed)")
    print(f"-> {draft}  (no quotes: names, definitions, criteria, counts)")
    print(f"-> open {page}  (local only, contains quotes)")


def cmd_validation_sheet(args, study, llm_cfg, out):
    pairs = load_pairs(out)
    sample = validate.sample_answers(load_rows(args, study, llm_cfg, out), pairs, args.n)
    folder = out / "topics" / "validation"
    folder.mkdir(exist_ok=True)
    for coder in args.coders:
        path = folder / f"sheet_{coder}.csv"
        if path.exists():
            raise SystemExit(f"{path} exists: rename it first, it may already be filled in")
        validate.write_sheet(path, sample, pairs)
        print(f"-> {path}")
    n_units = sum(len(r["units"]) for r in sample)
    print(f"{len(sample)} answers, {n_units} units (local only, contains interview text)")


def cmd_validation_score(args, study, llm_cfg, out):
    folder = out / "topics" / "validation"
    sheets = {path.stem.removeprefix("sheet_"): validate.read_sheet(path)
              for path in sorted(folder.glob("sheet_*.csv"))}
    if not sheets:
        raise SystemExit(f"no sheets in {folder}: run `validation-sheet` first")
    print(validate.score(sheets))  # counts only


def cmd_stats(args, study, llm_cfg, out):
    # all rows of this model / run (errors included), counts only
    version = extract.prompt_version(study, llm_cfg)
    rows = [r for r in read_jsonl(out / "topics" / "units_raw.jsonl")
            if r["model"] == args.model and r["run"] == args.run
            and r["prompt_version"] == version]
    print(extract.stats(rows))


def cmd_units(args, study, llm_cfg, out):
    units = extract.load_units(load_rows(args, study, llm_cfg, out), load_pairs(out))
    path = out / "topics" / "experience_units.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(units[0]))
        writer.writeheader()
        writer.writerows(units)
    print(f"{len(units)} units -> {path}  (local only, contains quotes)")


def cmd_review(args, study, llm_cfg, out):
    rows = {r["answer_id"]: r for r in load_rows(args, study, llm_cfg, out)}
    by_interview = defaultdict(list)
    for p in load_pairs(out):
        by_interview[p["interview_id"]].append(p)
    summaries = {s["interview_id"]: s["summary"] for s in read_jsonl(out / "summaries.jsonl")
                 if s["model"] == args.model}

    folder = out / "topics" / "review"
    folder.mkdir(exist_ok=True)
    counts, done_pairs = [], []
    for iid, pairs in sorted(by_interview.items()):
        done = [rows[p["answer_id"]] for p in pairs if p["answer_id"] in rows]
        if not done:
            continue
        done_pairs += pairs
        page = review.interview_page(iid, pairs, summaries.get(iid), rows)
        (folder / f"{iid}.html").write_text(page, encoding="utf-8")
        counts.append((iid, len(done), sum(len(r["units"] or []) for r in done),
                       sum(len(r["warnings"]) for r in done)))
    index = review.index_page(f"Experience units ({args.model}, run {args.run})", counts)
    (folder / "index.html").write_text(index, encoding="utf-8")
    json_path = out / "topics" / "units_by_answer.json"
    json_path.write_text(json.dumps(review.answers_json(done_pairs, rows), indent=2,
                                    ensure_ascii=False), encoding="utf-8")
    print(f"{len(counts)} interviews (local only, contain interview text)")
    print(f"-> open {folder / 'index.html'}")
    print(f"-> {json_path}")


def cmd_cluster(args, study, llm_cfg, out):
    cfg = llm_cfg["topics"]
    threshold = args.threshold or cfg["distance_threshold"]
    min_participants = args.min_participants or cfg["min_participants"]
    units = extract.load_units(load_rows(args, study, llm_cfg, out), load_pairs(out))
    embed = cluster.ollama_embedder(cfg["embedding_model"], cfg["embedding_prefix"],
                                    llm_cfg.get("host"))
    cache = out / "topics" / f"embeddings_{cfg['embedding_model'].replace(':', '_')}.npz"
    x = cluster.embed_units(units, embed, cache)

    if args.sweep:  # counts only, safe to paste
        print(f"{len(units)} units, {len({u['participant'] for u in units})} participants")
        print(cluster.sweep(x, units, min_participants, cfg["min_units"]))
        return

    clusters = cluster.make_clusters(x, units, threshold, min_participants, cfg["min_units"])
    settings = {"threshold": threshold, "min_participants": min_participants,
                "min_units": cfg["min_units"], "embedding_model": cfg["embedding_model"],
                "extraction_model": args.model}
    (out / "topics" / "clusters.json").write_text(
        json.dumps({"settings": settings, "clusters": clusters}, indent=1), encoding="utf-8")
    page = review.clusters_page("Clusters", clusters, {u["unit_id"]: u for u in units},
                                ", ".join(f"{k} {v}" for k, v in settings.items()))
    (out / "topics" / "review").mkdir(exist_ok=True)
    (out / "topics" / "review" / "clusters.html").write_text(page, encoding="utf-8")

    n_cand = sum(c["candidate"] for c in clusters)
    print(f"{len(units)} units -> {len(clusters)} clusters, {n_cand} topic candidates")
    print(f"-> {out / 'topics' / 'clusters.json'}  (ids and counts only)")
    print(f"-> open {out / 'topics' / 'review' / 'clusters.html'}  (local only, contains quotes)")


def main():
    parser = argparse.ArgumentParser(prog="python -m interview_analysis.topics")
    parser.add_argument("command", choices=["extract", "stats", "units", "review", "cluster", "name", "compare",
                                                    "validation-sheet", "validation-score"])
    parser.add_argument("--study", required=True, help="name in configs/studies/")
    parser.add_argument("--model", help="default: the model in configs/llm.yaml")
    parser.add_argument("--run", type=int, default=0, help="0 = main run, 1, 2... = stability runs")
    # extract
    parser.add_argument("--interview", action="append", help="only this interview (repeatable)")
    parser.add_argument("--limit-interviews", type=int, help="only the first N interviews")
    parser.add_argument("--limit", type=int, help="only the first N answers")
    parser.add_argument("--answers", help="file of answer ids (extract / compare)")
    # cluster
    parser.add_argument("--sweep", action="store_true", help="print counts for several thresholds")
    parser.add_argument("--threshold", type=float, help="override distance_threshold")
    parser.add_argument("--min-participants", type=int, help="override min_participants")
    # validation
    parser.add_argument("--coders", nargs="+", default=["ema"], help="one sheet per coder")
    parser.add_argument("--n", type=int, default=30, help="number of answers in the sheet")
    args = parser.parse_args()

    study = load_study(args.study)
    llm_cfg = load_llm_config()
    args.model = args.model or llm_cfg["model"]
    out = study_outputs_dir(study)
    (out / "topics").mkdir(exist_ok=True)
    commands = {"extract": cmd_extract, "stats": cmd_stats, "units": cmd_units,
                "review": cmd_review, "cluster": cmd_cluster, "compare": cmd_compare, "name": cmd_name,
                "validation-sheet": cmd_validation_sheet,
                "validation-score": cmd_validation_score}
    commands[args.command](args, study, llm_cfg, out)


if __name__ == "__main__":
    main()
