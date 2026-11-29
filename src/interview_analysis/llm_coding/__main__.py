"""Command line for the LLM coding pipeline.

    python -m interview_analysis.llm_coding prepare   --study sync_async
    python -m interview_analysis.llm_coding summarize --study sync_async --limit 1
    python -m interview_analysis.llm_coding score     --study sync_async --limit 20
    python -m interview_analysis.llm_coding review    --study sync_async --interview VM05-1-sync
    python -m interview_analysis.llm_coding codebook  --study sync_async > codebook.md

Outputs go to outputs/<study>/ (gitignored). Every stage skips what is already done,
so you can stop with Ctrl-C and start again.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from interview_analysis.config import load_llm_config, load_study, study_outputs_dir
from interview_analysis.llm_coding.io import read_jsonl, write_jsonl
from interview_analysis.llm_coding.prompts import render_codebook, summary_prompt_version


def _paths(study: dict) -> dict[str, Path]:
    out = study_outputs_dir(study)
    return {"qa": out / "qa_pairs.jsonl", "summaries": out / "summaries.jsonl",
            "scores": out / "llm_scores.jsonl"}


def cmd_prepare(args, study, llm_cfg) -> None:
    from interview_analysis.preprocessing.qa_pairs import build_qa_pairs
    from interview_analysis.preprocessing.transcripts import load_interviews

    interviews = load_interviews(study)
    pairs = [p for iv in interviews for p in build_qa_pairs(iv, study)]
    write_jsonl(_paths(study)["qa"], pairs)

    # counts only, no text: safe to share in a meeting
    labels = Counter(r["participant_label"] for iv in interviews for r in iv.roles.values())
    methods = Counter(r["method"] for iv in interviews for r in iv.roles.values())
    n_fill = sum(p["is_filler"] for p in pairs)
    print(f"{len(interviews)} interviews, {len(pairs)} answers "
          f"({n_fill} fillers, {len(pairs) - n_fill} to score)")
    print(f"participant label per recording: {dict(labels)}")
    print(f"role detection method: {dict(methods)}")
    print(f"-> {_paths(study)['qa']}")


def _chat(args, llm_cfg):
    from interview_analysis.llm_coding.client import OllamaChat

    return OllamaChat(args.model or llm_cfg["model"], llm_cfg.get("host"),
                      llm_cfg.get("keep_alive"), llm_cfg.get("think"))


def _pairs(study):
    pairs = read_jsonl(_paths(study)["qa"])
    if not pairs:
        raise SystemExit("no Q/A pairs yet: run `prepare` first")
    return pairs


def _interview_ids(args, pairs) -> list[str] | None:
    if args.interview:
        return args.interview
    if args.limit_interviews:
        return sorted({p["interview_id"] for p in pairs})[: args.limit_interviews]
    return None


def cmd_summarize(args, study, llm_cfg) -> None:
    from interview_analysis.llm_coding.summarize import summarize_interviews

    pairs = _pairs(study)
    n = summarize_interviews(pairs, study, llm_cfg, _chat(args, llm_cfg),
                             _paths(study)["summaries"], _interview_ids(args, pairs))
    print(f"{n} new summaries -> {_paths(study)['summaries']}")


def cmd_score(args, study, llm_cfg) -> None:
    from interview_analysis.llm_coding.score import score_answers
    from interview_analysis.llm_coding.summarize import load_summaries

    pairs = _pairs(study)
    chat = _chat(args, llm_cfg)
    summaries = load_summaries(_paths(study)["summaries"], chat.model,
                               summary_prompt_version(study, llm_cfg))
    answer_ids = None
    if args.answers:
        lines = Path(args.answers).read_text(encoding="utf-8").splitlines()
        answer_ids = {line.strip() for line in lines if line.strip()}
    n = score_answers(pairs, study, llm_cfg, chat, _paths(study)["scores"], summaries,
                      run=args.run, answer_ids=answer_ids,
                      interview_ids=_interview_ids(args, pairs), limit=args.limit)
    print(f"{n} answers scored -> {_paths(study)['scores']}")


def cmd_review(args, study, llm_cfg) -> None:
    from interview_analysis.llm_coding.prompts import dimension_names
    from interview_analysis.llm_coding.review import collect, review_html, stats_text

    pairs = [p for p in _pairs(study) if p["interview_id"] == args.interview]
    if not pairs:
        raise SystemExit(f"no answers for interview {args.interview}")
    ids = {p["answer_id"] for p in pairs}
    variants, rows = collect(read_jsonl(_paths(study)["scores"]), ids, args.model)
    if not variants:
        raise SystemExit("this interview has not been scored yet")
    summaries = [s for s in read_jsonl(_paths(study)["summaries"])
                 if s["interview_id"] == args.interview
                 and (not args.model or s["model"] in args.model)]
    dims = dimension_names(study)
    out = study_outputs_dir(study) / "review" / f"{args.interview}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(review_html(args.interview, pairs, summaries, variants, rows, dims),
                   encoding="utf-8")
    print(stats_text(variants, rows, dims))  # counts only, safe to paste
    print(f"-> {out}  (local only, contains interview text)")


def cmd_codebook(args, study, llm_cfg) -> None:
    print(f"# Codebook: {study['name']}\n")
    print(render_codebook(study, llm_cfg.get("scoring", {}).get("status")))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m interview_analysis.llm_coding")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "summarize", "score", "review", "codebook"):
        p = sub.add_parser(name)
        p.add_argument("--study", required=True, help="name in configs/studies/ or a yaml path")
        p.add_argument("--llm-config", default=None, help="default configs/llm.yaml")
        if name in ("summarize", "score"):
            p.add_argument("--model", help="override the model, e.g. qwen2.5:7b")
            p.add_argument("--interview", action="append", help="interview id (repeatable)")
            p.add_argument("--limit-interviews", type=int, help="only the first N interviews")
        if name == "score":
            p.add_argument("--limit", type=int, help="only the first N answers")
            p.add_argument("--run", type=int, default=0,
                           help="0 = main run; 1, 2... = stability runs (other seed, temp)")
            p.add_argument("--answers", help="text file with one answer_id per line")
        if name == "review":
            p.add_argument("--interview", required=True, help="e.g. VM05-1-sync")
            p.add_argument("--model", action="append",
                           help="only these models (repeatable); default: all")
    args = ap.parse_args()
    study = load_study(args.study)
    llm_cfg = load_llm_config(args.llm_config)
    {"prepare": cmd_prepare, "summarize": cmd_summarize, "score": cmd_score,
     "review": cmd_review, "codebook": cmd_codebook}[args.cmd](args, study, llm_cfg)


if __name__ == "__main__":
    main()
