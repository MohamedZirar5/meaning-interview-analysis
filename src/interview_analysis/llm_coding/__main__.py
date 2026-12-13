"""Command line for the LLM coding pipeline.

    python -m interview_analysis.llm_coding prepare   --study sync_async [--data-dir data]
    python -m interview_analysis.llm_coding summarize --study sync_async --limit-interviews 1
    python -m interview_analysis.llm_coding score     --study sync_async --limit 20
    python -m interview_analysis.llm_coding score     --study sync_async --pilot
    python -m interview_analysis.llm_coding score     --study sync_async --pilot --experiment zero_shot
    python -m interview_analysis.llm_coding review    --study sync_async  # pilot interviews
    python -m interview_analysis.llm_coding review    --study sync_async --interview VM05-1-Sync
    python -m interview_analysis.llm_coding codebook  --study sync_async > codebook.md
    python -m interview_analysis.llm_coding summarize-topics --study sync_async --model qwen2.5:7b
    python -m interview_analysis.llm_coding export    --study sync_async --model qwen2.5:7b

Outputs go to outputs/<study>/ (gitignored). Every stage skips what is already done,
so you can stop with Ctrl-C and start again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from interview_analysis.config import (
    inside_repo,
    load_llm_config,
    load_study,
    match_interview_ids,
    study_data_dir,
    study_outputs_dir,
    with_experiment,
)
from interview_analysis.llm_coding.io import read_jsonl, write_jsonl
from interview_analysis.llm_coding.prompts import render_codebook, summary_prompt_version


def _paths(study: dict) -> dict[str, Path]:
    out = study_outputs_dir(study)
    return {"qa": out / "qa_pairs.jsonl", "summaries": out / "summaries.jsonl",
            "scores": out / "llm_scores.jsonl", "topic_summaries": out / "topic_summaries.jsonl",
            "export": out / "coding_results.xlsx"}


def cmd_prepare(args, study) -> None:
    from interview_analysis.preprocessing.qa_pairs import build_qa_pairs
    from interview_analysis.preprocessing.turns import (
        PARTICIPANT,
        add_metadata,
        add_roles,
        build_turns,
        clean_turns,
        load_segments,
    )

    data_dir = inside_repo(args.data_dir) if args.data_dir else study_data_dir(study)
    if not data_dir.exists():
        raise SystemExit(f"no data at {data_dir}: see data_dir in the study config, "
                         "or pass --data-dir")
    unknown = study.get("speakers", {}).get("unknown_label")
    fillers = study.get("fillers", [])
    turns = build_turns(load_segments(data_dir), skip_speakers=[unknown] if unknown else [])
    turns = add_roles(add_metadata(turns, study), study)
    pairs = build_qa_pairs(clean_turns(turns, fillers), fillers)
    write_jsonl(_paths(study)["qa"], pairs.to_dict("records"))

    # counts and recording names only, no text: safe to share in a meeting
    speakers = turns.drop_duplicates(["recording", "speaker"])
    with_role = set(speakers.loc[speakers["role"].notna(), "recording"])
    no_role = speakers[speakers["role"].isna()]
    single = sorted(set(no_role["recording"]) - with_role)
    extra = sorted(set(no_role["recording"]) & with_role)
    participant = speakers.loc[speakers["role"] == PARTICIPANT, "speaker"].value_counts()
    n_fill = int(pairs["is_filler"].sum())
    print(f"{turns['recording'].nunique()} recordings, {pairs['interview_id'].nunique()} "
          f"interviews, {len(pairs)} answers ({n_fill} fillers, {len(pairs) - n_fill} to score)")
    print(f"participant speaker label per recording: {participant.to_dict()}")
    print(f"left out, single speaker: {single}")
    print(f"extra speaker left out: {extra}")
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


def _pilot(study, check: bool = False) -> list[str]:
    key = "check_interviews" if check else "pilot_interviews"
    ids = list(dict.fromkeys(study.get(key) or []))
    if not ids:
        raise SystemExit(f"no {key} in the study yaml: add some, or pass --interview")
    return ids


def _interview_ids(args, pairs, study) -> list[str] | None:
    if args.limit_interviews and not (args.pilot or args.check or args.interview):
        return sorted({p["interview_id"] for p in pairs})[: args.limit_interviews]
    if args.pilot or args.check:
        ids = _pilot(study, args.check)
    elif args.interview:
        ids = args.interview
    else:
        return None
    return match_interview_ids(ids, pairs)


def cmd_summarize(args, study, llm_cfg) -> None:
    from interview_analysis.llm_coding.summarize import summarize_interviews

    pairs = _pairs(study)
    n = summarize_interviews(pairs, study, llm_cfg, _chat(args, llm_cfg),
                             _paths(study)["summaries"], _interview_ids(args, pairs, study))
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
        lines = inside_repo(args.answers, (".txt",)).read_text(encoding="utf-8").splitlines()
        answer_ids = {line.strip() for line in lines if line.strip()}
    n = score_answers(pairs, study, llm_cfg, chat, _paths(study)["scores"], summaries,
                      run=args.run, answer_ids=answer_ids,
                      interview_ids=_interview_ids(args, pairs, study), limit=args.limit)
    print(f"{n} answers scored -> {_paths(study)['scores']}")


def cmd_review(args, study, llm_cfg) -> None:
    from interview_analysis.llm_coding.prompts import dimension_names, scoring_prompt_version
    from interview_analysis.llm_coding.review import collect, review_html, stats_text

    # prompt version -> experiment name, to label the columns of the page
    names = {scoring_prompt_version(study, with_experiment(llm_cfg, n)): n or "baseline"
             for n in [None, *(llm_cfg.get("experiments") or {})]}
    if args.interview:
        ids = list(dict.fromkeys(args.interview))
        name = ids[0] if len(ids) == 1 else "selection"
    else:
        ids, name = _pilot(study, args.check), "check" if args.check else "pilot"
    all_pairs = _pairs(study)
    ids = match_interview_ids(ids, all_pairs)
    interviews = {i: [p for p in all_pairs if p["interview_id"] == i] for i in ids}
    answer_ids = {p["answer_id"] for ps in interviews.values() for p in ps}
    dims = dimension_names(study)
    variants, rows = collect(read_jsonl(_paths(study)["scores"]), answer_ids, args.model, dims)
    if not variants:
        raise SystemExit("none of these interviews has been scored yet")
    scored = {a for r in rows.values() for a in r}
    not_scored = [i for i, ps in interviews.items() if not any(p["answer_id"] in scored for p in ps)]
    summaries = [s for s in read_jsonl(_paths(study)["summaries"])
                 if s["interview_id"] in interviews
                 and (not args.model or s["model"] in args.model)]
    out = study_outputs_dir(study) / "review" / f"{name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(review_html(name, interviews, summaries, variants, rows, dims, study, names),
                   encoding="utf-8")
    n_todo = sum(not p["is_filler"] for ps in interviews.values() for p in ps)
    print(f"{len(interviews)} interview(s), {n_todo} answers to score")
    if not_scored:
        print(f"not scored yet: {not_scored}")
    print(stats_text(variants, rows, dims, names))  # counts only, safe to paste
    print(f"-> {out}  (local only, contains interview text)")


def _main_run(args, study, llm_cfg):
    """Model, scoring prompt version, score rows and codes of the main run used for the export."""
    from interview_analysis.llm_coding.prompts import dimension_names, scoring_prompt_version
    from interview_analysis.llm_coding.results import main_codes

    model = args.model or llm_cfg["model"]
    version = scoring_prompt_version(study, llm_cfg)
    scores = read_jsonl(_paths(study)["scores"])
    codes = main_codes(scores, model, version, dimension_names(study))
    if not codes:
        raise SystemExit(f"no scores of {model} with the current prompt (version {version}): "
                         "run `score` first, or pass the --model that scored")
    return model, version, scores, codes


def cmd_summarize_topics(args, study, llm_cfg) -> None:
    from interview_analysis.llm_coding.prompts import dimension_names
    from interview_analysis.llm_coding.results import mentions
    from interview_analysis.llm_coding.summarize import summarize_topics

    pairs = _pairs(study)
    _, version, _, codes = _main_run(args, study, llm_cfg)
    found = mentions(pairs, codes, dimension_names(study))
    ids = _interview_ids(args, pairs, study)
    if ids is not None:
        found = {k: v for k, v in found.items() if k[0] in ids}
    n = summarize_topics(found, study, llm_cfg, _chat(args, llm_cfg),
                         _paths(study)["topic_summaries"], version)
    print(f"{n} new topic summaries -> {_paths(study)['topic_summaries']}")


def cmd_export(args, study, llm_cfg) -> None:
    from datetime import datetime

    from interview_analysis.llm_coding.export import (
        answers_sheet,
        interviews_sheet,
        read_decision,
        readme_lines,
        write_excel,
    )
    from interview_analysis.llm_coding.prompts import dimension_names
    from interview_analysis.llm_coding.results import mentions, topic_table
    from interview_analysis.llm_coding.summarize import load_topic_summaries

    pairs = _pairs(study)
    dims = dimension_names(study)
    model, version, scores, codes = _main_run(args, study, llm_cfg)
    found = mentions(pairs, codes, dims)
    summaries = load_topic_summaries(_paths(study)["topic_summaries"], model, study, version)
    interviews = interviews_sheet(topic_table(pairs, codes, dims), found, summaries)
    to_score = {p["answer_id"] for p in pairs if not p["is_filler"]}
    info = {
        "command": f"python -m interview_analysis.llm_coding export --study {study['name']} "
                   f"--model {model}",
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": model,
        "model_digest": next((r["model_digest"] for r in scores if r["model"] == model
                              and r["prompt_version"] == version), None),
        "prompt_version": version,
        "n_interviews": len({p["interview_id"] for p in pairs}),
        "n_scored": len(to_score & set(codes)),
        "n_not_scored": len(to_score - set(codes)),
    }
    decision = read_decision(study_outputs_dir(study) / "validation" / "decision.csv")
    out = inside_repo(args.out, (".xlsx",)) if args.out else _paths(study)["export"]
    write_excel(out, {"interviews": interviews, "answers": answers_sheet(pairs, codes, dims)},
                readme_lines(study, llm_cfg, info, decision))
    # counts only, no text: safe to paste
    missing = sum(1 for r in interviews if r["mentions"] and not r["summary"])
    print(f"{info['n_interviews']} interviews x {len(dims)} topics, {info['n_scored']} answers "
          f"({info['n_not_scored']} not scored)")
    if missing:
        print(f"{missing} topic summaries missing: run `summarize-topics` first")
    if not decision:
        print("no human validation yet (notebook 09): the README tab says so")
    print(f"-> {out}  (local only, contains interview text)")


def cmd_codebook(study, llm_cfg) -> None:
    print(f"# Codebook: {study['name']}\n")
    print(render_codebook(study, llm_cfg.get("scoring", {}).get("status")))


COMMANDS = ("prepare", "summarize", "score", "review", "codebook", "summarize-topics", "export")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m interview_analysis.llm_coding")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        p.add_argument("--study", required=True, help="study name, a yaml file in configs/studies/")
        p.add_argument("--llm-config", default=None, help="name of a yaml file in configs/, default llm")
        if name == "prepare":
            p.add_argument("--data-dir", help="folder with the transcripts, "
                           "default: data_dir of the study config")
        if name in ("summarize", "score", "summarize-topics", "export"):
            p.add_argument("--model", help="override the model, e.g. qwen2.5:7b (for "
                           "summarize-topics and export: the model that scored)")
        if name in ("summarize", "score", "summarize-topics"):
            p.add_argument("--interview", action="append", help="interview id (repeatable)")
            p.add_argument("--limit-interviews", type=int, help="only the first N interviews")
            p.add_argument("--pilot", action="store_true",
                           help="only the pilot_interviews of the study yaml")
        if name == "export":
            p.add_argument("--out", help="the .xlsx file to write, default "
                           "outputs/<study>/coding_results.xlsx")
        if name == "score":
            p.add_argument("--limit", type=int, help="only the first N answers")
            p.add_argument("--run", type=int, default=0,
                           help="0 = main run; 1, 2... = stability runs (other seed, temp)")
            p.add_argument("--answers", help="text file with one answer_id per line")
            p.add_argument("--experiment", help="name in `experiments` of the LLM config, "
                           "e.g. zero_shot")
        if name == "review":
            p.add_argument("--interview", action="append",
                           help="e.g. VM05-1-Sync (repeatable); default: pilot_interviews "
                           "of the study yaml")
            p.add_argument("--model", action="append",
                           help="only these models (repeatable); default: all")
        if name in ("summarize", "score", "review", "summarize-topics"):
            p.add_argument("--check", action="store_true",
                           help="only the check_interviews of the study yaml (at the end)")
    return ap


def main() -> None:
    args = _parser().parse_args()
    study = load_study(args.study)
    llm_cfg = with_experiment(load_llm_config(args.llm_config), getattr(args, "experiment", None))
    if args.cmd == "prepare":
        cmd_prepare(args, study)
    elif args.cmd == "codebook":
        cmd_codebook(study, llm_cfg)
    else:
        run = {"summarize": cmd_summarize, "score": cmd_score, "review": cmd_review,
               "summarize-topics": cmd_summarize_topics, "export": cmd_export}[args.cmd]
        run(args, study, llm_cfg)


if __name__ == "__main__":
    main()
