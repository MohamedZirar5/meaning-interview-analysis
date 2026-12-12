"""Compare solicitation judges on the (question, topic) pairs annotated by hand.

Reads `outputs/<study>/theme_dynamics/judge_validation.csv` (column `hand` filled, as in
notebook 06), runs each judge variant with each model on the annotated questions only, and prints
the agreement with the hand labels. Use it to choose the judge before re-running the whole corpus:

    python scripts/eval_judge.py --topics outputs/sync_async/topics/topics_ema.csv \
        --models qwen2.5:7b qwen2.5:32b --variants default strict strict-flat

Answers go to the usual solicitation cache, so the variant chosen is already partly done.
The output has scores only, no interview text.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from interview_analysis.analysis.theme_dynamics import (
    TOPIC_JUDGES,
    ollama_host,
    solicitations,
    topic_judge,
    topic_tables,
)
from interview_analysis.config import load_llm_config, load_study, study_outputs_dir
from interview_analysis.llm_coding.client import OllamaChat
from interview_analysis.llm_coding.io import read_jsonl


def read_validation(path) -> pd.DataFrame:
    """The hand-checked pairs; Excel may have saved the file with ';' and its own encoding."""
    try:
        v = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        v = pd.read_csv(path, sep=None, engine="python", encoding="cp1252")
    v = v.dropna(subset=["hand"])
    v["hand"] = v["hand"].astype(int)
    return v


def scores(hand: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((hand == 1) & (pred == 1)).sum())
    return {
        "agreement": float(np.mean(hand == pred)),
        "kappa": float(cohen_kappa_score(hand, pred)),
        "says_yes": int(pred.sum()),
        "yes_right": tp,  # of the pairs the judge calls solicited, how many are (precision)
        "missed": int(((hand == 1) & (pred == 0)).sum()),  # solicited by hand, missed by the judge
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", default="sync_async")
    p.add_argument("--topics", required=True, help="topics_ema.csv")
    p.add_argument("--min-participants", type=int, default=20)
    p.add_argument("--models", nargs="+", default=["qwen2.5:7b"])
    p.add_argument("--variants", nargs="+", choices=TOPIC_JUDGES, default=list(TOPIC_JUDGES))
    p.add_argument(
        "--validation", help="default: outputs/<study>/theme_dynamics/judge_validation.csv"
    )
    args = p.parse_args()

    study = load_study(args.study)
    out = study_outputs_dir(study)
    valid = read_validation(args.validation or out / "theme_dynamics" / "judge_validation.csv")
    # the question text from qa_pairs, not from the csv (Excel can change spaces and line breaks)
    pairs = pd.DataFrame(read_jsonl(out / "qa_pairs.jsonl"))[["answer_id", "question"]]
    answers = pairs[pairs["answer_id"].isin(valid["answer_id"])].drop_duplicates("answer_id")
    themes, groups, group_text = topic_tables(args.topics, args.min_participants)
    unknown = set(valid["theme_id"]) - set(themes["theme_id"])
    if unknown:
        raise SystemExit(f"topics not in {args.topics} (old validation file?): {sorted(unknown)}")
    print(
        f"{len(valid)} hand-checked pairs, {answers['question'].nunique()} distinct questions, "
        f"{int(valid['hand'].sum())} solicited by hand"
    )

    llm_cfg = load_llm_config()
    host = ollama_host(llm_cfg)
    cache = out / "theme_dynamics" / "solicitation_cache.jsonl"
    rows = []
    for model in args.models:
        chat = OllamaChat(model, host, llm_cfg.get("keep_alive"), think=False)
        for variant in args.variants:
            judge = topic_judge(variant, chat, model, groups, group_text, cache=cache)
            sol = solicitations(answers, themes, judge)
            said = set(zip(sol["answer_id"], sol["theme_id"], strict=True))
            pred = np.array(
                [
                    (a, t) in said
                    for a, t in zip(valid["answer_id"], valid["theme_id"], strict=True)
                ],
                dtype=int,
            )
            rows.append(
                {"model": model, "variant": variant, **scores(valid["hand"].to_numpy(), pred)}
            )
            print(f"{model} / {variant}: kappa {rows[-1]['kappa']:.2f}", flush=True)
    print()
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()