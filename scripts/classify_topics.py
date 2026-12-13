"""Classify every answer into the topics of the inductive pipeline (topics from notebook 06).

Rebuilds the table "answer -> topics mentioned" when only the list of topics is available
(topics_ema.csv, exported from notebook 06): a local LLM reads each question + answer and says
which topics the answer talks about, in two stages (first the themes, then the topics inside the
themes picked) so that each prompt stays short. Results are cached, so the run can be stopped and
started again; at the end they are written to outputs/<study>/topics/topic_mentions.csv
(answer_id, theme_id = topic id, empty when the answer has no topic; no text), which notebook 07
reads with SOURCE = "topics".

The topics file has one row per topic: theme_id, theme, topic_id, topic, n_participants.

    python scripts/classify_topics.py --study sync_async --model qwen2.5:7b \\
        --topics outputs/sync_async/topics/topics_ema.csv --min-participants 20
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from interview_analysis.analysis.theme_dynamics import (
    CLASSIFY_SYSTEM,
    exchange_text,
    hierarchical_ollama_judge,
    ollama_host,
    topic_tables,
)
from interview_analysis.config import load_llm_config, load_study, study_outputs_dir
from interview_analysis.llm_coding.io import read_jsonl


def make_classifier(chat, model: str, topics_csv, min_participants: int, cache):
    """The two-stage classifier, built the same way here and in notebook 07 (same cache keys)."""
    table, groups, group_text = topic_tables(topics_csv, min_participants)
    judge = hierarchical_ollama_judge(
        chat,
        model,
        groups,
        group_text,
        cache=cache,
        max_question_words=400,
        system=CLASSIFY_SYSTEM,
        label="Exchange",
    )
    return table, judge


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--study", default="sync_async")
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--topics", required=True, help="topics_ema.csv")
    p.add_argument("--min-participants", type=int, default=20)
    p.add_argument("--limit", type=int, default=None, help="only the first N answers (test)")
    args = p.parse_args()

    from interview_analysis.llm_coding.client import OllamaChat

    study = load_study(args.study)
    llm_cfg = load_llm_config()
    out = study_outputs_dir(study)
    pairs = pd.DataFrame(read_jsonl(out / "qa_pairs.jsonl"))
    if pairs.empty:
        raise SystemExit(f"no Q/A pairs in {out}: run `llm_coding prepare` first")
    answers = pairs.loc[~pairs["is_filler"]].head(args.limit)

    chat = OllamaChat(args.model, ollama_host(llm_cfg), llm_cfg.get("keep_alive"), think=False)
    cache = out / "topics" / "classification_cache.jsonl"
    table, classifier = make_classifier(chat, args.model, args.topics, args.min_participants, cache)
    texts = [
        exchange_text(q, a) for q, a in zip(answers["question"], answers["answer"], strict=True)
    ]
    names = dict(zip(table["theme_id"], table["name"], strict=True))
    print(
        f"{len(answers)} answers, {len(table)} topics in {table['group'].nunique()} themes "
        f"(>= {args.min_participants} participants)",
        flush=True,
    )

    start, picked = time.time(), []
    for i in range(0, len(texts), 50):
        picked += classifier(texts[i : i + 50], names)
        done = min(i + 50, len(texts))
        print(
            f"[classify] {done}/{len(texts)}  {(time.time() - start) / done:.1f}s/answer",
            flush=True,
        )

    rows = [
        {"answer_id": a, "theme_id": t}
        for a, ts in zip(answers["answer_id"], picked, strict=True)
        for t in (ts or [None])  # an answer with no topic is kept with an empty theme_id
    ]
    mentions = pd.DataFrame(rows, columns=["answer_id", "theme_id"]).drop_duplicates()
    path = out / "topics" / "topic_mentions.csv"
    mentions.to_csv(path, index=False)
    n_answers = mentions["answer_id"].nunique()
    print(f"done: {len(mentions)} (answer, topic) mentions in {n_answers} answers -> {path}")


if __name__ == "__main__":
    main()
