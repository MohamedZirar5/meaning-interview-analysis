"""Run the solicitation judge of notebook 06 outside the notebook (e.g. on a GPU node).

For every distinct interviewer question, a local LLM says which topics the question asks about.
The answers fill the cache `outputs/<study>/theme_dynamics/solicitation_cache.jsonl`; notebook 06
then reads it and makes no LLM call (the topics and question texts are built exactly as in the
notebook, so the cache keys match). Run it once per judge variant used in the notebook:

    python scripts/judge_themes.py --study sync_async --model qwen2.5:7b \
        --topics outputs/sync_async/topics/topics_ema.csv --judge-variant strict
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from interview_analysis.analysis.theme_dynamics import (
    TOPIC_JUDGES,
    OllamaJudge,
    ollama_host,
    solicitations,
    topic_judge,
    topic_tables,
)
from interview_analysis.config import load_llm_config, load_study, study_outputs_dir
from interview_analysis.llm_coding.client import OllamaChat
from interview_analysis.llm_coding.io import read_jsonl


class Timed:
    """Prints progress every 50 distinct questions (the judge calls the model once per question)."""

    def __init__(self, judge: OllamaJudge, total: int):
        self.judge, self.total, self.start = judge, total, time.time()

    def __call__(self, questions: list[str], themes: dict) -> list[list]:
        out = []
        for i in range(0, len(questions), 50):
            out += self.judge(questions[i : i + 50], themes)
            done = min(i + 50, len(questions))
            rate = (time.time() - self.start) / done
            print(f"[judge] {done}/{self.total}  {rate:.1f}s/question", flush=True)
        return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", default="sync_async")
    p.add_argument("--topics", required=True, help="topics file (as for classify_topics.py)")
    p.add_argument("--min-participants", type=int, default=20)
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument(
        "--judge-variant",
        choices=TOPIC_JUDGES,
        default="default",
        help="default, strict or strict-flat (compare them with scripts/eval_judge.py)",
    )
    args = p.parse_args()

    study = load_study(args.study)
    llm_cfg = load_llm_config()
    out = study_outputs_dir(study)
    pairs = pd.DataFrame(read_jsonl(out / "qa_pairs.jsonl"))
    if pairs.empty:
        raise SystemExit(f"no Q/A pairs in {out}: run `llm_coding prepare` first")
    answers = pairs.loc[~pairs["is_filler"], ["answer_id", "question"]]
    themes, groups, group_text = topic_tables(args.topics, args.min_participants)
    print(
        f"{len(answers)} answers, {answers['question'].nunique()} distinct questions, "
        f"{len(themes)} topics in {len(groups)} themes, judge: {args.judge_variant}"
    )

    chat = OllamaChat(args.model, ollama_host(llm_cfg), llm_cfg.get("keep_alive"), think=False)
    cache = out / "theme_dynamics" / "solicitation_cache.jsonl"
    judge = topic_judge(args.judge_variant, chat, args.model, groups, group_text, cache=cache)
    solicited = solicitations(answers, themes, Timed(judge, answers["question"].nunique()))
    print(f"done: {len(solicited)} (answer, theme) solicitations -> {cache}")


if __name__ == "__main__":
    main()
