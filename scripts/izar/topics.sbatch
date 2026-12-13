#!/bin/bash
# Notebook 07, step 1: classify every answer into the topics, then run the solicitation judge
# (both variants used in the notebook). Everything is cached: if the job stops, submit it again.
# From the repo folder on Izar:
#   test (20 answers, no judge):  sbatch --qos=debug --time=00:30:00 scripts/izar/topics.sbatch --limit 20
#   full run (about 3 h):         sbatch scripts/izar/topics.sbatch
#   other study:                  sbatch --export=ALL,STUDY=obe_rotator scripts/izar/topics.sbatch
# Needs outputs/<study>/qa_pairs.jsonl (llm_coding prepare) and outputs/<study>/topics/topics_ema.csv.

#SBATCH --job-name=llm-topics
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=topics_%j.log

set -euo pipefail
source scripts/izar/start_ollama.sh

STUDY="${STUDY:-sync_async}"
MODEL="${MODEL:-qwen2.5:7b}"
TOPICS="${TOPICS:-outputs/$STUDY/topics/topics_ema.csv}"
MIN_PARTICIPANTS="${MIN_PARTICIPANTS:-20}"
JUDGE_VARIANTS="${JUDGE_VARIANTS:-default strict}"

python scripts/classify_topics.py --study "$STUDY" --model "$MODEL" --topics "$TOPICS" \
    --min-participants "$MIN_PARTICIPANTS" "$@"
if [[ "$*" == *--limit* ]]; then
    echo "test run (--limit): judge skipped"
    exit 0
fi
for variant in $JUDGE_VARIANTS; do
    python scripts/judge_themes.py --study "$STUDY" --model "$MODEL" --topics "$TOPICS" \
        --min-participants "$MIN_PARTICIPANTS" --judge-variant "$variant"
done
