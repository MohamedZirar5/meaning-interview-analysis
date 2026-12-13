#!/bin/bash
# LLM coding of the answers with the codebook (`llm_coding score`) on one Izar GPU.
# From the repo folder on Izar:
#   test (10 answers):  sbatch --qos=debug --time=00:30:00 scripts/izar/score.sbatch --limit 10
#   full run:           sbatch scripts/izar/score.sbatch
# Extra arguments go to `llm_coding score` (e.g. --limit 10, --interview VM05-1-Sync).

#SBATCH --job-name=llm-score
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=score_%j.log

set -euo pipefail
source scripts/izar/start_ollama.sh

STUDY="${STUDY:-sync_async}"
MODEL="${MODEL:-qwen2.5:7b}"

python -m interview_analysis.llm_coding prepare --study "$STUDY"
python -m interview_analysis.llm_coding score --study "$STUDY" --model "$MODEL" "$@"
echo "done: outputs/$STUDY/llm_scores.jsonl"
