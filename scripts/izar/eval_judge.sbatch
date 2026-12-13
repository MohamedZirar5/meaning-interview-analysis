#!/bin/bash
# Compare the solicitation judges (3 prompts x the models given) on the hand-checked pairs of
# outputs/<study>/theme_dynamics/judge_validation.csv (notebook 07, section 6).
# From the repo folder on Izar, after `ollama pull` of the models on the login node:
#   sbatch scripts/izar/eval_judge.sbatch
#   sbatch scripts/izar/eval_judge.sbatch --models qwen2.5:7b qwen2.5:32b

#SBATCH --job-name=judge-eval
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=eval_%j.log

set -euo pipefail
source scripts/izar/start_ollama.sh

STUDY="${STUDY:-sync_async}"
TOPICS="${TOPICS:-outputs/$STUDY/topics/topics_ema.csv}"
MIN_PARTICIPANTS="${MIN_PARTICIPANTS:-20}"

python scripts/eval_judge.py --study "$STUDY" --topics "$TOPICS" \
    --min-participants "$MIN_PARTICIPANTS" "$@"
