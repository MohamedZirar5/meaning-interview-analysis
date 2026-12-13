# LLM runs on Izar (SCITAS GPU cluster)

The steps that call a local LLM run here on one V100 GPU with [Ollama](https://ollama.com):
for notebook 07, classifying the answers into topics and judging which topics each question
solicits (to tell spontaneous from elicited mentions); for notebooks 08-10, the LLM coding with the
codebook.

All commands run **on Izar**, from the repo folder, except `scp`, which runs **on your computer**.

## Once: setup

```bash
ssh <gaspar>@izar.hpc.epfl.ch
git clone <repo url> meaning-interview-analysis && cd meaning-interview-analysis
module load gcc python
python -m venv ~/venvs/interview && source ~/venvs/interview/bin/activate
pip install -e .
# Ollama in your home (no root needed): extract the Linux archive of Ollama's manual install
# (see its docs) into ~/ollama, so that ~/ollama/bin/ollama exists; models go to ~/ollama-models
export PATH=$HOME/ollama/bin:$PATH LD_LIBRARY_PATH=$HOME/ollama/lib/ollama OLLAMA_MODELS=$HOME/ollama-models
ollama serve > /dev/null 2>&1 &  ollama pull qwen2.5:7b;  kill %1
```

The data stay off GitHub: copy the transcripts and the inputs below with `scp` from your
computer, and delete them from Izar when you are done.

## Inputs

- `outputs/<study>/qa_pairs.jsonl`: `python -m interview_analysis.llm_coding prepare --study <study>`
- `outputs/<study>/topics/topics_ema.csv`: the topic list, one row per topic
  (`theme_id, theme, topic_id, topic, n_participants`), exported from the topic pipeline

## Jobs

| job | for | what it does | time (Sync/Async, 2,881 answers) |
|---|---|---|---|
| `topics.sbatch` | notebook 07 (spontaneous vs elicited topics) | classifies each answer into the topics, then runs the two solicitation judges (default and strict) on the questions | ~3 h |
| `eval_judge.sbatch` | notebook 07, choice of the judge | compares judge prompts and models on the hand-checked pairs of `judge_validation.csv` | ~30 min |
| `score.sbatch` | notebooks 08-10 (LLM coding with the codebook) | scores each answer on the codebook dimensions (`llm_coding score`) | ~3 h |

```bash
sbatch --qos=debug --time=00:30:00 scripts/izar/topics.sbatch --limit 20   # quick test
sbatch scripts/izar/topics.sbatch                                           # full run
sbatch --export=ALL,STUDY=obe_rotator scripts/izar/topics.sbatch            # another study
squeue -u $USER                                  # running? (empty = finished)
tail -n 3 $(ls -t topics_*.log | head -1)        # progress of the latest job
```

The jobs use the `cs-433` account (free); `STUDY`, `MODEL`, `TOPICS`, `MIN_PARTICIPANTS` and
`JUDGE_VARIANTS` can be changed with `--export=ALL,NAME=value`.

## Results back to your computer

```bash
scp <gaspar>@izar.hpc.epfl.ch:~/meaning-interview-analysis/outputs/sync_async/topics/topic_mentions.csv outputs/sync_async/topics/
scp <gaspar>@izar.hpc.epfl.ch:~/meaning-interview-analysis/outputs/sync_async/theme_dynamics/solicitation_cache.jsonl outputs/sync_async/theme_dynamics/
```

Then run notebook 07 (no LLM call: it reads the caches).
