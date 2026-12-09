# Detach from words to meaning: Interview Analysis

ML4Science project (CS-433, EPFL), project 2. Team: Mohamed, Ema, Christophe.

## Quick start

To run the LLM coding on one interview, from the repo folder:

```bash
# 1. Python environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[llm]"

# 2. Ollama (https://ollama.com) runs the model locally, nothing leaves the machine
ollama serve                     # not needed if the Ollama app is open
ollama pull qwen2.5:7b           # 7b to try things out, 14b (configs/llm.yaml) for real runs

# 3. The transcripts go in data/raw/sync_async/ (local only, see Data below),
#    or pass --data-dir to prepare
python -m interview_analysis.llm_coding prepare   --study sync_async
python -m interview_analysis.llm_coding score     --study sync_async --interview VM05-1-Sync --model qwen2.5:7b
python -m interview_analysis.llm_coding review    --study sync_async --interview VM05-1-Sync
```

The last command writes `outputs/sync_async/review/VM05-1-Sync.html`, open it in a browser to read the answers with their codes. For `score`, leave out `--interview` to run on every interview. `score` prints the time per answer and how long is left, and every stage can be stopped and started again. If Ollama complains about `think`, set `think: null` in `configs/llm.yaml`.

## Goal

This repo is a toolkit to analyse interviews from within-subject studies. In this kind of study every participant goes through each condition and is interviewed after each session, with the same interview grid. We want to find out whether people describe their experience differently from one condition to the other, and if so how.

Our main approach is now a context-aware LLM coding of the answers. A local LLM reads each answer together with its question (the previous exchanges and a short summary of the interview can be added, see below), and scores it on a few experiences defined in a coding protocol (floating, presence, calm...). Each score comes with a quote from the answer and a status (lived, hypothetical, denied, absent). Before using the scores, we check them against two humans coding the same answers blind. Then we compare the conditions within each participant, taking the session order into account.

Nothing about a specific study is hardcoded, it all lives in a study config. The Sync/Async study is the first one we use, but it shouldn't be the last.

## Why the LLM approach

Our first tries didn't separate the two conditions on the Sync/Async data: lexicon, word density, embeddings, sentiment (also with a model trained on speech), TF-IDF after removing each participant's baseline. The only clear signal was an order effect: what people talk about changes between their 1st and 2nd session.

We think there are two reasons. First, people differ from each other much more than from one condition to the other. Second, a word or a sentence loses most of its meaning out of context. In an interview, "yes, a bit" only means something with the question before it, and "it" often refers to something said three turns earlier. Counting words or embedding sentences can't see that, a model that reads the exchange can. And with a coding protocol, every rule is written down and can be checked by a human, which is not the case with clusters or embeddings.

The earlier work is not thrown away: the preprocessing (speaker roles, cleaning, question/answer pairs) is what the LLM pipeline runs on, and the within-participant analyses will be used on the LLM scores. Everything we tried, with the results, is in [docs/ideas.md](docs/ideas.md).

## The LLM pipeline

Everything runs locally with [Ollama](https://ollama.com), the interviews never leave our machines. The settings (model, temperature, context, scale) are in `configs/llm.yaml`, the coding protocol in the study config.

```bash
python -m interview_analysis.llm_coding prepare   --study sync_async  # question/answer pairs
python -m interview_analysis.llm_coding summarize --study sync_async  # one neutral summary per interview, only used with the context on
python -m interview_analysis.llm_coding score     --study sync_async  # scores, quotes and status for every answer
python -m interview_analysis.llm_coding review    --study sync_async  # the pilot interviews
python -m interview_analysis.llm_coding codebook  --study sync_async > codebook.md
```

`prepare` pairs each participant answer with everything the interviewer said before it. Short fillers ("yeah", "mm-hmm") are kept as context but not scored.

`score` makes one call per answer. The model gets the coding protocol, the question and the answer, with the condition names removed. The interview summary and the previous exchanges can be added (`context` in `configs/llm.yaml`), but with them the 7b model coded the context instead of the answer: half of its quotes came from there (notebook 05), so they are off by default. It has to answer in a fixed JSON format: for each dimension a quote, a short rationale, a status and a score from 0 to 4. We then check that the quote really is in the answer and that status and score fit together (absent or denied means 0). Each result is saved with the model, the prompt version, the seed and the temperature, so a run can always be traced back. Changing the codebook changes the prompt version, and the answers get scored again.

`review` writes one HTML page for the pilot interviews (`pilot_interviews` in the study config), or for the ones given with `--interview`. `summarize` and `score` take `--pilot` to run only on them. The study config also has a few `check_interviews` from other participants: leave them alone while tuning, and run `--check` once at the end to see if the prompt still works on new people. Every model and prompt version that scored them is shown side by side. At the top there are counts per variant and per interview, then you can filter by dimension and show only the answers where the variants disagree or where something was found. Questions and answers are shown as the model saw them, with the removed words. This is what we use to tune the prompt. It contains interview text, so it stays local.

`score --experiment <name>` runs one of the prompt experiments of `configs/llm.yaml` (`zero_shot`: the codebook without its examples, `score_first`: the score written before the reasoning, `with_context`: the summary and 2 previous exchanges given again, `earlier_question`: when the interviewer only said a few words that are not a question, like "No worries.", the earlier question is added). The first two test ideas of the LLM lecture, few-shot learning and chain of thought, against the normal prompt, and [notebooks/05_mohamed_prompt-ablation.ipynb](notebooks/05_mohamed_prompt-ablation.ipynb) compares them.

`codebook` prints the coding protocol. The humans get the exact same text as the model.

Outputs go to `outputs/<study>/` (gitignored). Every stage skips what is already done, so you can stop it and start again.

The prompt is tuned on a few pilot interviews (listed once in the study config, the validation notebook reads the same list), then frozen. After that two of us code a sample of answers by hand, blind, from the other interviews, and we only keep the dimensions where the model agrees with us about as well as we agree with each other ([notebooks/04_mohamed_llm-validation.ipynb](notebooks/04_mohamed_llm-validation.ipynb)).

## Status

Status: `idea` → `in progress` → `explored` (notebook) → `done` (in `src/`, reviewed)

| Step | Who | Where (planned) | Status |
|---|---|---|---|
| Speaker role correction (SPEAKER_00 is the participant in only 41/78 interviews) | Christophe | `preprocessing/speakers.py` | done (in review) |
| Linguistic features: latency, question/answer types | Christophe | `features/linguistic.py`, `preprocessing/turns.py` | explored: confirmation questions get faster answers (both studies), no condition effect |
| LASSO / Random Forest to find salient features | Christophe | `analysis/predictive.py` | explored: order-corrected decoding at chance, positive control (session order) 84% |
| Question/answer pairs | Mohamed | `preprocessing/qa_pairs.py` | done |
| Pipeline: summaries, scoring, quote and consistency checks | Ema | `llm_coding/` | in progress |
| Coding dimensions and codebook | Ema + everyone | `configs/studies/sync_async.yaml` | done: 7 of Ema's topics (her definitions), our examples on 3 of them |
| Prompt tuning on pilot interviews | everyone | `llm_coding review` | done: full run on the 7 dimensions with qwen2.5:7b (2,880 answers) |
| Prompt experiments: few-shot, chain of thought, context | Mohamed | `notebooks/05_mohamed_prompt-ablation.ipynb` | done on the 4 draft dimensions: context off, few-shot and quote first kept |
| Human validation | Mohamed + everyone for the coding | `notebooks/04_mohamed_llm-validation.ipynb` | sheets ready (80 answers, 3 coders), waits for the hand coding |
| Condition comparison on the LLM scores | Mohamed | `notebooks/06_mohamed_condition-comparison.ipynb` | done, provisional until the validation: no Sync/Async difference on any dimension, an order effect on recognising yourself in the image |
| Inductive topic exploration with the LLM (no fixed topics: units per answer → clusters → named topics → themes) | Ema | `topics/`, `notebooks/04_ema_topic-exploration.ipynb` | in progress: full run done (2,731 answers, 163 topic candidates in 26 themes), team review to freeze them |
| Enrich the existing knowledge graph with the LLM scores | Ema | `knowledge_graph/` | idea |

Please update this table in your PRs.

## Repo layout

```
configs/        study configs (one yaml per study) + LLM settings
docs/           ideas, data notes, literature, meeting notes
notebooks/      explorations (one person, one idea per notebook)
src/interview_analysis/
    preprocessing/   speaker turns, roles, cleaning, question/answer pairs
    llm_coding/      summaries, scoring, review page, codebook
    topics/          inductive topics: units per answer, clusters, named topics, themes
    features/        embeddings, linguistic features, participant baseline
    analysis/        mixed models, per-question, topics, predictive
    knowledge_graph/ enrichment of the existing KG
tests/
data/           NOT in git (see below)
outputs/        NOT in git
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
nbstripout --install             # strips notebook outputs on commit, please do it
```

For the LLM part you also need Ollama, see Quick start above.

## Data

**The interviews are sensitive. They never go on GitHub.** `data/` and `outputs/` are gitignored, and so are csv / audio files in general. Ask the team for access and put the files locally under `data/raw/<study_name>/`. No cloud LLM APIs on the transcripts, local models only.

More in [docs/data.md](docs/data.md).

## Adding a new study

1. Copy `configs/studies/_template.yaml` to `configs/studies/<my_study>.yaml`.
2. Fill in the conditions, the column mapping (your column names to ours), the speaker labels, the filler words, the words to hide from the LLM and the coding dimensions.
3. Put the transcripts in `data/raw/<my_study>/` (local only).
4. Run the pipeline with `--study <my_study>`.

If you find yourself writing `"sync"` or a column name directly in `src/`, it probably belongs in the config instead.

## Working together

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: one branch per idea, PRs into `main`, and a small presentation of what each of us did at the end of every week.
