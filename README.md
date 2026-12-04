# interview-analysis-ml

ML4Science project (CS-433, EPFL), project 2. Team: Mohamed, Ema, Christophe.

## Goal

This repo is a toolkit to analyse interviews from within-subject studies. In this kind of study every participant goes through each condition and is interviewed after each session, with the same interview grid. We want to find out, with ML and NLP methods, whether people describe their experience differently from one condition to the other, and if so how.

The idea is to have one pipeline that any study can plug into: load the transcripts, fix and clean the speaker turns, extract features (sentiment, words, embeddings, linguistic markers, LLM-coded experiences), then compare conditions while taking the participant and the session order into account. Nothing about a specific study is hardcoded, it all lives in a study config. The Sync/Async study is the first one we use, but it shouldn't be the last.

Concretely we want to end up with:

- a reusable preprocessing step (speaker roles, cleaning, question/answer pairs)
- a set of features that can be computed on any study
- analyses that compare conditions within each participant instead of mixing everyone together
- a context-aware LLM coding of the answers, checked against human coding
- results that can be added to the existing knowledge graph

## Where we are

On the Sync/Async data, the existing pipeline (word/phrase analysis + knowledge graph) and our first tries don't separate the two conditions. The clear signal so far is an order effect: what people talk about changes between their 1st and 2nd session. Our current guess is that differences between people are much bigger than differences between conditions, and that phrases lose a lot of meaning out of context. The ideas below mostly try to work around those two problems. Details in [docs/ideas.md](docs/ideas.md).

## Status of the ideas

Status: `idea` → `in progress` → `explored` (notebook) → `done` (in `src/`, reviewed)

| Idea | Who | Where (planned) | Status |
|---|---|---|---|
| Speaker role correction (SPEAKER_00 is the participant in only 41/78 interviews) | Christophe | `preprocessing/speakers.py` | explored |
| Lexicon / density / embeddings to separate conditions | Christophe | `features/`, `analysis/predictive.py` | explored, no separation |
| Topic clustering (K-Means, 6 themes) → order effect | Christophe | `analysis/topics.py` | explored |
| LASSO / Random Forest to find salient features | Christophe | `analysis/predictive.py` | idea |
| Linguistic features: latency, think vs see, tenses, metaphors, active/passive | Christophe | `features/linguistic.py` | idea |
| 1. Remove each participant's baseline (sentiment, then words used) | Mohamed | `notebooks/01_mohamed_within-participant.ipynb` (sentiment), `notebooks/02_mohamed_within-participant-tfidf.ipynb` (TF-IDF) → `features/baseline.py` | explored: sentiment no effect; words order yes / condition no |
| 2. Mixed model (condition + order + participant) instead of clustering | Mohamed | `analysis/mixed_models.py` | explored |
| 3. Compare answers question by question | Mohamed | `preprocessing/qa_pairs.py`, `analysis/per_question.py` | explored |
| 4. Sentiment with a model fine-tuned on transcribed speech (CMU-MOSEI) | Mohamed | `notebooks/03_mohamed_speech-sentiment.ipynb` | explored: better on speech, still no condition effect |
| Different embedding model (trained on transcribed speech) | Mohamed | `features/embeddings.py` | idea |
| Context-aware LLM coding (local model, coding protocol, 0-4 scores + quotes) | Ema | `llm_coding/` | in progress |
| Human validation of the LLM scores | Mohamed | `llm_coding/validation.py` | idea |
| Inductive topic exploration with the LLM (no fixed topics: units per answer → clusters → named topics) | Ema | `topics/` | in progress (extraction + clustering + naming written, full run pending) |
| Enrich the existing knowledge graph with the LLM scores | Ema | `knowledge_graph/` | idea |
| Vocal / audio features | ? | — | later, if we have time |

Please update this table in your PRs. More details on each idea in [docs/ideas.md](docs/ideas.md).

## Repo layout

Roughly (this will move as we go):

```
configs/        study configs (one yaml per study) + LLM settings
docs/           ideas, data notes, literature, meeting notes
notebooks/      explorations (one person, one idea per notebook)
src/interview_analysis/
    preprocessing/   speakers, cleaning, question/answer pairs
    features/        embeddings, linguistic features, participant baseline
    analysis/        topics, mixed models, per-question, predictive, checks
    llm_coding/      summaries, LLM scoring, human validation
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

For the LLM part you also need [Ollama](https://ollama.com) running locally with the model from `configs/llm.yaml`.

## Data

**The interviews are sensitive. They never go on GitHub.** `data/` and `outputs/` are gitignored, and so are csv / audio files in general. Ask the team for access and put the files locally under `data/raw/<study_name>/`. Also: no cloud LLM APIs on the transcripts, local models only.

More in [docs/data.md](docs/data.md).

## Adding a new study

1. Copy `configs/studies/_template.yaml` to `configs/studies/<my_study>.yaml`.
2. Fill in the conditions, the column mapping (your column names → ours), the speaker labels, the filler words and, if you want the LLM coding, the coding dimensions.
3. Put the transcripts in `data/raw/<my_study>/` (local only).
4. Load it by name from the code / notebooks (the config loader isn't written yet).

If you find yourself writing `"sync"` or a column name directly in `src/`, it probably belongs in the config instead.

## Working together

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: one branch per idea, PRs into `main`, and a small presentation of what each of us did at the end of every week.
