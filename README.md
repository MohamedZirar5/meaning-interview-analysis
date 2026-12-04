# interview-analysis-ml

ML4Science project (CS-433, EPFL), project 2. Team: Mohamed, Ema, Christophe.

## Goal

We have interviews from a within-subject study: every participant does a **CONDITION_A** and a **CONDITION_B** session and is interviewed after each one, using the same interview grid. The question is whether people describe their experience differently depending on the condition.

So far the answer is "not visibly". The existing pipeline (word/phrase analysis + knowledge graph) and our first tries (lexicon, density, embeddings, clustering) don't separate CONDITION_A from CONDITION_B. The one clear signal is an **order effect**: people talk more about the body and floating after the 1st session, and more about the visual scene after the 2nd (often comparing it with the first: "this time", "last time"...).

Our working hypothesis is that differences between people are much bigger than differences between conditions, and that phrases taken out of context lose too much meaning. Each idea below tries to work around one of those two problems.

We try to keep the code **generic**: nothing about the conditions is hardcoded, it all lives in a study config. Sync/Async is just the first study we plug in.

## Status of the ideas

Status: `idea` → `in progress` → `explored` (notebook) → `done` (in `src/`, reviewed)

| Idea | Who | Where (planned) | Status |
|---|---|---|---|
| Speaker role correction (SPEAKER_00 is the participant in only 41/78 interviews) | Christophe | `preprocessing/speakers.py` | explored |
| Lexicon / density / embeddings to separate conditions | Christophe | `features/`, `analysis/predictive.py` | explored, no separation |
| Topic clustering (K-Means, 6 themes) → order effect | Christophe | `analysis/topics.py` | explored |
| LASSO / Random Forest to find salient features | Christophe | `analysis/predictive.py` | idea |
| Linguistic features: latency, think vs see, tenses, metaphors, active/passive | Christophe | `features/linguistic.py` | idea |
| 1. Remove each participant's baseline before clustering | Mohamed | `features/baseline.py` | idea |
| 2. Mixed model (condition + order + participant) instead of clustering | Mohamed | `analysis/mixed_models.py` | idea |
| 3. Compare answers question by question | Mohamed | `preprocessing/qa_pairs.py`, `analysis/per_question.py` | idea |
| 4. Clean the input: UNKNOWN turns, filler answers, check length effect | Mohamed | `preprocessing/cleaning.py`, `analysis/checks.py` | idea |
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
docs/           ideas, data notes, coding protocol, literature, meeting notes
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
