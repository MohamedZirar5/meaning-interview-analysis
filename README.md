# Detach from words to meaning: Interview Analysis

ML4Science project (CS-433, EPFL), project 2, in collaboration with the Laboratory of Cognitive Neuroscience (LNCO) at EPFL, which ran the studies and provided the interviews. Many thanks to Bruno Herbelin for his supervision.

Team: Mohamed Zirar, Ema Greganova, Christophe Bitar (mohamed.zirar@epfl.ch, ema.greganova@epfl.ch, christophe.bitar@epfl.ch).

Participants of virtual reality studies on out-of-body experiences were interviewed after each session. In the main study, Sync/Async, every participant went through both conditions in random order, with the same interview after each session. We ask whether the form of the questions, the condition and the session order leave a trace in what people say: first with features of the transcripts (timing, words, sentiment), then with a local LLM that reads each answer with its question. Nothing about a study is hardcoded, it all lives in a study config, so the same code runs on other within-subject interview studies (we also used it on a second study, Rotator).

## Results

Sync/Async study: 38 participants, 76 interviews.

| Question | What we found | Notebooks |
|---|---|---|
| Q1. Does the form of a question shape the answer? | Yes. Confirmation questions get the fastest answers (latency 0.57 times that of other questions, p < .001; 0.60 in the Rotator study, p = .010), mostly a plain "yes". | 04 |
| Q2. Does the condition leave a trace? | No. Not in the latency (ratio 0.95 [0.87, 1.05], BF10 = 0.20), the vocabulary, the sentiment (p ≥ .70), TF-IDF (26%, below chance) or a decoder (71%, corrected p = .10). Not in the topics either (all p_BH = 1.00), nor in the two LLM scores we could validate (floating and relaxation, p_FDR = .30). With 38 participants we rule out effects above d_z = 0.47, not smaller ones. | 01-06, 10 |
| Q3. Does the session order? | Yes. A decoder recovers it (84%, p = .005; TF-IDF 92%, p < .001), and four topics come up almost only in the 2nd interview (comparing the rounds, boredom, predictability). The sentiment doesn't change (p = .36). | 02, 04, 06 |
| Q4. What do participants talk about? | 7,856 experience units from 2,731 answers, grouped into 163 topics and 26 themes. In an intruder test, one coder found the intruder in 75% of the topics (chance 20%). | 06 |
| Q5. Which topics come up on their own? | The bodily sensations the protocol targets are mostly brought up by the interviewer. What participants bring up on their own is mostly affective and metacognitive (fear, difficulty putting it into words, feeling present). Two LLM judges rank the topics alike (ρ = 0.84). | 07 |
| Can a local LLM code the answers like we do? | For 2 of the 7 topics we tried. Three of us coded 60 answers by hand: on floating and relaxation the model agrees with our consensus (weighted κ 0.86 and 0.63) about as well as we agree with each other (0.72 and 0.67). On the other 5 we don't agree with each other enough to check the model. With more context than the question and the answer, the model quoted the context instead of the answer (52.6% of its quotes, 1.8% without). | 08, 09 |

## Notebooks

In reading order. They need the interviews to run (not in git), the saved outputs show the results.

| | Notebook | Who | What it does |
|---|---|---|---|
| 01 | [within-participant](notebooks/01_mohamed_within-participant.ipynb) | Mohamed | sentiment of each interview (RoBERTa), Sync vs Async within participant |
| 02 | [within-participant-tfidf](notebooks/02_mohamed_within-participant-tfidf.ipynb) | Mohamed | the words used (TF-IDF), each participant compared with themself |
| 03 | [speech-sentiment](notebooks/03_mohamed_speech-sentiment.ipynb) | Mohamed | sentiment again, with a model trained on transcribed speech |
| 04 | [qa-latency-and-conditions](notebooks/04_christophe_qa-latency-and-conditions.ipynb) | Christophe | speaker roles, response latency, question types, mixed models and decoders, both studies |
| 05 | [experiential-themes](notebooks/05_christophe_experiential-themes.ipynb) | Christophe | themes from sentence embeddings (K-Means), condition vs session order |
| 06 | [topic-exploration](notebooks/06_ema_topic-exploration.ipynb) | Ema | inductive topics with a local LLM: units, topics, themes, condition and order |
| 07 | [theme-dynamics](notebooks/07_christophe_theme-dynamics.ipynb) | Christophe | spontaneous or elicited topics, with two LLM judges |
| 08 | [prompt-ablation](notebooks/08_mohamed_prompt-ablation.ipynb) | Mohamed | prompt experiments for the LLM coding: few-shot, chain of thought, context |
| 09 | [llm-validation](notebooks/09_mohamed_llm-validation.ipynb) | Mohamed, hand coding by all three | the LLM coding against our hand coding of 60 answers |
| 10 | [condition-comparison](notebooks/10_mohamed_condition-comparison.ipynb) | Mohamed | Sync vs Async on the validated LLM scores |

## Quick start

You need Python 3.10 or newer, [Ollama](https://ollama.com) to run the model on your machine, and the transcripts (ask the team, they are not in git). From the repo folder:

```bash
# 1. Python environment
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -e ".[llm,dev]" # the LLM pipeline, and Jupyter for the notebooks

# 2. The model, run locally by Ollama: nothing leaves the machine
ollama serve # not needed if the Ollama app is open
ollama pull qwen2.5:7b # the model of our full run and of the human validation

# 3. The transcripts go in data/raw/sync_async/ (local only, see Data below), or pass --data-dir to prepare

# 4. Try it on one interview (33 answers, about 6 min)
python -m interview_analysis.llm_coding prepare --study sync_async
python -m interview_analysis.llm_coding score --study sync_async --model qwen2.5:7b --interview VM05-1-Sync
python -m interview_analysis.llm_coding review --study sync_async --interview VM05-1-Sync
```

Then open `outputs/sync_async/review/VM05-1-Sync.html` in a browser: every answer with its codes and the quotes they rest on.

For the whole study:

```bash
python -m interview_analysis.llm_coding score --study sync_async --model qwen2.5:7b # every interview, about 9 h with 7b
python -m interview_analysis.llm_coding summarize-topics --study sync_async --model qwen2.5:7b # about 20 min
python -m interview_analysis.llm_coding export --study sync_async --model qwen2.5:7b # outputs/sync_async/coding_results.xlsx
jupyter notebook notebooks/ # 09: the human validation, 10: Sync vs Async
```

`coding_results.xlsx` is the result for people who don't use Python (see `export` below). It contains interview text, so it stays local.

Every command skips what is already done, so you can stop it and start again. `score` prints the time per answer and how long is left. Pass `--model qwen2.5:7b` each time: the default in `configs/llm.yaml` is 14b, which we haven't validated. If Ollama complains about `think`, set `think: null` in `configs/llm.yaml`.

## Why an LLM

Our first tries didn't separate the two conditions on the Sync/Async data: lexicon, word density, embeddings, sentiment (also with a model trained on speech), TF-IDF after removing each participant's baseline. The only clear signal was an order effect: what people talk about changes between their 1st and 2nd session.

We think there are two reasons. First, people differ from each other much more than from one condition to the other. Second, a word or a sentence loses most of its meaning out of context. In an interview, "yes, a bit" only means something with the question before it, and "it" often refers to something said three turns earlier. Counting words or embedding sentences can't see that, a model that reads the exchange can. And with a coding protocol, every rule is written down and can be checked by a human, which is not the case with clusters or embeddings.

The earlier work is not thrown away: the preprocessing (speaker roles, cleaning, question/answer pairs) is what the LLM pipeline runs on, and the within-participant comparisons are used again on the LLM scores (notebook 10). Everything we tried, with the results, is in [docs/ideas.md](docs/ideas.md).

## The LLM coding pipeline

Everything runs locally with [Ollama](https://ollama.com), the interviews never leave our machines. The settings (model, temperature, context, scale) are in `configs/llm.yaml`, the coding protocol in the study config.

```bash
python -m interview_analysis.llm_coding prepare --study sync_async # question/answer pairs
python -m interview_analysis.llm_coding summarize --study sync_async # one neutral summary per interview, only used with the context on
python -m interview_analysis.llm_coding score --study sync_async # scores, quotes and status for every answer
python -m interview_analysis.llm_coding review --study sync_async # the pilot interviews
python -m interview_analysis.llm_coding codebook --study sync_async > codebook.md
python -m interview_analysis.llm_coding summarize-topics --study sync_async --model qwen2.5:7b # a short summary per interview and topic
python -m interview_analysis.llm_coding export --study sync_async --model qwen2.5:7b # the results in one Excel file
```

`prepare` pairs each participant answer with everything the interviewer said before it. Short fillers ("yeah", "mm-hmm") are kept as context but not scored.

`score` makes one call per answer. The model gets the coding protocol, the question and the answer, with the condition names removed. The interview summary and the previous exchanges can be added (`context` in `configs/llm.yaml`), but with them the 7b model coded the context instead of the answer: half of its quotes came from there (notebook 08), so they are off by default. It has to answer in a fixed JSON format: for each dimension a quote, a short rationale, a status and a score from 0 to 4. We then check that the quote really is in the answer and that status and score fit together (absent or denied means 0). Each result is saved with the model, the prompt version, the seed and the temperature, so a run can always be traced back. Changing the codebook changes the prompt version, and the answers get scored again.

Run time on a laptop with 7b: about 11 s per answer, so 9 h for the 2,880 answers of Sync/Async (it can run overnight, and it starts again where it stopped). The 3 stability runs on the 60 validation answers take 12 min each, the topic summaries 20 min. On one GPU of EPFL's Izar cluster the scoring takes about 3 h, with the same local model through Ollama ([scripts/izar/](scripts/izar/README.md)).

`review` writes one HTML page for the pilot interviews (`pilot_interviews` in the study config), or for the ones given with `--interview`. `summarize` and `score` take `--pilot` to run only on them. The study config also has a few `check_interviews` from other participants: leave them alone while tuning, and run `--check` once at the end to see if the prompt still works on new people. Every model and prompt version that scored them is shown side by side. At the top there are counts per variant and per interview, then you can filter by dimension and show only the answers where the variants disagree or where something was found. Questions and answers are shown as the model saw them, with the removed words. This is what we use to tune the prompt. It contains interview text, so it stays local.

`score --experiment <name>` runs one of the prompt experiments of `configs/llm.yaml` (`zero_shot`: the codebook without its examples, `score_first`: the score written before the reasoning, `with_context`: the summary and 2 previous exchanges given again, `earlier_question`: when the interviewer only said a few words that are not a question, like "No worries.", the earlier question is added). The first two test ideas of the LLM lecture, few-shot learning and chain of thought, against the normal prompt, and [notebooks/08_mohamed_prompt-ablation.ipynb](notebooks/08_mohamed_prompt-ablation.ipynb) compares them.

`codebook` prints the coding protocol. The humans get the exact same text as the model.

`export` writes `outputs/<study>/coding_results.xlsx`, the results for people who don't use Python. The `interviews` tab has one row per interview and topic. `level` (0-4) is the strongest mention of the topic in the interview, `mentions` how many answers talk about it, `share_pct` the share of the answers that do, and `rank` 1 the interview where the topic is strongest (filter `rank <= 3` for the top 3 of each topic). Each row also has a short summary and the participant's best quote. A score whose quote isn't in the answer counts as 0, as in notebooks 09 and 10. The `answers` tab has one row per answer with the score of each topic, and the `README` tab explains every column, gives the human validation per topic and has the codebook. Each tab is one plain table, so a pivot table or a chart takes a few clicks. The summaries come from `summarize-topics`: the model only reads the answers that mention the topic (about 6 s per summary with 7b). Nobody checked them, so quote the participants' words, not the summary. `--model` is the model that scored. Both commands work for any study config.

Outputs go to `outputs/<study>/` (gitignored).

The prompt is tuned on a few pilot interviews (listed once in the study config, the validation notebook reads the same list), then frozen. After that three of us code a sample of answers by hand, blind, from the other interviews, and we only keep the dimensions where the model agrees with us about as well as we agree with each other ([notebooks/09_mohamed_llm-validation.ipynb](notebooks/09_mohamed_llm-validation.ipynb)). For Sync/Async that is 2 of the 7: floating and relaxation.

## Inductive topics

Here the model is told what counts as a piece of experience, but never which experiences exist. It splits each answer into experience units (a quote, a label, a description, a status), similar units are grouped into topics (at least 3 units from 3 participants, so that one person's habit is not a topic), and the topics are grouped into themes. The code is in `src/interview_analysis/topics/`, the results in [notebooks/06_ema_topic-exploration.ipynb](notebooks/06_ema_topic-exploration.ipynb).

```bash
python -m interview_analysis.topics extract --study sync_async --model qwen3.5:9b # the experience units of each answer
python -m interview_analysis.topics cluster --study sync_async --model qwen3.5:9b --threshold 0.8 # similar units become topics
python -m interview_analysis.topics name --study sync_async --model qwen3.5:9b # a name and criteria for each topic
python -m interview_analysis.topics themes --study sync_async --model qwen3.5:9b --threshold 0.93 # topics grouped into themes
```

Use the same `--model` for every step: the results are saved per model.

## Spontaneous or elicited topics

Some topics come up because the interviewer asked about them, others because the participant brought them up. [notebooks/07_christophe_theme-dynamics.ipynb](notebooks/07_christophe_theme-dynamics.ipynb) tells them apart, topic by topic, on the topics of the inductive exploration:

```bash
python scripts/classify_topics.py --study sync_async --topics outputs/sync_async/topics/topics_ema.csv # topics of each answer
python scripts/judge_themes.py --study sync_async --topics outputs/sync_async/topics/topics_ema.csv --judge-variant strict # topics each question solicits
```

A local LLM lists the topics each answer talks about, then, as a judge, the topics each question asks about. A mention is *elicited* when its question solicits the topic, *spontaneous* otherwise. Checked by hand on 60 pairs, the first judge prompt over-detects solicitations and the strict one misses some, so the notebook runs both and reports a lower and an upper estimate. For each topic it gives its spontaneity, its coverage (share of participants mentioning it), and a Gaussian mixture of the topic profiles (exploratory).

On a laptop CPU the two scripts would take about two days, on one GPU about 3 h: [scripts/izar/](scripts/izar/README.md) has the jobs for the EPFL Izar cluster (same local models through Ollama, nothing goes to an external API). Another corpus only needs its question/answer pairs (`prepare`) and a topic list; the notebook explains how.

## Who did what

| Part | Who | Where |
|---|---|---|
| Speaker roles, question types, response latency | Christophe | `preprocessing/turns.py`, `features/`, notebook 04 |
| Question/answer pairs | Mohamed | `preprocessing/qa_pairs.py` |
| Decoders (LASSO, random forest) | Christophe | `analysis/predictive.py`, notebook 04 |
| Sentiment and TF-IDF within participant | Mohamed | notebooks 01-03 |
| Experiential themes from embeddings | Christophe | `analysis/topics.py`, notebook 05 |
| Inductive topics with the LLM | Ema | `topics/`, notebook 06 |
| Spontaneous vs elicited topics | Christophe | `analysis/theme_dynamics.py`, `scripts/`, notebook 07 |
| LLM coding pipeline: scoring, quote checks, review page, Excel export | Mohamed, Ema | `llm_coding/` |
| Codebook: 7 of Ema's topics, with her definitions | Ema + everyone | `configs/studies/sync_async.yaml` |
| Prompt experiments, human validation, condition comparison | Mohamed, hand coding by all three | notebooks 08-10 |

## Repo layout

```
configs/        study configs (one yaml per study) + LLM settings
docs/           what we tried, data notes, literature, meeting notes
notebooks/      the analyses, in reading order (see Notebooks above)
scripts/        LLM runs of notebook 07 outside the notebook
    izar/            jobs for the EPFL Izar GPU cluster
src/interview_analysis/
    preprocessing/   speaker turns, cleaning, question/answer pairs
    features/        lexicon, linguistic and question/answer features
    analysis/        statistics, within-participant tests, decoders, experiential themes, theme dynamics
    llm_coding/      summaries, scoring, review page, codebook, Excel export
    topics/          inductive topics: units per answer, clusters, named topics, themes
tests/
data/           NOT in git (see below)
outputs/        NOT in git
```

## Setup

The Quick start installs what the LLM pipeline and notebooks 06-10 need. For everything (notebooks 01-03 also need torch and transformers):

```bash
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pip install -e ".[themes]" # sentence-transformers, for notebook 05
```

For the LLM part you also need Ollama, see Quick start above. `python -m pytest -q` runs the tests (no LLM needed).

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
