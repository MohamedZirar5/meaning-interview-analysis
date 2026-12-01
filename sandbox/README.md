# Sandbox: does the way people talk change with the condition?

Free exploration, not meant to be merged as is. Scripts read the data from the main
repo (data/, data2/), caches and result tables go to outputs/sandbox/ (gitignored).

Run in order: e01 (scores + embeddings, ~10 min), then any of e02-e08, then e99.

| script | what |
|---|---|
| common.py | loading both studies, roles, conditions, paired tests, FDR |
| e01_scores.py | tweet / MOSEI sentiment, 7 emotions, 28 GoEmotions, MiniLM + mpnet embeddings, on segments and turns |
| e02_lexical.py | hedging, negation, tenses, "as if", body / visual / cognitive words, speech rate, latency, answer length |
| e03_model_scores.py | sentiment aggregated 7 ways, emotions, GoEmotions, NRC VAD valence / arousal / dominance |
| e04_embeddings.py | leave-one-participant-out decoding of the condition from within participant embedding differences |
| e05_per_question.py | answers to matched questions across conditions, grid question clusters |
| e06_mixed.py | mixed models on segments (condition + order / position + participant) |
| e07_cuts.py | embedding based cuts for data2 vs the keyword draft, tests rerun with them |
| e08_llm.py | local Qwen2.5-1.5B rating pleasantness and intensity of each answer, with the question as context |
| e09_checks.py | follow-up checks : order split for Sync/Async, LLM tests + answer length check for data2, words behind the data2 contrasts |
| e99_summary.py | every paired test in one table, one FDR per study |

Tests are always within participant (paired, one value per participant and condition).
p_main = paired t-test (sync_async: condition effect adjusted for session order).
dz = mean difference / sd of the differences. With 38 participants we can only see
dz >= 0.47 (80% power), with 19 dz >= 0.68, with 9 dz >= 1.07.

## Results

Written up in notebooks/05_mohamed_sandbox-results.ipynb, the tables are in outputs/sandbox/*.csv.

Notes:
- data2 transcription.json segments are whole turns (up to 700 words) and notebook 04
  truncates at 128 tokens, so most of the long answers were never scored. Here we use the
  transtemp.json segments (short) instead.
- data2 condition = position in the interview (fixed order), so `third1 - third3` is
  the cut free version and anything that also shows there can just be position.
