# Data

The transcripts are sensitive personal data. They stay on our machines.

## Rules

- `data/` and `outputs/` are gitignored. Keep it that way.
- No cloud LLM APIs on the transcripts. Local models only (Ollama).
- Notebook outputs get stripped before commit (`nbstripout`).
- Figures are fine to commit only if they show aggregated results, no quotes.

## Local layout (suggestion)

```
data/
  raw/<study_name>/        files as we received them, never modified
  interim/<study_name>/    cleaned turns, Q/A pairs...
outputs/
  <study_name>/            embeddings, LLM scores, summaries, figures
```

## What we know about the Sync/Async data

To be completed, some of this comes from the first exploration:

- 78 interviews (2 per participant, Sync + Async, order counterbalanced?)
- one row per turn, speaker labels from automatic diarization (`SPEAKER_00`, `SPEAKER_01`, `UNKNOWN`)
- `SPEAKER_00` is the participant in only 41/78 interviews → roles must be detected per interview
- each participant turn has `previous_other` = last sentence of the interviewer
- ~5,400 substantive participant utterances after filtering
- audio files exist too (not used yet)

TODO: exact file format, column names, timestamps or not.
