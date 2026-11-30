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

- 78 interviews, 39 participants (VM05 to VM43), Sync + Async each, random order
- speaker labels come from automatic diarization (`SPEAKER_00`, `SPEAKER_01`, `UNKNOWN`)
- the README that came with the data says `SPEAKER_00` is always the experimenter, it's not true, it's flipped in about half the recordings. So roles have to be detected per interview
- each segment has `previous_other`, the last thing the other speaker said
- ~5,400 substantive participant utterances after filtering
- audio files exist too (not used yet)

### File format

One folder per participant, one json per recording and per speaker, e.g. `VM05/VM05-1-Sync.WAV.SPEAKER_00.transcription.json`. Participant, order (1 or 2) and condition are only in the filename.

```json
{
  "filename": "VM05-1-Sync.WAV",
  "speaker": "SPEAKER_00",
  "language": "en",
  "text": "everything this speaker said",
  "segments": [
    {"start": 1.5, "end": 5.14, "previous_other": "...", "text": "..."}
  ]
}
```

We do have timestamps (`start` / `end`, in seconds). Everything is in English.

A few recordings were split in two (VM19, VM33) and a few have an `UNKNOWN` file with just a couple of words in it.
