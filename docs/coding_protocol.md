# Coding protocol (draft)

Owner: Ema. To be improved together, this is what both the LLM and the human coders will follow, so it has to be readable by humans first.

The dimensions themselves are listed per study in `configs/studies/<study>.yaml` (`coding_dimensions`). This file explains *how* to code them.

## Unit of coding

One participant answer, read with:
- the interviewer question it responds to
- the 1-2 previous exchanges
- a short neutral summary of the whole interview (written without knowing the condition)

The context is only there to understand the answer. We code what is in the answer.

## For each dimension

- **score**: 0 (absent) to 4 (very strong). TODO: describe each level
- **quote**: the words from the answer that support the score
- **status**: `lived` / `hypothetical` / `denied`

## Dimensions (Sync/Async study)

TODO for each one: definition, what counts, what doesn't, 1-2 examples.

- presence
- floating
- calm
- bodily dissolution

Example we keep coming back to: *"Did it ever feel like you were outside of it?"* → *"Yes, a bit, for a few seconds. It was strange but nice."* No body words in the answer, but with the question it's clearly a pleasant, lived experience of bodily dissolution.

## Human validation

TODO: how we sample (~50 answers), who codes what, how we compute agreement, what threshold we accept.
