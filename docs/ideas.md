# Ideas

Short summary of our brainstorms. The status of each idea is tracked in the README table.

## Where we are (first exploration)

After automatic correction of speaker roles (SPEAKER_00 is the participant in 41/78 interviews), no supervised approach separates CONDITION_A from CONDITION_B: lexicon, density, embeddings (all-MiniLM-L6-v2).

Unsupervised topic modeling (K-Means, 6 clusters, 5,395 substantive utterances) shows a significant **order effect**: more body / floating in the 1st session, more visual observation of the scene in the 2nd, with comparisons to the first one ("this time", "last time"). On the PCA of the embeddings, the main axis goes from a bodily pole (T2, T0) to a cognitive/visual pole (T5, T3).

Next ideas from there:
- predictive model (LASSO / Random Forest) to spot salient features between conditions
- response latency, order of elements in the interview, verb semantics (think vs see), verb tenses (conditional / past / present), metaphors ("as if I was..."), active vs passive
- work question by question

## Why clustering mixes the conditions (Mohamed)

Two different people talk much more differently from each other than the same person from one condition to the other. So clustering groups the two interviews of one person, not the interviews of one condition. Ideas to fix that:

1. **Remove the participant's baseline before clustering.** Each person has their own style (talkative, enthusiastic...). Subtract each person's mean over their two interviews, keep only the condition-specific deviation. E.g. Alice 40% joyful in CONDITION_A, 30% in CONDITION_B → A +5, B −5. Bob 12% / 8% → +2 / −2.
2. **Mixed model instead of clustering.** Clustering doesn't use the condition, but we know it. For each indicator, estimate the condition effect while accounting for session order (2nd interview often shorter) and participant (random effect). `mixedlm` in statsmodels.
3. **Compare answers question by question.** Same interview grid in both conditions, so topics are similar anyway. The difference is more likely in how the same person answers the same question. `previous_other` lets us link each answer to its question.
4. **Clean the input instead of changing the model.** Remove `UNKNOWN` turns (could be the interviewer), remove filler answers ("yeah", "okay", "mm-hmm"), check that indicators don't just reflect interview length (short interviews = unstable proportions). Also: try an embedding model trained on transcribed speech.

## Context-aware LLM coding (Ema)

The current pipeline analyses individual words/phrases and builds a knowledge graph from them. But in an interview, meaning is spread over several turns: pronouns ("it"), short answers that only make sense with their question, earlier exchanges that explain later ones.

Proposal: a local LLM (e.g. Qwen via Ollama), nothing trained, every rule readable in the prompt.

1. Pair each answer with the interviewer question before it.
2. The model writes a short neutral summary of each interview, without knowing the condition.
3. Each answer is scored, with as context: coding rules, summary, 1-2 previous exchanges, the question. Per experience (presence, floating, calm...): score 0-4, supporting quote, lived / hypothetical / denied.
4. Two people code a small sample (~50 answers) by hand. Keep only the experiences where the model and humans agree well.
5. Add the results to the existing knowledge graph (each answer node gets the question, the scores, the quote, the status), so we can query e.g. "all pleasant floating experiences in CONDITION_A" and compare with the current graph analysis.

Literature in [literature.md](literature.md), protocol draft in [coding_protocol.md](coding_protocol.md).

## Later, if we have time

- Vocal features from the audio (things that are not in the transcription).
