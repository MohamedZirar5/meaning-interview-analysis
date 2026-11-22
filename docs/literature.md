# Literature

Mostly for the LLM-assisted coding idea for now. Add yours. TODO (Ema): find proper published sources, not only preprints.

## Methods

- **Törnberg (2024).** Best Practices for Text Annotation with Large Language Models. *Sociologica*. https://sociologica.unibo.it/article/view/19461 · https://arxiv.org/abs/2402.05129
  Methods guide: model choice, structured prompts, prompt stability, validation against humans, ethics. Recommends open models on secure infrastructure (fits our privacy constraints). Key reading.
- **Xiao et al. (2023).** Supporting Qualitative Analysis with LLMs: Combining Codebook with GPT-3 for Deductive Coding. *IUI '23*. https://arxiv.org/abs/2304.10548
  Giving the model a coding scheme beats giving it only examples. Examples mostly reduce formatting errors.
- **Chew, Bollenbacher & Wenger (2023).** LLM-Assisted Content Analysis (LACA). RTI International. https://arxiv.org/abs/2306.14924
  Step-by-step framework for applying a coding scheme with an LLM.

## Agreement with human coders

- **Ziems et al. (2024).** Can Large Language Models Transform Computational Social Science? *Computational Linguistics* 50(1). https://aclanthology.org/2024.cl-1.8
  13 models, 24 tasks. Fair agreement on labelling, keep humans in the loop.
- **Kirsten et al. (2024).** Decoding Complexity: Exploring Human-AI Concordance in Qualitative Coding. https://arxiv.org/abs/2403.06607
  Interview data. Agreement drops as the coding scheme gets more complex. LLM more consistent with itself than humans with each other.
- QualiGPT: κ = 0.46 (TODO: add the full reference)

## Context: whole transcript vs segments

- **Harnessing ChatGPT for Thematic Analysis: Are We Ready?** https://arxiv.org/abs/2310.14545
  Whole transcript → coding gets less detailed further in, interviewer turns ignored.
- **DeRegnaucourt et al. (2026).** LLM-Assisted Thematic Coding in Medical Education Research. *JMIR Formative Research* 10:e85572. https://formative.jmir.org/2026/1/e85572
  Even with summary + surrounding excerpts: ideas spanning several excerpts get lost, hypothetical statements treated as real. Main failure modes to guard against.
- **Topic-Shift Chunking with GPT-4 Coding.** Research Square preprint rs-9726844. https://www.researchsquare.com/article/rs-9726844/v1
  Works worse when participants jump back to earlier topics.

Takeaway so far: the usual middle ground is question–answer pair + 1-2 previous turns + short interview summary.
