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

## Human validation: agreement between coders

The procedure of notebook 09 (practice round together, then each codes the same sample alone, agreement, consensus) is the usual intercoder reliability procedure of content analysis.

- **O'Connor & Joffe (2020).** Intercoder Reliability in Qualitative Research: Debates and Practical Guidelines. *International Journal of Qualitative Methods* 19. https://doi.org/10.1177/1609406919899220
  Practical guide: codebook, coders trained on a few examples, independent coding of the same subset, agreement, then disagreements resolved together. Enough to cite for our procedure.
- **Krippendorff (2018).** *Content Analysis: An Introduction to Its Methodology* (4th ed.). Sage.
  The classic book on content analysis and coder reliability, if we want a book.
- **Cohen (1960).** A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement* 20(1), 37–46. https://doi.org/10.1177/001316446002000104
  Cohen's kappa: agreement corrected for chance.
- **Cohen (1968).** Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin* 70(4), 213–220. https://doi.org/10.1037/h0026256
  Weighted kappa: a 1-point gap counts less than a 4-point gap. We use it on the 0-4 score.
- **Landis & Koch (1977).** The Measurement of Observer Agreement for Categorical Data. *Biometrics* 33(1), 159–174. https://doi.org/10.2307/2529310
  Scale to read kappa: 0.61-0.80 "substantial". Our threshold of 0.6 is the start of it.

## Context: whole transcript vs segments

- **Harnessing ChatGPT for Thematic Analysis: Are We Ready?** https://arxiv.org/abs/2310.14545
  Whole transcript → coding gets less detailed further in, interviewer turns ignored.
- **DeRegnaucourt et al. (2026).** LLM-Assisted Thematic Coding in Medical Education Research. *JMIR Formative Research* 10:e85572. https://formative.jmir.org/2026/1/e85572
  Even with summary + surrounding excerpts: ideas spanning several excerpts get lost, hypothetical statements treated as real. Main failure modes to guard against.
- **Topic-Shift Chunking with GPT-4 Coding.** Research Square preprint rs-9726844. https://www.researchsquare.com/article/rs-9726844/v1
  Works worse when participants jump back to earlier topics.

Takeaway so far: the usual middle ground is question–answer pair + 1-2 previous turns + short interview summary.

## Inductive topics / themes with LLMs (no predefined codes)

Peer-reviewed only.

- **Braun & Clarke (2006).** Using thematic analysis in psychology. *Qualitative Research in Psychology* 3(2), 77–101. https://doi.org/10.1191/1478088706qp063oa
  The standard method the LLM papers below automate: familiarise → initial codes → search for themes → review → define and name → report. Our stages 1-3 follow this order.
- **De Paoli (2024).** Performing an inductive thematic analysis of semi-structured interviews with a large language model: an exploration and provocation on the limits of the approach. *Social Science Computer Review* 42(4), 997–1019. https://rke.abertay.ac.uk/en/publications/performing-an-inductive-thematic-analysis-of-semi-structured-inte/ · free version: https://arxiv.org/abs/2305.13014
  GPT-3.5 on two open interview datasets, no codes given. Recovers most of the main themes of the earlier human analyses. Also discusses the limits.
- **De Paoli (2024).** Further explorations of thematic analysis with LLMs (open-ended prompts, removing duplicate codes, thematic maps). *Forum: Qualitative Social Research* (Sep 2024). https://doaj.org/article/5a289cd9c8ac43f2933257c9645b5591
- **Mathis et al. (2024).** Inductive thematic analysis of healthcare qualitative interviews using open-source large language models: How does it compare to traditional methods? *Computer Methods and Programs in Biomedicine* 255, 108356. doi:10.1016/j.cmpb.2024.108356
  Closest to our setup: open-source 70B model run locally on full semi-structured interviews. Themes substantially similar to human ones.
- **Pham et al. (2024).** TopicGPT: A Prompt-based Topic Modeling Framework. *NAACL 2024*, 2956–2984. https://aclanthology.org/2024.naacl-long.164 · code: https://github.com/chtmp223/topicGPT
  Two stages: LLM generates topics, then assigns them to each document with a supporting quote. Basically our plan.
- **Lam et al. (2024).** Concept Induction: Analyzing Unstructured Text with High-Level Concepts Using LLooM. *CHI 2024*. doi:10.1145/3613904.3642830 · https://arxiv.org/abs/2404.12259
  LLM proposes high-level concepts with explicit inclusion criteria. Beats LDA/BERTopic keyword topics.
- **Dai, Xiong & Ku (2023).** LLM-in-the-loop: Leveraging Large Language Model for Thematic Analysis. *Findings of EMNLP 2023*, 9993–10001. https://aclanthology.org/2023.findings-emnlp.669
  Human + LLM build the codebook together. Coding quality comparable to human coders.

Takeaway: an LLM can find topics on its own, but every paper keeps a human check. Ask for a quote per topic, verify the quote, merge duplicate topics.
