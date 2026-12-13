# 3 Dec 2026 - new direction (4-day sprint)

## What changed

At today's meeting we dropped the layer-by-layer split drafted on 2 Dec and moved to three parallel tracks: topic exploration, validation and the report. In the old split, everyone had to wait for one shared extraction run. That is risky with so little time left.

We work in a **4-day sprint**. Each of us works on our own part without waiting for anyone else. The split also follows the supervisor's advice from 1 Dec: explore first and let the topics come out of the interviews, rather than starting from fixed dimensions.

## Who does what

| Person | Track | What it means | Delivers |
|---|---|---|---|
| Ema | Topic exploration | A local LLM (Ollama) reads each interview and extracts the topics participants talk about. Topics come out of the data, nothing is fixed in advance. The code stays generic: conditions are set in the study config. | List of topics per interview, with supporting quotes |
| Mohamed | Validation | Checks the earlier LLM coding (0-4 scores with quotes per dimension). Compares a sample against human coding and measures agreement (e.g. Krippendorff's α). | Agreement numbers + where the LLM is reliable and where it isn't |
| Christophe | Report | Starts the report now: context, data, methods and the results we already have (e.g. the order effect from topic clustering). Adds the new results as they come in. | Report draft |

## How it fits together

The three tracks run in parallel and come together in the report. Mohamed's validation tells us how far we can trust LLM output on these interviews, which also matters for reading Ema's topics. Christophe brings both into the report as the results arrive.

## Sprint plan

| Day | Ema | Mohamed | Christophe |
|---|---|---|---|
| 1 | Topic extraction prompt, pilot on 2 interviews, time it | Pick the validation sample, set up the coding sheet | Report outline, shared with the team |
| 2 | Full extraction run | Human coding of the sample | Write context, data and methods |
| 3 | Group / name topics, compare across conditions | Agreement (α), list of weak spots | Write existing results (order effect, clustering) |
| 4 (together) | Hand topics + figures to the report | Hand validation results to the report | Merge everything, final read-through |

Short check-in at the end of each day: what's done, what's blocking.

## Open

- [ ] Exact sprint dates and project deadline
