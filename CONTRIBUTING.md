# Contributing

We're 3, so nothing too heavy, but a few rules help a lot.

## How we work

- Everyone starts by implementing and testing their own idea. If it gets hard or you're unsure, ask the others (WhatsApp / meeting), don't stay stuck alone.
- End of each week: short presentation of what you did + small discussion (what worked, what didn't, where you need help or feedback).
- Meeting notes go in `docs/meetings/YYYY-MM-DD-topic.md`.

## Branches

- `main` should always work. No direct pushes to `main`.
- One branch per idea:
  - `idea/<short-name>` e.g. `idea/mixed-model`, `idea/llm-coding`, `idea/per-question`
  - `fix/<short-name>` for small fixes
  - `docs/<short-name>` for docs only
- Keep branches short-lived, merge often rather than one huge PR at the end.

```bash
git checkout main
git pull
git checkout -b idea/mixed-model
# ... work ...
git push -u origin idea/mixed-model
```

## Pull requests

- Open a PR into `main` when something is usable, even small. Draft PRs are fine to show work in progress.
- In the description: what you did, what you found, what's still missing.
- At least one other person reviews before merging.
- Update the status table in the README if your idea moved forward.
- Before opening: no data in the diff, notebook outputs cleared, `ruff check .` doesn't scream too much.

## Notebooks

Naming: `NN_name_short-description.ipynb`

- `NN` = a running number so they sort in order (`01`, `02`, ...)
- `name` = your first name, lowercase
- e.g. `01_christophe_first-exploration.ipynb`, `02_mohamed_mixed-model.ipynb`, `03_ema_llm-prototype.ipynb`

Rules:

- **Clear outputs before committing.** Outputs can contain quotes from the interviews. `nbstripout --install` does it automatically.
- Notebooks are for exploring. Once something works and we want to reuse it, move the code into `src/interview_analysis/` and import it from the notebook.
- Don't edit someone else's notebook, copy it to a new one.

## Code

- Python >= 3.10, line length 100 (ruff).
- Nothing study-specific in `src/` (condition names, column names, speaker labels...): read it from the study config.
- Short docstrings are enough. Put a TODO when you leave something unfinished.

## Data, again

Never commit transcripts, audio, LLM outputs with quotes, or anything from `data/` / `outputs/`. If you committed something by mistake, tell the others right away, don't just delete it in a new commit (it stays in the history).
