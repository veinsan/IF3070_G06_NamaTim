# CLAUDE.md — Tugas Besar 2 IF3070 (G06 NamaTim)

A group assignment for IF3070 Dasar Inteligensi Artifisial: supervised learning algorithms implemented from scratch, compared with scikit-learn, and submitted to two Kaggle competitions (classification and regression). Deadline Thu 3 Dec 2026 22.22 WIB.

## Read First

| Document | Use |
| --- | --- |
| `docs/PRD.md` | Scope and requirements |
| `docs/CONSTRAINT.md` | Rules that cannot be broken |
| `docs/ARCHITECTURE.md` | Structure, model interface, task plan with completion criteria |
| `docs/TODO.md` | Current status and open questions |
| `docs/TEAM.md` | Who owns what |
| `docs/WORKFLOW.md` | When to proceed, when to ask, branches, definition of done |
| `docs/DESIGN.md` | Figure and output conventions |
| `docs/KAGGLE.md` | Both Kaggle competitions: metric, submission format, rules, data dictionary, data findings |
| `docs/Spesifikasi Tugas Besar 2 ... .md` | The official spec. It wins over every other document. |

## Tech Stack

| Tool | Role |
| --- | --- |
| Python 3.13 | Language |
| NumPy | The only library inside from-scratch models |
| pandas | Data handling in the pipeline and notebook |
| scikit-learn | Comparison models, preprocessing, and metrics, never inside `src/models/` |
| matplotlib | Figures and the log-loss video |
| Jupyter | Final notebook |
| pytest | Sanity tests |

## Project Structure

```text
src/kaggle/        # Kaggle pipeline, validation, and from-scratch models: the team's base since 2026-11-29
src/models/        # from-scratch models, NumPy only, ported from src/kaggle/ by each owner
src/viz/           # bonus visualizations
src/preprocessing.py, src/validation.py   # data pipeline and validation
src/experiments/   # one working notebook per owner
src/notebook_classification.ipynb, src/notebook_regression.ipynb  # final notebooks: created by Riantama, each owner edits only their own section
tests/             # one test file per model
output/            # run results
data/              # Kaggle files, git-ignored (t2-if3070-c-2026-2027/, t2-if3070-r-2026-2027/)
docs/              # project documents and the report PDF
skill/             # local agent skills, git-ignored
```

`src/kaggle/` exists; `src/models/` and the two final notebooks are built from it (working model in `docs/TEAM.md`). `docs/ARCHITECTURE.md` describes the plan.

## Code Conventions

- Every model follows the interface contract in `docs/ARCHITECTURE.md`.
- Anything random takes `random_state`.
- Cite any method adapted from the internet in a comment next to the code.
- Write project documents in English. Write the report in Indonesian.
- For notebook work, use the local skill in `skill/notebook/` when it is present.
- If a request is ambiguous, or conflicts with `docs/CONSTRAINT.md`, ask before writing code.

## Features

- [ ] Data pipeline: cleaning, transformation, feature selection, PCA, validation
- [ ] Decision tree (C4.5) from scratch
- [ ] Logistic Regression from scratch with L1, L2, Elastic Net
- [ ] Naive Bayes from scratch
- [ ] SVM from scratch with kernels and a cited solver
- [ ] KNN from scratch
- [ ] Linear Regression from scratch with L2, L1
- [ ] scikit-learn comparisons
- [ ] Save and load for every model
- [ ] Kaggle submissions, reproducible
- [ ] Bonus: tree image, log-loss video, Naive Bayes graph, optimizers, cost-sensitive

## Do Not

- Do not use scikit-learn or any machine learning library inside `src/models/`.
- Do not ensemble or blend separately trained models (the spec says no ensemble), and keep every model from scratch.
- Only the spec and the Kaggle rules bind. Anything they do not mention is assumed allowed; record each assumption in `docs/CONSTRAINT.md` section 6.
- Do not add a library outside the Q-04 list in `docs/CONSTRAINT.md` section 6 without asking.
- Do not edit the final notebooks or another owner's files unless the user asks.
- Do not commit files from `data/`.

## Testing

```bash
pytest
```

For notebook changes, run "Restart and run all" and confirm it finishes without errors.

## Git Rules

The user stages, commits, and pushes. After finishing a change, summarize it and provide, with real values:

1. `git add -- <changed-file-path>`
2. `git diff --cached`
3. `git commit -m "<type>(<scope>): <summary>"`
4. `git push origin <branch>`

Branch names and commit types are in `docs/WORKFLOW.md`.
