# WORKFLOW — How We Work

> **Last updated** 2026-11-29 · Read with `CLAUDE.md`, `TODO.md`, and `CONSTRAINT.md`.

## Working Rules for the Coding Agent

- **Proceed within scope.** Read `CLAUDE.md`, this file, and `TODO.md` first. Work independently on clear tasks that are inside `PRD.md` and allowed by `CONSTRAINT.md`.
- **Ask when a decision matters.** Ask before expanding the scope, before adding a library, before touching another owner's files, and whenever a request conflicts with `CONSTRAINT.md` or an open question in `TODO.md`.
- **Verify completion.** Check the task's completion criteria in `ARCHITECTURE.md`. Run `pytest` for model changes and "Restart and run all" for notebook changes. Record what was checked in `TODO.md` and say plainly which checks are still pending.
- **Hand off Git commands.** The user stages, commits, and pushes. After a change, summarize it and give `git add -- <changed-files>`, `git diff --cached`, `git commit -m "<message>"`, and `git push origin <branch>`.
- **Keep the documents current.** When a decision changes, update the document that owns it (`PRD.md` for scope, `ARCHITECTURE.md` for the plan, `TEAM.md` for ownership) and the affected rows in `TODO.md`.

## Final Notebooks (since 2026-11-29)

- Riantama creates `src/notebook_classification.ipynb` and `src/notebook_regression.ipynb` first, from the Kaggle notebooks. From then on they are edited by hand; the Kaggle builder scripts are never run on them.
- Each owner edits only the cells of their own section, on their own branch.
- `.ipynb` files merge badly, so the notebooks take one pull request at a time: update the branch from `main` right before opening the pull request, run "Restart and run all", and wait for the previous notebook pull request to merge.
- Code goes in `src/models/` (ported from `src/kaggle/`) and is imported by the notebook, so the notebook cells stay short.

## Team Flow

1. Pick your next **Pending** task from `TODO.md` and set it to **In progress**.
2. Update `main` and create the task's branch from it yourself (name in the table below). Create it when you start, not earlier, so it is never behind `main`.
3. Build the task and its test. Commit in small steps. If `main` moves while you work, merge or rebase `main` into your branch before the pull request.
4. Open a pull request into `main`. One other member reviews it.
5. After the merge, set the task to **Done** in `TODO.md` with what was verified, and update the progress table. Keep the branch: later fixes for the same task go on it after updating it from `main`.

## Branches

There is no `dev` branch. Feature branches start from the latest `main` and merge back into `main` by pull request.

| Branch | Purpose | Rule |
| --- | --- | --- |
| `main` | Releasable state. Tagged for submission. | Receives pull requests from feature branches only, each with one approval. No direct commits. |

No branch is created ahead of time. The owner creates each branch from the latest `main` on the day its first listed task starts, then keeps it after the merge, so the history of every feature stays visible. These documents only say when to create each branch and what to call it.

| Branch | Owner | Create it when | Merge it when |
| --- | --- | --- | --- |
| `chore/project-setup` | Riantama | S-01 starts | S-01 is done |
| `feat/validation` | Riantama | D-06 starts | D-06 is done |
| `feat/data-pipeline` | Riantama | D-01 starts | D-01 to D-05 are done |
| `feat/svm` | Riantama | V-01 starts | V-01 and V-02 are done |
| `feat/knn` | Riantama | KN-01 starts | KN-01 and KN-02 are done |
| `feat/kaggle-classification` | Riantama | Already exists (K-01 to K-03, merged in pull request #10). Update it from `main` before K-04 starts | K-04 is done |
| `feat/notebook-integration` | Riantama | N-01 starts | N-01 is done |
| `feat/dtl-c45` | Mishael | T-01 starts | T-01 to T-04 are done |
| `feat/dtl-tree-viz` | Mishael | T-05 starts | T-05 is done |
| `feat/logreg` | Irghi | L-01 starts | L-01 to L-03 are done |
| `feat/logreg-loss-video` | Irghi | L-04 starts | L-04 is done |
| `feat/logreg-optimizer` | Irghi | L-05 starts | L-05 is done |
| `feat/naive-bayes` | Levina | B-01 starts | B-01 and B-02 are done |
| `feat/nb-graph` | Levina | B-03 starts | B-03 is done |
| `feat/nb-optimizer` | Levina | B-04 starts | B-04 is done |
| `feat/cost-sensitive` | Levina | C-01 starts | C-01 is done |
| `feat/linreg` | Tiara | G-01 starts | G-01 to G-04 are done |
| `feat/linreg-optimizer` | Tiara | G-05 starts | G-05 is done |
| `docs/readme` | Tiara | X-03 starts | X-03 and X-04 are done |
| `docs/report` | Levina | R-06 starts | R-06 adds the report PDF |

Work that is not in the table, such as a document fix, gets its own branch named `<type>/<short-topic>` with a type from the Commits section, for example `docs/spec-numbering`. Create it when that work starts, the same as above.

Bonus work has its own branch so an unfinished bonus never blocks the core algorithm from merging. Report sections (R-01 to R-05, R-07) are written in the shared report draft, not in Git.

### Starting a branch

```bash
git switch main
git pull origin main
git switch -c <branch>
git push -u origin <branch>
```

## Commits

Use semantic commits, as the spec recommends: `<type>(<scope>): <summary>`.

| Type | Use |
| --- | --- |
| `feat` | New behavior, such as `feat(dtl): add gain ratio split` |
| `fix` | Bug fix |
| `test` | Tests only |
| `docs` | Documents, README, report files |
| `refactor` | Same behavior, cleaner code |
| `chore` | Scaffolding, dependencies, configuration |

Each member commits their own work from their own account so contributions are visible.

## Definition of Done

A task is done when all of these hold.

- Its completion criteria in `ARCHITECTURE.md` have been checked.
- `pytest` passes.
- Nothing in `CONSTRAINT.md` is violated.
- Internet sources are cited in code comments.
- The pull request is merged into `main`.
- `TODO.md` is updated.

## Kaggle Submissions

Only Riantama submits. Before each submission, the settings come from local validation, the model is a single from-scratch model, and the run is seeded. The file has columns `id,target` with every test `id` once, and its name and local validation score are logged next to the leaderboard score. Each competition allows 10 submissions per day. The full rules are in `CONSTRAINT.md` section 1, and the competition details are in `KAGGLE.md`.

## Release

1. N-01, R-06, and X-03 are merged into `main`.
2. Mishael sets the repository to public, creates the release tag `v2.0` (Q-05), and submits the link on Edunex.
3. A fix after submission gets the next revision number (`vX.1`).
