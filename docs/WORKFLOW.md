# WORKFLOW — How We Work

> **Last updated** 2026-11-13 · Read with `CLAUDE.md`, `TODO.md`, and `CONSTRAINT.md`.

## Working Rules for the Coding Agent

- **Proceed within scope.** Read `CLAUDE.md`, this file, and `TODO.md` first. Work independently on clear tasks that are inside `PRD.md` and allowed by `CONSTRAINT.md`.
- **Ask when a decision matters.** Ask before expanding the scope, before adding a library, before touching another owner's files, and whenever a request conflicts with `CONSTRAINT.md` or an open question in `TODO.md`.
- **Verify completion.** Check the task's completion criteria in `ARCHITECTURE.md`. Run `pytest` for model changes and "Restart and run all" for notebook changes. Record what was checked in `TODO.md` and say plainly which checks are still pending.
- **Hand off Git commands.** The user stages, commits, and pushes. After a change, summarize it and give `git add -- <changed-files>`, `git diff --cached`, `git commit -m "<message>"`, and `git push origin <branch>`.
- **Keep the documents current.** When a decision changes, update the document that owns it (`PRD.md` for scope, `ARCHITECTURE.md` for the plan, `TEAM.md` for ownership) and the affected rows in `TODO.md`.
- **Log AI use.** Tell the user what to record for the Generative AI usage form when the agent wrote or changed code or report text.

## Team Flow

1. Pick your next **Pending** task from `TODO.md` and set it to **In progress**.
2. Update `dev`, then create or switch to the task's branch (table below).
3. Build the task and its test. Commit in small steps.
4. Open a pull request into `dev`. One other member reviews it.
5. After the merge, set the task to **Done** in `TODO.md` with what was verified, and update the progress table.

## Branches

| Branch | Purpose | Rule |
| --- | --- | --- |
| `main` | Releasable state. Tagged for submission. | Receives merges from `dev` only, at milestones. No direct commits after the first one. |
| `dev` | Integration. | Receives pull requests from feature branches. One approval required. |

Feature branches start from `dev` and merge back into `dev`.

| Branch | Owner | Tasks |
| --- | --- | --- |
| `chore/project-setup` | Riantama | S-01 |
| `feat/validation` | Riantama | D-06 |
| `feat/data-pipeline` | Riantama | D-01 to D-05 |
| `feat/kaggle-classification` | Riantama | K-01 |
| `feat/kaggle-regression` | Riantama | K-02 |
| `feat/notebook-integration` | Riantama | K-03, N-01 |
| `feat/dtl-c45` | Mishael | T-01 to T-04 |
| `feat/dtl-tree-viz` | Mishael | T-05 |
| `feat/logreg` | Irghi | L-01 to L-03 |
| `feat/logreg-loss-video` | Irghi | L-04 |
| `feat/logreg-optimizer` | Irghi | L-05 |
| `feat/naive-bayes` | Levina | B-01, B-02 |
| `feat/nb-graph` | Levina | B-03 |
| `feat/nb-optimizer` | Levina | B-04 |
| `feat/cost-sensitive` | Levina | C-01 |
| `feat/linreg` | Tiara | G-01 to G-04 |
| `feat/linreg-optimizer` | Tiara | G-05 |
| `docs/readme` | Tiara | X-03, X-04 |
| `docs/report` | Levina | R-06 (adds the report PDF) |

Bonus work has its own branch so an unfinished bonus never blocks the core algorithm from merging. Report sections (R-01 to R-05) are written in the shared report draft, not in Git.

### Creating the branches

The repository has no commits yet, so branches cannot exist until the first commit. Run these once, in order.

```bash
# First commit on main
git add -- .gitignore CLAUDE.md docs/
git diff --cached
git commit -m "docs: add project planning documents"
git push -u origin main

# Integration branch
git switch -c dev
git push -u origin dev

# All feature branches, created from dev
for b in chore/project-setup feat/validation feat/data-pipeline \
         feat/kaggle-classification feat/kaggle-regression feat/notebook-integration \
         feat/dtl-c45 feat/dtl-tree-viz \
         feat/logreg feat/logreg-loss-video feat/logreg-optimizer \
         feat/naive-bayes feat/nb-graph feat/nb-optimizer feat/cost-sensitive \
         feat/linreg feat/linreg-optimizer docs/readme docs/report; do
  git branch "$b" dev
done
git push origin --all
```

Each member then runs `git fetch origin` and `git switch <branch>`.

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
- The pull request is merged into `dev`.
- `TODO.md` is updated.

## Kaggle Submissions

Only Riantama submits. Before each submission, the settings come from local validation, the model is a single from-scratch model, and the run is seeded. The file has columns `id,target` with every test `id` once, and its name and local validation score are logged next to the leaderboard score. Each competition allows 10 submissions per day. The full rules are in `CONSTRAINT.md` section 1, and the competition details are in `KAGGLE.md`.

## Release

1. `dev` is merged into `main` after N-01, R-06, and X-03 are done.
2. Mishael sets the repository to public, creates the release tag (`vX.Y`, number pending Q-05), and submits the link on Edunex.
3. A fix after submission gets the next revision number (`vX.1`).
