# TEAM — G06 NamaTim

> **Last updated** 2026-11-28 · Task details are in `ARCHITECTURE.md`. Status is in `TODO.md`. Branches are in `WORKFLOW.md`.

## Members

| Name | NIM | Package |
| --- | --- | --- |
| Mishael Gilland | 18224005 | Decision Tree Learning (C4.5) |
| Irghi Satya Priangga | 18224041 | Logistic Regression |
| Levina Nathania Bunardi | 18224057 | Naive Bayes and cost-sensitive classification |
| Tiara Kusuma Wardhani | 18224059 | Linear Regression |
| Riantama Putra | 18224061 | Data pipeline, Kaggle, notebook integration, SVM, KNN |

The four algorithm packages carry the same effort. The names were assigned in NIM order, so two members can swap whole packages if both agree. Record the swap here and in `TODO.md`.

## Division of Work

Effort points are relative estimates, used only to keep the split fair.

### Riantama Putra — 53 points

| Tasks | Work | Pts |
| --- | --- | --- |
| S-01 | Repository scaffold and shared save/load | 2 |
| D-01 to D-06 | EDA, cleaning, transformation, feature selection, PCA, validation harness | 17 |
| K-01 to K-03 | Kaggle classification and regression, submissions, reproducibility | 10 |
| N-01 | Final notebook assembly | 3 |
| V-01, V-02 | SVM core, save/load, scikit-learn comparison | 9 |
| KN-01, KN-02 | KNN core, save/load, scikit-learn comparison | 5 |
| K-04 | Kaggle round 5 with SVM and KNN | 3 |
| R-01 | Report: problem description, preprocessing, Kaggle | 2 |
| R-07 | Report: SVM and KNN sections | 2 |

Bonus owned: Kaggle rank (up to 5 points). Riantama works on Kaggle alone.

### Mishael Gilland — 21 points

| Tasks | Work | Pts |
| --- | --- | --- |
| T-01 to T-03 | C4.5 core, null handling, overfitting control | 12 |
| T-04 | Save/load and scikit-learn comparison | 3 |
| T-05 | Bonus: tree image with top-N | 3 |
| R-02 | Report: DTL section | 2 |
| X-01 | Release, public repository check, Edunex submission (smallest NIM) | 1 |

Bonus owned: tree image (2 points).

### Irghi Satya Priangga — 21 points

| Tasks | Work | Pts |
| --- | --- | --- |
| L-01, L-02 | Logistic regression core, L1, L2, Elastic Net | 7 |
| L-03 | Save/load and scikit-learn comparison | 3 |
| L-04 | Bonus: contour and trajectory video | 4 |
| L-05 | Bonus: optimization algorithm | 3 |
| R-03 | Report: Logistic Regression section | 2 |
| X-02 | Generative AI usage form and task division section | 2 |

Bonus owned: video (2 points) and optimizer (2 points).

### Levina Nathania Bunardi — 21 points

| Tasks | Work | Pts |
| --- | --- | --- |
| B-01 | Naive Bayes core | 4 |
| B-02 | Save/load and scikit-learn comparison | 3 |
| B-03 | Bonus: feature-class graph | 2 |
| B-04 | Bonus: optimization algorithm | 3 |
| C-01 | Bonus: cost-sensitive classification | 5 |
| R-04, R-06 | Report: Naive Bayes and cost-sensitive sections, report assembly | 4 |

Bonus owned: graph (2 points), optimizer (2 points), and cost-sensitive (3 points). Naive Bayes is the lightest algorithm, so this package carries the most bonus and report work.

### Tiara Kusuma Wardhani — 21 points

| Tasks | Work | Pts |
| --- | --- | --- |
| G-01 to G-03 | Linear regression core, L2 and L1, normal equation | 8 |
| G-04 | Save/load, comparison with three scikit-learn models, plots | 4 |
| G-05 | Bonus: optimization algorithm | 3 |
| R-05 | Report: Linear Regression section | 2 |
| X-03, X-04 | `README.md` and `output/` curation | 4 |

Bonus owned: optimizer (2 points).

## Bonus Coverage

| Bonus | Points | Owner |
| --- | --- | --- |
| Kaggle rank | 5 | Riantama |
| Tree image | 2 | Mishael |
| Log-loss video | 2 | Irghi |
| Naive Bayes graph | 2 | Levina |
| Optimization algorithms | 6 | Irghi, Levina, Tiara |
| Cost-sensitive classification | 3 | Levina |
| **Total** | **20** | |

## Keeping It Fair

- If a task turns out much larger than its estimate, the owner says so in the group chat and the team moves a chore task (X or R) to rebalance. Algorithm cores stay with their owner.
- If Q-02 moves the optimization bonus from Naive Bayes to the decision tree, B-04 (3 points) moves to Mishael. The team then moves chore tasks so both members return to 21 points.
- Riantama took SVM and KNN on 2026-11-28 (19 points). The four other packages stay at 21 points each.
- Questions to the assistants go on the Teams assignment post, never in private messages.
