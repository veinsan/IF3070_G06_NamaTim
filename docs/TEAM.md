# TEAM — G06 NamaTim

> **Last updated** 2026-11-29 · Task details are in `ARCHITECTURE.md`. Status is in `TODO.md`. Branches are in `WORKFLOW.md`.

## Members

| Name | NIM | Package |
| --- | --- | --- |
| Mishael Gilland | 18224005 | Decision Tree Learning (C4.5) |
| Irghi Satya Priangga | 18224041 | Logistic Regression |
| Levina Nathania Bunardi | 18224057 | Naive Bayes and cost-sensitive classification |
| Tiara Kusuma Wardhani | 18224059 | Linear Regression |
| Riantama Putra | 18224061 | Data pipeline, Kaggle, notebook integration, SVM, KNN |

The four algorithm packages carry the same effort. The names were assigned in NIM order, so two members can swap whole packages if both agree. Record the swap here and in `TODO.md`.

## Working Model (since 2026-11-29)

Riantama's Kaggle code in `src/kaggle/` is the team's base, and everyone models from it.

1. Riantama first builds the two final notebooks, `src/notebook_classification.ipynb` and `src/notebook_regression.ipynb`, from the Kaggle notebooks (`src/experiments/kaggle_classification.ipynb`, `kaggle_regression.ipynb`) with everything that is already finished. These two notebooks are the team's reference: the same data loading, preparation, validation split, and section order for every algorithm.
2. Each owner then ports their algorithm from `src/kaggle/` into `src/models/` with the interface in `ARCHITECTURE.md`, adds what the course version needs and the Kaggle version lacks, and fills their own section of the final notebooks, their bonuses, and their report section.
3. Every owner must be able to explain every line of their ported code at the demo (`CONSTRAINT.md` section 5).

| Package | Already in `src/kaggle/` | Left for the owner |
| --- | --- | --- |
| C4.5 (Mishael) | `C45Tree` in `models.py`: gain ratio with the average-gain rule, binary numeric thresholds with the MDL correction, one branch per categorical value, fractional cases for missing values at fit and predict time, pessimistic pruning, Laplace leaves, save/load; scikit-learn comparison in the Kaggle notebook | Port to `src/models/`, check every rule against lectures [8] to [13] (for example an empty branch becomes a leaf with the parent's majority class), T-05 tree image, R-02 |
| Logistic Regression (Irghi) | `LogisticRegressionGD`: L1 (proximal step), L2, Elastic Net, unpenalized bias, batch and mini-batch gradient descent with Nesterov momentum (FISTA) and adaptive restart, save/load; scikit-learn comparison | Port; add the lecture version [16] (stochastic gradient ascent over rows shuffled with a fixed seed, class 1 when p >= 0.5); L-04 video; L-05 optimizer (the cited Nesterov/FISTA step is a candidate); R-03, X-02 |
| Naive Bayes (Levina) | `NaiveBayes`: Gaussian (cited) and Laplace-smoothed categorical likelihoods in log space, a missing value drops out of the product, save/load; scikit-learn comparison | Port; check the counts and Laplace smoothing against lecture [5]; B-03 graph, B-04 optimizer, C-01 cost-sensitive, R-04, R-06 |
| Linear Regression (Tiara) | `LinearRegressionGD`: batch and mini-batch gradient descent with Nesterov momentum, L1 (proximal step) and L2, unpenalized bias, normal-equation comparator, save/load; comparison with `LinearRegression`, `Ridge`, `Lasso` and plots in the regression notebook | Port; G-05 optimizer (the cited Nesterov/FISTA step is a candidate); R-05, X-03, X-04 |
| SVM and KNN (Riantama) | `svm.py` (SMO, linear / polynomial / RBF and learned kernels, Platt scaling), `knn.py` (KNN with learned feature weights, regression tree); comparisons in the Kaggle notebook | Port to `src/models/`, R-07 |
| Data pipeline (Riantama) | `prep.py`, `cv.py`, `eda.py`, `eda5_*.py`, `foldcache.py` | Nothing: the final notebooks reuse them |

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
- Riantama took SVM and KNN on 2026-11-28 (19 points). The four other packages stay at 21 points each.
- Since 2026-11-29 the algorithm cores start from the Kaggle base, so the core work of the other packages is smaller. The points stay as planned; the team rebalances in the group chat if one package ends up much lighter.
- Questions to the assistants go on the Teams assignment post, never in private messages.
