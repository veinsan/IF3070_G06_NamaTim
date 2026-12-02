# ARCHITECTURE — Tugas Besar 2 IF3070

> **Last updated** 2026-11-29 · Scope comes from `PRD.md`. Status lives in `TODO.md`. Rules live in `CONSTRAINT.md`.

`src/kaggle/` holds the Kaggle implementation (data pipeline, validation, every from-scratch model), the team's base since 2026-11-29 (A-7). `src/models/base.py` and the two final notebooks exist since 2026-12-01; each owner ports their model into `src/models/`. Everything else below is the planned system.

## Technical Stack

| Area | Choice | Notes |
| --- | --- | --- |
| Language | Python 3.13 | Version on the owner's machine. Confirm the whole team uses the same minor version. |
| From-scratch math | NumPy | The only library inside `src/models/`. |
| Data handling | pandas | Used in the pipeline and notebook, not inside model classes. |
| Comparison and preprocessing | scikit-learn | Counterpart models, scalers, encoders, PCA, splits, and metrics, never inside `src/models/` (Q-04). |
| Plots and video | matplotlib | Video through `matplotlib.animation`. graphviz, networkx, and ffmpeg are allowed for the bonuses (Q-04). |
| Notebook | Jupyter | Based on the assistants' template (link in the spec). |
| Tests | pytest | Development only. |
| Version control | Git and GitHub | `origin` is `github.com/veinsan/IF3070_G06_NamaTim`. |

## System Structure

```text
src/
  models/
    base.py                  # shared save() and load()
    decision_tree.py         # DecisionTreeC45                  (Mishael)
    logistic_regression.py   # LogisticRegressionScratch        (Irghi)
    naive_bayes.py           # NaiveBayesScratch                (Levina)
    weighted_naive_bayes.py  # WeightedNaiveBayes, L-BFGS (B-04) (Levina)
    linear_regression.py     # LinearRegressionScratch          (Tiara)
    svm.py                   # SVMScratch                       (Riantama)
    knn.py                   # KNNScratch                       (Riantama)
  viz/
    tree_plot.py             # tree image, top-N                (Mishael)
    logloss_video.py         # contour and trajectory video     (Irghi)
    nb_graph.py              # feature-class graph              (Levina)
    regression_plots.py      # predicted vs actual, residuals   (Tiara)
  preprocessing.py           # cleaning, encoding, scaling, selection, PCA (Riantama)
  validation.py              # split, k-fold, metrics           (Riantama)
  experiments/               # one working notebook per owner, for comparisons
  notebook_classification.ipynb  # final classification notebook, assembled by Riantama only (Q-07)
  notebook_regression.ipynb      # final regression notebook, assembled by Riantama only (Q-07)
tests/                       # one test file per model
output/                      # metrics tables, figures, saved models, submissions
data/                        # Kaggle files, git-ignored
  t2-if3070-c-2026-2027/     # classification: train.csv, test.csv, sample_submission.csv
  t2-if3070-r-2026-2027/     # regression: same three files
docs/                        # project documents and the report PDF
```

Each owner works in their own files, so branches rarely touch the same file.

### Data flow

```text
data/train ──► preprocessing.fit(train) ──► transform(train) ──► from-scratch model ─┐
data/test  ──────────────────────────────► transform(test)  ──► sklearn counterpart ─┤
                                                                                     ▼
                                              validation.py metrics ──► output/ ──► notebook ──► report
one from-scratch model ──► predict(test) ──► output/submissions/*.csv ──► Kaggle
```

The preprocessing object learns its statistics from training data only and then transforms test data (FR-06).

### Model interface contract

Every from-scratch model follows this contract. Riantama's pipeline depends on these names.

```python
class <Model>:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "<Model>": ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...   # classifiers only
    def save(self, path: str) -> None: ...                      # from base.py
    @classmethod
    def load(cls, path: str) -> "<Model>": ...                  # from base.py
```

- `predict_proba` returns shape `(n_samples, n_classes)` with columns ordered as `self.classes_`.
- Anything random takes `random_state: int` in the constructor.
- `DecisionTreeC45` and `NaiveBayesScratch` take `categorical_features: list[int]` (column indexes). `DecisionTreeC45` accepts `NaN` in `X` at fit and predict time.
- `LogisticRegressionScratch` and `LinearRegressionScratch` receive numeric, imputed, standardized arrays. Both take `penalty` (`None`, `"l1"`, `"l2"`, and for logistic regression `"elasticnet"`), `alpha`, and `batch_size`. Logistic regression also takes `l1_ratio`.
- `LogisticRegressionScratch` stores the parameter history per iteration in `history_` for the video.
- `SVMScratch` takes `C`, `kernel` (`"linear"`, `"poly"`, `"rbf"`), `degree`, `gamma`, `tol`, `max_iter`, and `random_state`. It also exposes `decision_function(X)` and stores `support_` and `dual_coef_`.
- `KNNScratch` takes `k`, `metric` (`"euclidean"`, `"manhattan"`, `"minkowski"`), `p`, and `weights` (`"uniform"`, `"distance"`). It receives scaled arrays.
- Bonus entry points: `plot_tree(model, top_n: int, path: str)`, `make_loss_video(model, X, y, path: str)`, `plot_nb_graph(model, feature_names: list[str], path: str)`.
- Classification is binary (Q-01 answered, `KAGGLE.md`). `classes_` is `[0, 1]`, so `predict_proba(X)[:, 1]` is the phishing probability that goes into the submission. No multiclass scheme is needed.
- The classification data is all numeric, so `categorical_features` is empty there. The regression data has three categorical columns (`posisi_utama`, `kaki_dominan`, `tipe_badan`), which the pipeline one-hot encodes before Linear Regression.

## Decisions

| ID | Decision | Alternatives considered | Reason |
| --- | --- | --- | --- |
| A-1 | DTL uses C4.5 | CART: mirrors scikit-learn but its null handling must be designed from nothing. ID3: categorical only, so it needs extensions anyway. | C4.5 matches the lecture videos on continuous attributes, missing values, gain ratio, and overfitting. The spec asks to follow the lectures first. |
| A-2 | Logistic Regression for the spec's "LogReg or KNN" choice, and KNN built as well | Logistic Regression only (the 2026-11-13 decision). | The 2-point video bonus exists only for Logistic Regression. Since 2026-11-28 every algorithm in the references is in scope (A-6), so KNN is added. |
| A-3 | Riantama owns the data pipeline and both Kaggle competitions | Kaggle only, with the pipeline split among four members. | Pipeline quality drives the Kaggle score, and this keeps the other four packages equal. |
| A-4 | Riantama creates the two final notebooks, one per task (Q-07); since 2026-11-29 each owner then edits only their own section | One person assembles everything; everyone edits freely. | `.ipynb` files merge badly, so the notebooks take one pull request at a time and each owner touches only their own cells (`WORKFLOW.md`). |
| A-6 | SVM and KNN from scratch, owned by Riantama | Stay with the algorithms named in the spec description. | An assistant said on 2026-11-28 that SVM from scratch is expected because it is in the references (Q-10). Both models also widen the Kaggle model search. |
| A-7 | `src/kaggle/` is the base for every algorithm (2026-11-29) | Each owner writes their algorithm from nothing. | The Kaggle code already implements every algorithm with tests and save/load, so owners port it to `src/models/`, add what the course version needs, and spend the time on bonuses and the report. |
| A-5 | `main` and short-lived feature branches, no `dev` (changed 2026-11-28) | `main`, `dev`, and feature branches created up front. | Branches created early fell behind `main`, and `dev` added a merge step without adding safety. Each member creates a branch from the latest `main` when a task starts and opens a pull request into `main` with one approval. Details in `WORKFLOW.md`. |

## Implementation Plan

Effort points are relative estimates used to balance the work (`TEAM.md`). Dates are proposals and can move with team agreement.

| Milestone | Target date | Meaning |
| --- | --- | --- |
| M0 | Sun 15 Nov 2026 | Documents agreed, repository scaffolded |
| M1 | Sun 22 Nov 2026 | Core from-scratch models pass their sanity tests |
| M2 | Fri 27 Nov 2026 | scikit-learn comparisons and algorithm bonuses done |
| M3 | Mon 30 Nov 2026 | Kaggle final, cost-sensitive section, notebook assembled |
| M4 | Wed 2 Dec 2026 | Report, README, release (one day of buffer) |

Model tasks use toy data and `sklearn.datasets` for their tests, so they do not depend on the Kaggle data. The Kaggle data was released on 2026-11-16, so the D and K tasks are no longer blocked by it.

| ID | Step | Owner | Pts | Due | Depends on | Completion criteria |
| --- | --- | --- | --- | --- | --- | --- |
| S-01 | Scaffold `src/`, `tests/`, `output/`, `requirements.txt`, and `src/models/base.py` | Riantama | 2 | M0 | — | A save-then-load round trip of a dummy model passes in `pytest`. A clean environment installs from `requirements.txt`. |
| D-01 | Load both datasets and write the data understanding (EDA), starting from `KAGGLE.md` sections 5 and 6 | Riantama | 3 | M1 | — | The notebook section lists feature types, missing rates, target distribution, and the findings that drive later steps. |
| D-02 | Cleaning: missing values, duplicates, invalid values | Riantama | 3 | M1 | D-01 | No missing values remain in the arrays sent to logistic and linear regression. Rows are dropped from training data only, and the test row count is unchanged. Each step states its reason. |
| D-03 | Transformation: encoding, scaling, imbalance handling | Riantama | 4 | M2 | D-02 | Statistics come from training data only. A test row with an unseen category transforms without error. |
| D-04 | Feature selection | Riantama | 2 | M2 | D-03 | Selection that looks at the target is fitted inside each CV training fold. The selected features and the selection evidence are recorded. Validation score with and without selection is reported. |
| D-05 | Dimensionality reduction (PCA) | Riantama | 2 | M2 | D-03 | Validation score with and without PCA is reported, and the keep or drop decision is written down. |
| D-06 | Validation harness: split, k-fold, classification and regression metrics | Riantama | 3 | M1 | S-01 | The same seed gives the same folds. Metrics match the scikit-learn metric functions on a toy example. |
| T-01 | C4.5 core: entropy, gain ratio, categorical splits, numeric threshold splits | Mishael | 6 | M1 | S-01 | On a toy set with numeric and categorical features, held-out accuracy is within 5 points of `DecisionTreeClassifier(criterion='entropy')`. On the lecture Play Tennis data, the root is Outlook with gain 0.246 and Gain(Humidity) is 0.151 [9]. |
| T-02 | Null handling at fit and predict time, C4.5 fractional method [12] | Mishael | 3 | M1 | T-01 | Fit and predict run on data with `NaN` in numeric and categorical columns, with no prior imputation. Gain is scaled by the known fraction, and a row with a missing value is split across branches by weight. |
| T-03 | Overfitting control: depth and sample limits, plus post-pruning from lecture [10] (reduced-error, rule post-pruning, or pessimistic estimate on training data) | Mishael | 3 | M2 | T-01 | A pruned tree has fewer nodes than the unpruned tree and its validation accuracy does not drop. |
| T-04 | Save and load, scikit-learn comparison with metrics and plots | Mishael | 3 | M2 | T-02, D-06 | A loaded model predicts the same as before saving. The comparison table and figure are in `output/`. The write-up explains that scikit-learn grows a CART-style binary tree with cost-complexity pruning [23], not C4.5. |
| T-05 | Bonus: tree image with a `top_n` parameter | Mishael | 3 | M2 | T-01 | Two different `top_n` values produce two different images, each showing that number of branches. |
| L-01 | Logistic regression core: sigmoid, log-loss, maximum likelihood by stochastic gradient ascent as in lecture [16] | Irghi | 4 | M1 | S-01 | On a toy set, accuracy is within 2 points of scikit-learn `LogisticRegression` and the loss decreases over iterations. |
| L-02 | L1, L2, and Elastic Net, bias excluded | Irghi | 3 | M1 | L-01 | The penalty source is cited, since the lectures do not cover it. A larger `alpha` shrinks the weight norm. L1 drives some weights to zero. The bias is unaffected by the penalty term. |
| L-03 | Save and load, scikit-learn comparison per penalty | Irghi | 3 | M2 | L-02, D-06 | A loaded model predicts the same as before saving. The comparison table and figure are in `output/`. |
| L-04 | Bonus: video of log-loss contours and the (θ₀, θ₁) trajectory | Irghi | 4 | M2 | L-01 | A playable video file in `output/` shows contour lines and the path moving toward the minimum. |
| L-05 | Bonus: optimization algorithm not taught in class, with reference | Irghi | 3 | M2 | L-01, Q-02 | The algorithm is not on the taught list in `CONSTRAINT.md` section 6 (Q-02). The optimizer reaches a loss no worse than plain gradient descent on the same data. Its source is cited in the code and the report. |
| B-01 | Naive Bayes core: counts with Laplace smoothing for categorical as in lecture [5], Gaussian for numeric with its source cited, log-space | Levina | 4 | M1 | S-01 | On the lecture Play Tennis example, unsmoothed posteriors match the slide (0.0053 and 0.0206). On numeric toy data, predictions agree with `GaussianNB` on at least 99% of rows. A category unseen in training does not give a zero probability or an error. |
| B-02 | Save and load, scikit-learn comparison | Levina | 3 | M2 | B-01, D-06 | A loaded model predicts the same as before saving. The comparison table and figure are in `output/`. |
| B-03 | Bonus: graph image of features and the class variable | Levina | 2 | M2 | B-01 | An image in `output/` shows the class node linked to every feature node, labeled with real feature names. |
| B-04 | Bonus: optimization algorithm for Naive Bayes, with reference | Levina | 3 | M2 | B-01, Q-02 | The algorithm is not on the taught list in `CONSTRAINT.md` section 6 (Q-02). Validation score is no worse than the baseline. The source is cited in the code and the report. |
| C-01 | Bonus: cost-sensitive classification, False Negative costs twice False Positive | Levina | 5 | M3 | B-01, D-06 | The notebook section reports total cost before and after the change (threshold or cost matrix) and explains the difference. |
| G-01 | Linear regression core: batch and mini-batch gradient descent | Tiara | 4 | M1 | S-01 | On standardized toy data, R² is within 0.01 of scikit-learn `LinearRegression` and the loss decreases over iterations. |
| G-02 | L2 and L1, bias excluded | Tiara | 3 | M1 | G-01 | A larger `alpha` shrinks the weight norm. L1 drives some weights to zero. The bias is unaffected by the penalty term. |
| G-03 | Normal equation comparator | Tiara | 1 | M1 | G-01 | Coefficients match gradient descent within 0.01 on standardized toy data. |
| G-04 | Save and load, comparison with `LinearRegression`, `Ridge`, `Lasso`, plots | Tiara | 4 | M2 | G-02, D-06 | MAE, RMSE, and R² for all six models are in one table. Predicted-versus-actual and residual plots are in `output/`. |
| G-05 | Bonus: optimization algorithm not taught in class, with reference | Tiara | 3 | M2 | G-01, Q-02 | The algorithm is not on the taught list in `CONSTRAINT.md` section 6 (Q-02). The optimizer reaches a loss no worse than plain gradient descent on the same data. Its source is cited in the code and the report. |
| K-01 | Kaggle classification: model choice and tuning with from-scratch models | Riantama | 5 | M3 | D-03 to D-06, T-03, L-02, B-01 | The chosen single model and its local validation score are recorded. Every rule in `CONSTRAINT.md` holds. |
| K-02 | Kaggle regression: tuning | Riantama | 3 | M3 | D-03 to D-06, G-02, Q-03 | The chosen single model and its local validation score are recorded. |
| K-03 | Submissions and reproducibility check | Riantama | 2 | M3 | K-01, K-02 | A fresh-kernel rerun writes files identical to the submitted ones. The leaderboard name equals the group name. |
| V-01 | SVM core: soft margin, dual with linear, polynomial, and RBF kernels, from-scratch solver (lectures [17] to [19]) | Riantama | 6 | M3 | S-01 | On a separable toy set, every support vector satisfies y(w·x + b) ≈ 1. On toy data, accuracy is within 2 points of scikit-learn `SVC` with the same kernel and `C`. The solver source is cited. |
| V-02 | SVM save and load, scikit-learn comparison | Riantama | 3 | M3 | V-01, D-06 | A loaded model predicts the same as before saving. The comparison table and figure are in `output/`. |
| KN-01 | KNN core: distances, majority and distance-weighted voting (lecture [4], [21]) | Riantama | 3 | M3 | S-01 | On the lecture exercise in [4], the distances and the k = 5 class match the slide. Predictions match scikit-learn `KNeighborsClassifier` with the same settings on toy data. |
| KN-02 | KNN save and load, scikit-learn comparison | Riantama | 2 | M3 | KN-01, D-06 | A loaded model predicts the same as before saving. The comparison table and figure are in `output/`. |
| K-04 | Kaggle classification round 5: SVM and KNN candidates | Riantama | 3 | M3 | V-01, KN-01, K-01 | Each candidate runs on the same repeated CV folds as the current finals. A submission changes only on a paired win of at least 2 SE. Every rule in `CONSTRAINT.md` holds. |
| N-01 | Assemble the two final notebooks from the template | Riantama | 3 | M3 | T-04, T-05, L-03 to L-05, B-02 to B-04, C-01, G-04, G-05, V-02, KN-02, K-03, K-04 | "Restart and run all" finishes without errors, and every FR in `PRD.md` has a visible section. |
| X-04 | Curate `output/`: metrics tables, figures, saved models, submissions | Tiara | 2 | M3 | N-01 | Every figure used in the report exists in `output/` under the naming rule in `DESIGN.md`. |
| R-01 | Report: problem description, cleaning and preprocessing, Kaggle | Riantama | 2 | M4 | D-05, K-03 | Sections are in the shared report draft. |
| R-02 | Report: DTL section | Mishael | 2 | M4 | T-05 | Covers class and function descriptions with source code, plus comparison analysis and figures. |
| R-03 | Report: Logistic Regression section | Irghi | 2 | M4 | L-05 | Same coverage as R-02. |
| R-04 | Report: Naive Bayes and cost-sensitive sections | Levina | 2 | M4 | B-04, C-01 | Same coverage as R-02, plus the cost analysis. |
| R-05 | Report: Linear Regression section | Tiara | 2 | M4 | G-05 | Same coverage as R-02. |
| R-07 | Report: SVM and KNN sections | Riantama | 2 | M4 | V-02, KN-02 | Same coverage as R-02. |
| R-06 | Report assembly: cover, conclusions and suggestions, references, PDF export | Levina | 2 | M4 | R-01 to R-05, R-07, X-02 | One PDF in `docs/` contains all seven components from FR-16. |
| X-02 | Collect the Generative AI usage form and the task division section | Irghi | 2 | M4 | — | Every member's entries are in the form. The task division matches `TEAM.md`. |
| X-03 | `README.md`: description, setup, run steps, task division | Tiara | 2 | M4 | N-01 | A teammate follows the README on a clean environment and runs the notebook. |
| X-01 | Release: repository public, tag, Edunex submission | Mishael | 1 | M4 | R-06, X-03 | The release link opens in a logged-out browser and is submitted on Edunex. The tag is `v2.0` (Q-05). |

## Review Focus

These failure modes are likely and easy to miss. Each one belongs to the task named.

1. **Unseen category in test data** — Encoders, Naive Bayes, and the tree must not crash or return zero probability (D-03, B-01, T-01).
2. **Nulls at prediction time** — The tree must predict rows with missing values (T-02). A categorical value with no training rows at a node falls back to the parent's majority class (T-01).
3. **Zero-variance feature** — Standardization must not divide by zero (D-03).
4. **Numeric underflow** — Naive Bayes multiplies many small probabilities, so it works in log-space. Logistic regression clips before `log` (B-01, L-01).
5. **Unseeded randomness** — Shuffles, splits, and weight initialization take a seed, or the Kaggle result is not reproducible (D-06, L-01, G-01, K-03).
6. **Leakage** — Any statistic computed from test data, or from validation folds during cross-validation, inflates local scores (D-03, D-06).
7. **Sentinel and noisy values** — `-1` in `usia_domain` and `durasi_registrasi_domain` means missing, and `level_liga` has jittered values around 1 to 4. Treating them as real numbers distorts scaling and splits (D-02).
8. **Submission format** — `id` must be read as text, every test `id` appears exactly once, and the classification `target` is a probability, not a label (K-03).
