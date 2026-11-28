# CONSTRAINT — Rules That Cannot Be Broken

> **Last updated** 2026-11-28 · Applies to every team member and to the coding agent. Numbers [1] to [26] refer to the reference list in the spec (`docs/Spesifikasi Tugas Besar 2 ... .md`), which links to each slide deck, video, and article.

Breaking a rule in sections 1 to 4 can void the Kaggle bonus, zero the Kaggle Submission score, or fail the whole group (grade E for plagiarism). When a rule here and a clever idea disagree, the rule wins. When a rule here and the spec disagree, the spec wins and this file gets fixed.

## 1. Competition Integrity

These apply to both Kaggle competitions and to every model that produces a submission.

| Prohibited | What it means here |
| --- | --- |
| **Leaderboard probing** | No submission crafted to learn test labels, the public/private split, or the metric's behavior. No tuning against the leaderboard score. Model and hyperparameter choices come from local validation only. |
| **Pseudo-labeling** | No training on test rows labeled by a model's own predictions. |
| **Semi-supervised learning** | No use of test features during training in any form, including clustering, self-training, or fitting preprocessing statistics on test data. |
| **Blending** | No combining of predictions from several models, including weighted averages and rank averages. |
| **Ensembling** | No voting, bagging, boosting, stacking, random forests, or averaging across seeds or folds. |

What is required instead:

- Each submission comes from **one** model, trained once and implemented from scratch. Any algorithm that the spec or its reference list explains may be used, not only the four named in the spec's bonus paragraph. An assistant confirmed this for SVM on 2026-11-28, and the team applies it to every reference (Q-10):
  - Classification: decision trees (ID3, C4.5, CART [22] to [24], CHAID and conditional inference trees [24]), Logistic Regression [15], [16], Naive Bayes and Bayesian networks [5], KNN [4], [21], and SVM [17] to [20].
  - Regression: Linear Regression (spec), KNN regression [21], regression trees [23], [24], and support vector regression [25].
  - Still forbidden although a reference names them: Random Forest, Gradient Boosting, and XGBoost [23], [24], because they are ensembles and the spec says no ensemble. Deep learning and neural networks are only listed in passing in [2] and never explained, so they do not count.
- Cross-validation is used to choose settings. The final model is then retrained once on the training data.
- The Kaggle team name follows the competition format `[GXX]-[Nama Kelompok]` with our group name (`KAGGLE.md` section 4, Q-09).
- No external data and no hand-labeling of test rows. This includes the original public datasets behind both competitions.
- At most 10 submissions per day per competition. The up to 3 final submissions are picked by local cross-validation score, not by public leaderboard score.
- No code, predictions, or submission files are shared with or taken from another team.

## 2. Implementation Rules

- **From scratch means from scratch.** Classes in `src/models/` use math libraries only (NumPy and similar). No scikit-learn, no SciPy optimizers, and no other machine learning library inside them.
- **scikit-learn is the comparator.** It is used for the counterpart models required by the spec. Its use anywhere else waits for the answer to Q-04.
- **Build what the spec asks, including its references.** The algorithms in the spec's reference list are in scope, not only the ones named in the description (Q-10). So SVM and KNN are built next to Logistic Regression. Do not replace a required algorithm with a different one, and do not skip a required part:
  - Decision tree: C4.5, handling numeric features, categorical features, and null values. The lecture version [8] to [13]:
    - Split choice by gain ratio, Gain / SplitInformation [13]. When SplitInformation is near zero, gain ratio is applied only to attributes with at least average gain [13].
    - Numeric attributes get a binary split at a threshold between sorted neighbouring values, chosen by information gain alongside the other attributes [11].
    - Missing values follow C4.5 [12]. Gain uses only rows where the attribute is known and is scaled by the known fraction. A row with a missing value goes down every branch with a fractional weight, at fit and at predict time. No imputation runs before the tree.
    - Overfitting is handled by post-pruning from [10]: reduced-error pruning on a validation split, rule post-pruning, or pruning on the training data with a pessimistic error estimate. Depth and sample limits may be added. Any estimate formula that is not in the lecture is cited.
    - An empty branch becomes a leaf with the parent's majority class [8], [22].
  - Logistic Regression: L1, L2, and Elastic Net, with the bias not penalized. The lecture version [15], [16] fits the weights by maximum likelihood with stochastic gradient ascent, visiting rows in a shuffled order with a fixed seed, and predicts class 1 when p >= 0.5. The penalty terms and any other optimizer are not in the lectures, so their sources are cited.
  - Naive Bayes: the lecture version [5] estimates P(class) and P(feature | class) from counts and adds Laplace smoothing (+1 per count) so no probability is zero. A Gaussian likelihood for numeric features is not in the slides, so its source is cited.
  - SVM: soft-margin classifier as in lectures [17] to [19]: maximize the margin 2/||w||, slack variables with penalty `C`, and the dual form with a kernel (linear, polynomial, RBF). Classification is binary, so no multiclass scheme [20] is needed. The lecture solves the dual with quadratic programming, which NumPy does not provide, so the solver (for example SMO, Platt 1998) is written from scratch and cited. Inputs are standardized, since SVM is sensitive to feature scale [25]. `predict_proba` maps the decision value to a probability with a cited method such as Platt scaling, fitted on training data only.
  - KNN: as in lecture [4] and [21]: Euclidean, Manhattan, or Minkowski distance on scaled numeric features, 0/1 distance on symbolic features, and majority or distance-weighted voting [21]. `k` and the distance are chosen on validation data, never on test data [4]. `predict_proba` is the (weighted) vote share. Ties break the same way on every run.
  - Linear Regression: batch or mini-batch gradient descent, L2 and L1, standardized numeric features, bias not regularized. The normal equation is only a comparator.
  - scikit-learn tree comparison: `DecisionTreeClassifier(criterion='entropy', ccp_alpha=...)`. This is a CART-style tree with binary splits and cost-complexity pruning [23], not C4.5, so the report explains the differences instead of expecting identical trees.
  - Regression comparison: `LinearRegression`, `Ridge`, and `Lasso`, with at least MAE, RMSE, and R².
  - SVM and KNN comparison: scikit-learn `SVC` with the same kernel and `C`, and `KNeighborsClassifier` with the same `k`, distance, and weighting.
  - Every model can be saved and loaded.
- **Follow the lectures first.** A method taken or adapted from the internet is cited in a code comment and in the report references. An optimization bonus without a reference earns nothing.

## 3. Data Handling

- Training data and test data are never concatenated or merged.
- Test features may be inspected to check for distribution shift, but nothing is fitted on them.
- Every preprocessing step learns its statistics from training data only, then transforms the test data.
- During cross-validation, preprocessing is fitted inside each training fold. This includes imputation, scaling, PCA, and any feature selection that looks at the target (correlation, chi-squared, mutual information).
- Rows are removed from training data only (duplicates, outliers, rows with nulls). Every test row needs a prediction, so test rows are imputed or clipped, never dropped.
- Kaggle data stays in `data/`, which is git-ignored.

## 4. Reproducibility

- Every source of randomness takes a fixed seed.
- The final notebook, run on a fresh kernel, writes the same submission files that were uploaded to Kaggle.
- Before a submission counts as final, K-03 in `ARCHITECTURE.md` has been checked.

## 5. Academic Integrity

- No plagiarism. No code or report content is requested from, or given to, another group.
- "The LLM wrote it" is not an accepted excuse under the spec. Whoever owns a task understands and can explain every line in it at the demo.
- Questions to the assistants go on the Teams assignment post.

## 6. Pending Confirmations

Until the assistants answer, take the strict reading.

| Question | Strict reading used for now |
| --- | --- |
| Q-02 What counts as "not taught in class" for the optimization bonus | Anything the lectures show earns no bonus: best guess, one-factor-at-a-time, and grid search for hyperparameters [2]; forward selection, backward elimination, and randomized hill climbing for features [3]; the course's local search algorithms [1]. Training and pruning shown in the lectures also earn nothing: stochastic gradient ascent [16], batch and mini-batch gradient descent (named in the spec), the pruning methods in [10], and the attribute-cost measures in [14]. Plain gradient descent is the baseline. |
| Q-03 Regression models for the Kaggle bonus | Any from-scratch regression algorithm in the section 1 list (team reading, 2026-11-28, extended from the SVM answer in Q-10). Confirm on Teams before a final submission relies on a model other than Linear Regression. |
| Q-04 Libraries outside the from-scratch classes | pandas, NumPy, and matplotlib only. Ask before adding anything else. The `KNNImputer` example in lecture [3] does not change this. |
| Q-09 Brackets in the Kaggle team name | Use the format literally: `[G06]-[NamaTim]` |
