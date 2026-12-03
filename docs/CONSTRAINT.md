# CONSTRAINT — Rules That Cannot Be Broken

> **Last updated** 2026-12-03 · Applies to every team member and to the coding agent. Numbers [1] to [26] refer to the reference list in the spec (`docs/Spesifikasi Tugas Besar 2 ... .md`), which links to each slide deck, video, and article.

**How the rules are read (decision 2026-11-29, extended 2026-12-03).** Only what is written in the spec, on the two Kaggle competition pages, and in the assistants' answers (Q-16) binds the team. Anything they do not mention is assumed allowed, and each such assumption is recorded in section 6. Items marked *(team practice)* are habits the team keeps for result quality, not prohibitions. Breaking a written rule can void the Kaggle bonus, zero the Kaggle Submission score, or fail the whole group (grade E for plagiarism). When this file and the spec disagree, the spec wins and this file gets fixed.

## 1. Competition Integrity

These apply to both Kaggle competitions and to every model that produces a submission.

| Written rule | Source | What it means here |
| --- | --- | --- |
| **From scratch, no ensemble, no helper model** | Spec, Kaggle bonus ("from scratch (tanpa ensemble)"), assistant answer Q-16 | Each submission comes from one model implemented from scratch: KNN, DTL, Logistic Regression, Naive Bayes, or Linear Regression. No voting, bagging, boosting, stacking, random forests, or averaging of separately trained models, seeds, or folds. No helper model either: a separately fitted model that corrects or calibrates the prediction (residual correction such as HistGradientBoosting, a market-value estimator that calibrates the rating) is forbidden. Feature weights learned inside the model, such as NCA weights inside KNN, are allowed, and by the user's decision of 2026-12-03 so are imputation regressions and a position classifier in the preprocessing (Q-16). |
| **Only competition data** | Kaggle rules | Use only the data on the competition page. External data, including the original public datasets, must not be used to reconstruct test labels. No hand-labeling of test rows. |
| **Reproducible** | Kaggle rules, spec | The final score must be reproducible from the submitted code; the assistants may rerun it. |
| **Limits** | Kaggle rules | At most 10 submissions per day per competition by the rules; the Kaggle API enforced 5 per day (UTC) for both competitions on 2026-12-02 and 2026-12-03, so 5 is the working limit. Up to 3 final picks; if none is picked, the best public submission counts, so the reproducible final files are picked by hand. |
| **No sharing between teams** | Kaggle rules | No code, predictions, or submission files are shared with or taken from another team. |
| **Team name** | Kaggle rules, Q-09 | `G06 - NamaTim`. |

Allowed models (assistant answer of 2026-12-03, Q-16, which replaces the wider reading of Q-10):

- Classification: KNN [4], [21], decision tree learning (ID3, C4.5, or CART), Logistic Regression [15], [16], and Naive Bayes [5], all from scratch.
- Regression: Linear Regression (spec), and the same from-scratch KNN or regression tree (CART) if they are used.
- Forbidden: SVM and support vector regression, every ensemble (Random Forest, Gradient Boosting, XGBoost [23], [24]), deep learning, and every second model that corrects or calibrates the final prediction (Q-16).

Not mentioned by the spec or the Kaggle rules, so assumed allowed (Q-12): using public leaderboard feedback, pseudo-labeling, semi-supervised use of test features, preprocessing statistics computed on test features, and handling training and test rows in one table. None of the final models uses them.

*(Team practice)* Settings and the up to 3 final picks come from local cross-validation, because the public split is only 30% of test and noisy (about ±0.003 AUC); the final model is retrained once on the training data.

## 2. Implementation Rules

- **From scratch means from scratch.** Classes in `src/models/` compute with math libraries only (NumPy and similar). No scikit-learn, no SciPy optimizers, and no other machine learning library inside them. pandas may pass the input in, as long as the computation is NumPy (Q-16).
- **scikit-learn stays outside the models.** It provides the counterpart models required by the spec, and outside `src/models/` it may do preprocessing (for example `mutual_info_classif`, `train_test_split`, scalers, PCA), `KFold` / `StratifiedKFold`, and metrics (Q-04, Q-16). A Kaggle pipeline never uses a scikit-learn estimator that learns a predictor.
- **Build what the spec asks.** KNN, DTL, Logistic Regression, Naive Bayes, and Linear Regression from scratch (Q-16). Do not replace a required algorithm with a different one, and do not skip a required part:
  - Decision tree: C4.5, handling numeric features, categorical features, and null values. The lecture version [8] to [13]:
    - Split choice by gain ratio, Gain / SplitInformation [13]. When SplitInformation is near zero, gain ratio is applied only to attributes with at least average gain [13].
    - Numeric attributes get a binary split at a threshold between sorted neighbouring values, chosen by information gain alongside the other attributes [11].
    - Missing values follow C4.5 [12]. Gain uses only rows where the attribute is known and is scaled by the known fraction. A row with a missing value goes down every branch with a fractional weight, at fit and at predict time. No imputation runs before the tree.
    - Overfitting is handled by post-pruning from [10]: reduced-error pruning on a validation split, rule post-pruning, or pruning on the training data with a pessimistic error estimate. Depth and sample limits may be added. Any estimate formula that is not in the lecture is cited.
    - An empty branch becomes a leaf with the parent's majority class [8], [22].
  - Logistic Regression: L1, L2, and Elastic Net, with the bias not penalized. The lecture version [15], [16] fits the weights by maximum likelihood with stochastic gradient ascent, visiting rows in a shuffled order with a fixed seed, and predicts class 1 when p >= 0.5. The penalty terms and any other optimizer are not in the lectures, so their sources are cited.
  - Naive Bayes: the lecture version [5] estimates P(class) and P(feature | class) from counts and adds Laplace smoothing (+1 per count) so no probability is zero. A Gaussian likelihood for numeric features is not in the slides, so its source is cited.
  - KNN: as in lecture [4] and [21]: Euclidean, Manhattan, or Minkowski distance on scaled numeric features, 0/1 distance on symbolic features, and majority or distance-weighted voting [21]. `k` and the distance are chosen on validation data, never on test data [4]. `predict_proba` is the (weighted) vote share. Ties break the same way on every run. Learned feature weights (NCA) inside the KNN are allowed (Q-16).
  - Linear Regression: batch or mini-batch gradient descent, L2 and L1, standardized numeric features, bias not regularized. The normal equation is only a comparator.
  - scikit-learn tree comparison: `DecisionTreeClassifier(criterion='entropy', ccp_alpha=...)`. This is a CART-style tree with binary splits and cost-complexity pruning [23], not C4.5, so the report explains the differences instead of expecting identical trees.
  - Regression comparison: `LinearRegression`, `Ridge`, and `Lasso`, with at least MAE, RMSE, and R². `DecisionTreeRegressor` may be added as a comparator (Q-16).
  - KNN comparison: `KNeighborsClassifier` with the same `k`, distance, and weighting.
  - Every model can be saved and loaded.
- **Follow the lectures first.** A method taken or adapted from the internet is cited in a code comment and in the report references. An optimization bonus without a reference earns nothing.

## 3. Data Handling

- Every test row needs a prediction, so test rows are imputed or clipped, never dropped (the submission must list every `id`). Rows may be removed from training data (duplicates, outliers, rows with nulls).
- Kaggle data stays in `data/`, which is git-ignored, so competition files are never shared (Kaggle rules).
- *(Team practice)* Preprocessing statistics are fitted on the training rows, and inside each training fold during cross-validation (imputation, scaling, PCA, target-based feature selection), so that CV scores stay honest. Since 2026-11-29 this is no longer a prohibition (Q-12).

## 4. Reproducibility

- Every source of randomness takes a fixed seed.
- The final notebook, run on a fresh kernel, writes the same submission files that were uploaded to Kaggle.
- Before a submission counts as final, K-03 in `ARCHITECTURE.md` has been checked.

## 5. Academic Integrity

- No plagiarism. No code or report content is requested from, or given to, another group.
- "The LLM wrote it" is not an accepted excuse under the spec. Whoever owns a task understands and can explain every line in it at the demo.
- Questions to the assistants go on the Teams assignment post.

## 6. Answers and Assumptions

Each open question is settled by an answer or by a team assumption read from the spec, the references, and the assistant's answer in Q-10. The full question text is in `TODO.md`.

| Question | Rule used |
| --- | --- |
| Q-02 Which algorithms count for the optimization bonus, and what is "not taught in class" | Assumed. The spec says "poin 2–5" in one place and "poin 2–4" in another, so the union counts: Logistic Regression or KNN (point 2), Naive Bayes (point 3), and Linear Regression (point 5). SVM counts too, as a reference algorithm (Q-10). Only C4.5 (point 1) is left out. At most three algorithms earn points (6 points). (Revised 2026-12-03: the SVM optimizer no longer counts, since SVM is dropped under Q-16.) Methods the lectures show earn nothing: best guess, one-factor-at-a-time, and grid search for hyperparameters [2]; forward selection, backward elimination, and randomized hill climbing for features [3]; the course's local search algorithms [1]; stochastic gradient ascent [16]; batch and mini-batch gradient descent (named in the spec); the pruning methods in [10]; and the attribute-cost measures in [14]. Plain gradient descent is the baseline. |
| Q-03 Regression models for the Kaggle bonus | Revised 2026-12-03 by Q-16: Linear Regression, KNN, or a regression tree (CART) from scratch, with no helper model. The final regression is Linear Regression (GD + L1). |
| Q-04 Libraries outside the from-scratch classes | Assumed, confirmed for scikit-learn by Q-16. Outside the from-scratch classes, any common library may be used: pandas, NumPy, matplotlib, seaborn, scikit-learn (scalers, encoders, `mutual_info_classif`, PCA, `train_test_split`, `KFold` / `StratifiedKFold`, metrics, and the comparison models), imbalanced-learn, graphviz or networkx for the bonus images, and ffmpeg through `matplotlib.animation` for the video. The spec limits libraries only inside the from-scratch implementations, and lecture [3] itself uses pandas and scikit-learn. One limit stays for Kaggle pipelines: no scikit-learn estimator that learns a predictor (such as `KNNImputer` or `IterativeImputer`), since that would put a library model inside the submission. |
| Q-05 Release tag | Answered: `v2.0`. |
| Q-06 Save and load | Assumed: every from-scratch model can be saved and loaded, not only Linear Regression. |
| Q-07 Number of final notebooks | Answered: two, `src/notebook_classification.ipynb` and `src/notebook_regression.ipynb`. |
| Q-09 Kaggle team name | Answered: `G06 - NamaTim`, as the competition page shows it. |
| Q-10 SVM and other reference algorithms | Answered 2026-11-28 (SVM from scratch expected), **superseded 2026-12-03 by Q-16**: SVM is not allowed, so the SVM code (`src/models/svm.py`, `src/kaggle/svm.py`, `FinalSVM`) and its notebook sections are removed. |
| Q-11 A model that combines fitted parts in one formula | Assumed 2026-11-29, **withdrawn 2026-12-03 by Q-16**: a separately fitted part whose output feeds the final model (the nearest-neighbour price likelihoods and the tier price regression of the market-weighted regression) is a helper model, so that regression is no longer used. |
| Q-12 Practices the spec and the Kaggle rules do not mention | Assumed 2026-11-29 (user): allowed. Leaderboard feedback, pseudo-labeling, semi-supervised use of test features, and test-fitted preprocessing are not prohibited; the team still chooses settings and final picks by local CV as a practice. |
| Q-13 Latent variables inside the one-formula regression model | Assumed 2026-12-03 for the round 6 regression, **withdrawn the same day by Q-16**: that model used a softmax position classifier and price models whose outputs fed the rating, which are helper models. Round 7 replaces it with one Linear Regression (`src/kaggle/final_reg.py`). |
| Q-14 Where the final notebooks run | Decided 2026-12-03 (user): locally, with no Kaggle kernel. The notebooks are generated by `src/build_notebook_*.py`, executed with `jupyter nbconvert --execute`, and each asserts that the sha256 of its submission file equals the uploaded file recorded in `output/submissions/submitted.json`, which meets the reproducibility rule. Supersedes the 2026-12-01 kernel setup (`KAGGLE.md` section 8). |
| Q-15 Mathematical libraries inside the Kaggle pipelines | Assumed 2026-12-03, revised the same day: the round 7 final models compute with NumPy only. `threadpoolctl` fixes the number of BLAS threads during the final fits so the submission files are byte-stable; it learns nothing. The SciPy routines of the round 6 models are no longer used by any final model. |
| Q-16 Assistant answers of 2026-12-03 (binding) | Answered by the assistants: (1) scikit-learn may do preprocessing (for example `mutual_info_classif`, `train_test_split`), `KFold` / `StratifiedKFold`, and metrics; (2) pandas may pass input into the from-scratch classes as long as the computation is NumPy; (3) the Kaggle models are only KNN, DTL, Logistic Regression, Naive Bayes, and Linear Regression from scratch, SVM is not allowed, and there is no ensemble; (4) `DecisionTreeRegressor` may be a comparator; (5) helper models are forbidden, for example residual correction (such as HistGradientBoosting) or a market-value estimator that calibrates the rating; the test is "a separate model whose output is used by another model", while feature weights or NCA inside KNN are allowed. Team reading: the agent first took the safest reading (no imputation regressions and no position classifier, median imputation plus missing indicators), which cost the regression about 0.14 CV RMSE. **User decision 2026-12-03 17.45:** imputation regressions (per pattern or linear), the softmax position classifier, and the rounded-mean output with the `potensi` support belong to the preprocessing and to the one Linear Regression and stay allowed; the assistants' examples are residual correction and a market-value estimator that calibrates the rating, which is what the price likelihoods of rounds 5g and 6 did, so those stay out. The final regression is therefore the round 5b Linear Regression (Kaggle ref 59080264). The classification final was tuned and run with median imputation (the safest reading at the time) and keeps it. Selecting features with a score test on a base model's residuals (the pairs of the Logistic Regression map, the varying-coefficient pairs of `RegPrep`) is feature selection, not a model whose output feeds the prediction, so it stays. The goalkeeper threshold (mean `kiper_*` above 40) is set by hand, so it is a rule, not a model. Columns built from a missing indicator times another column (own slopes for median-filled values, `money_nan_x`, `nan_x_thr`, `money_cross_x`) are features of the one regression, which learns their weights itself. Consequences: round 7 replaces `FinalSVM` with `FinalKNN` and the round 6 price-likelihood regression with `FinalLinReg` (the round 5b model), and the SVM code is deleted. |
