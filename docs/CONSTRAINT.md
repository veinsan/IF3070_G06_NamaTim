# CONSTRAINT — Rules That Cannot Be Broken

> **Last updated** 2026-12-03 · Applies to every team member and to the coding agent. Numbers [1] to [26] refer to the reference list in the spec (`docs/Spesifikasi Tugas Besar 2 ... .md`), which links to each slide deck, video, and article.

**How the rules are read (decision 2026-11-29).** Only what is written in the spec and on the two Kaggle competition pages binds the team. Anything they do not mention is assumed allowed, and each such assumption is recorded in section 6. Items marked *(team practice)* are habits the team keeps for result quality, not prohibitions. Breaking a written rule can void the Kaggle bonus, zero the Kaggle Submission score, or fail the whole group (grade E for plagiarism). When this file and the spec disagree, the spec wins and this file gets fixed.

## 1. Competition Integrity

These apply to both Kaggle competitions and to every model that produces a submission.

| Written rule | Source | What it means here |
| --- | --- | --- |
| **From scratch, no ensemble** | Spec, Kaggle bonus ("from scratch (tanpa ensemble)") | Each submission comes from one model implemented from scratch. No voting, bagging, boosting, stacking, random forests, or averaging of separately trained models, seeds, or folds. One model whose prediction combines several fitted parts inside one probabilistic formula (for example prior x likelihood, as Naive Bayes multiplies its factors) counts as one model (Q-11). |
| **Only competition data** | Kaggle rules | Use only the data on the competition page. External data, including the original public datasets, must not be used to reconstruct test labels. No hand-labeling of test rows. |
| **Reproducible** | Kaggle rules, spec | The final score must be reproducible from the submitted code; the assistants may rerun it. |
| **Limits** | Kaggle rules | At most 10 submissions per day per competition by the rules; the Kaggle API enforced 5 per day (UTC) for both competitions on 2026-12-02 and 2026-12-03, so 5 is the working limit. Up to 3 final picks; if none is picked, the best public submission counts, so the reproducible final files are picked by hand. |
| **No sharing between teams** | Kaggle rules | No code, predictions, or submission files are shared with or taken from another team. |
| **Team name** | Kaggle rules, Q-09 | `G06 - NamaTim`. |

Allowed models: any algorithm that the spec or its reference list explains, not only the four named in the spec's bonus paragraph. An assistant confirmed this for SVM on 2026-11-28, and the team applies it to every reference (Q-10):

- Classification: decision trees (ID3, C4.5, CART [22] to [24], CHAID and conditional inference trees [24]), Logistic Regression [15], [16], Naive Bayes and Bayesian networks [5], KNN [4], [21], and SVM [17] to [20].
- Regression: Linear Regression (spec), KNN regression [21], regression trees [23], [24], and support vector regression [25].
- Still forbidden although a reference names them: Random Forest, Gradient Boosting, and XGBoost [23], [24], because they are ensembles. Deep learning and neural networks are only listed in passing in [2] and never explained, so they do not count.

Not mentioned by the spec or the Kaggle rules, so assumed allowed (Q-12): using public leaderboard feedback, pseudo-labeling, semi-supervised use of test features, preprocessing statistics computed on test features, and handling training and test rows in one table.

*(Team practice)* Settings and the up to 3 final picks come from local cross-validation, because the public split is only 30% of test and noisy (about ±0.003 AUC); the final model is retrained once on the training data.

## 2. Implementation Rules

- **From scratch means from scratch.** Classes in `src/models/` use math libraries only (NumPy and similar). No scikit-learn, no SciPy optimizers, and no other machine learning library inside them.
- **scikit-learn stays outside the models.** It provides the counterpart models required by the spec, and outside `src/models/` it may also do preprocessing, PCA, splits, and metrics (Q-04). A Kaggle pipeline never uses a scikit-learn estimator that learns a predictor.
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
| Q-02 Which algorithms count for the optimization bonus, and what is "not taught in class" | Assumed. The spec says "poin 2–5" in one place and "poin 2–4" in another, so the union counts: Logistic Regression or KNN (point 2), Naive Bayes (point 3), and Linear Regression (point 5). SVM counts too, as a reference algorithm (Q-10). Only C4.5 (point 1) is left out. At most three algorithms earn points (6 points). Methods the lectures show earn nothing: best guess, one-factor-at-a-time, and grid search for hyperparameters [2]; forward selection, backward elimination, and randomized hill climbing for features [3]; the course's local search algorithms [1]; stochastic gradient ascent [16]; batch and mini-batch gradient descent (named in the spec); the pruning methods in [10]; and the attribute-cost measures in [14]. Plain gradient descent is the baseline. |
| Q-03 Regression models for the Kaggle bonus | Assumed. Any from-scratch regression algorithm in the section 1 list, following Q-10. |
| Q-04 Libraries outside the from-scratch classes | Assumed. Outside the from-scratch classes, any common library may be used: pandas, NumPy, matplotlib, seaborn, scikit-learn (scalers, encoders, PCA, splits, metrics, and the comparison models), imbalanced-learn, graphviz or networkx for the bonus images, and ffmpeg through `matplotlib.animation` for the video. The spec limits libraries only inside the from-scratch implementations, and lecture [3] itself uses pandas and scikit-learn. One limit stays for Kaggle pipelines: no scikit-learn estimator that learns a predictor (such as `KNNImputer` or `IterativeImputer`), since that would put a library model inside the submission. |
| Q-05 Release tag | Answered: `v2.0`. |
| Q-06 Save and load | Assumed: every from-scratch model can be saved and loaded, not only Linear Regression. |
| Q-07 Number of final notebooks | Answered: two, `src/notebook_classification.ipynb` and `src/notebook_regression.ipynb`. |
| Q-09 Kaggle team name | Answered: `G06 - NamaTim`, as the competition page shows it. |
| Q-10 SVM and other reference algorithms | Answered by an assistant on 2026-11-28: SVM from scratch is expected. The team applies the same answer to every algorithm a reference explains (section 1). |
| Q-11 A model that combines fitted parts in one formula | Assumed 2026-11-29 (user): one model whose prediction multiplies a fitted prior by a fitted likelihood, such as the market-weighted regression (rounded-mean Linear Regression prior x a nearest-neighbour price likelihood, `src/kaggle/audit_reg_market.py`), counts as one model, not an ensemble; nothing in the spec or the Kaggle rules forbids it. The neighbour search uses SciPy's `cKDTree`, read as a mathematics library under the spec. |
| Q-12 Practices the spec and the Kaggle rules do not mention | Assumed 2026-11-29 (user): allowed. Leaderboard feedback, pseudo-labeling, semi-supervised use of test features, and test-fitted preprocessing are not prohibited; the team still chooses settings and final picks by local CV as a practice. |
| Q-13 Latent variables inside the one-formula regression model | Assumed 2026-12-03 (agent, extending Q-11): the final regression (`src/kaggle/final_reg.py`) multiplies the Linear Regression prior by price likelihoods that sum over quantities the row does not show: the price group of a player without a position (weighted by a from-scratch softmax regression on the attributes), the one-step jitter of age and potential, and the release-clause neighbours matched by position, league level, and wage. Summing one likelihood over a latent variable is part of one probabilistic model, not a combination of separately trained predictions, so it stays one model under Q-11. Self-training with pseudo-labelled test rows (allowed under Q-12) was tested in round 6 for classification and rejected by cross-validation; no final model uses test labels, guessed or real. |
| Q-14 Where the final notebooks run | Decided 2026-12-03 (user): locally, with no Kaggle kernel. The notebooks are generated by `src/build_notebook_*.py`, executed with `jupyter nbconvert --execute`, and each asserts that the sha256 of its submission file equals the uploaded file recorded in `output/submissions/submitted.json`, which meets the reproducibility rule. Supersedes the 2026-12-01 kernel setup (`KAGGLE.md` section 8). |
| Q-15 Mathematical libraries inside the Kaggle pipelines | Assumed 2026-12-03, extending Q-11: the final Kaggle models may call SciPy's numerical routines (`scipy.linalg.solve`, `scipy.sparse.coo_matrix`, `scipy.spatial.cKDTree`, `scipy.spatial.distance.cdist`, `scipy.special.ndtr`) and `threadpoolctl` (fixes the number of BLAS threads so the submission files are byte-stable). They compute linear algebra, distances, and the normal CDF; none of them learns a predictor, so they count as mathematics libraries under the spec. |
