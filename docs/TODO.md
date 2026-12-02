# Project Tasks — Tugas Besar 2 IF3070

> **Last updated** 2026-12-02 · Hard deadline **Thu 3 Dec 2026 22.22 WIB** · Internal target **Wed 2 Dec 2026**

Task IDs, dependencies, and completion criteria come from `ARCHITECTURE.md`. Status is one of **Pending**, **In progress**, **Blocked**, or **Done**. Mark a task **Done** only after its completion criteria have been checked, and write what was checked in the last column.

## Progress

Update this table whenever a task changes to **Done**.

| Owner | Points done | Points total |
| --- | --- | --- |
| Riantama | 46 | 53 |
| Mishael | 0 | 21 |
| Irghi | 0 | 21 |
| Levina | 0 | 21 |
| Tiara | 12 | 21 |

**Working model since 2026-11-29** (`TEAM.md`): `src/kaggle/` is the team's base. Riantama builds the two final notebooks first from the Kaggle notebooks; each owner then ports their algorithm into `src/models/`, adds what the course version needs, and fills their own notebook section, bonuses, and report section.

## M0 — Setup (Sun 15 Nov 2026)

| ID | Task | Owner | Pts | Status | Next step or verification |
| --- | --- | --- | --- | --- | --- |
| S-00 | Project documents | Riantama | — | Done | Files exist in `docs/` and `CLAUDE.md`. Team review still pending. |
| S-01 | Scaffold folders, `requirements.txt`, `src/models/base.py` | Riantama | 2 | Done | 2026-12-01: `src/models/base.py` (`SaveLoadMixin`, same as `src/kaggle/models.py`) and `tests/test_models_base.py` (save-then-load round trip passes); `scipy` added to `requirements.txt` (used by `src/kaggle/`). Merged in pull request #17. Every owner imports `from src.models.base import SaveLoadMixin`. |

## M1 — Core models (Sun 22 Nov 2026)

| ID | Task | Owner | Pts | Status | Next step or verification |
| --- | --- | --- | --- | --- | --- |
| D-06 | Validation harness and metrics | Riantama | 3 | Done | Base in `src/kaggle/` (`cv.py`: repeated (stratified) K-fold, paired comparison); the final notebooks reuse it. |
| D-01 | Load data and EDA | Riantama | 3 | Done | Base in `src/kaggle/` (`eda.py`, `eda5_*.py`, findings in `KAGGLE.md` sections 5 to 8); the final notebooks reuse it. |
| D-02 | Cleaning | Riantama | 3 | Done | Base in `src/kaggle/` (`prep.py`: sentinels, NaN indicators, per-pattern imputation, `level_liga`); the final notebooks reuse it. |
| T-01 | C4.5 core | Mishael | 6 | Pending | Start from `C45Tree` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Check every rule against lectures [8] to [13]. |
| T-02 | Null handling in the tree | Mishael | 3 | Pending | Start from `C45Tree` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Fractional missing values are already there; check them against lecture [12]. |
| L-01 | Logistic regression core | Irghi | 4 | Pending | Start from `LogisticRegressionGD` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Add the lecture version [16]: stochastic gradient ascent, shuffled with a seed, class 1 when p >= 0.5. |
| L-02 | L1, L2, Elastic Net | Irghi | 3 | Pending | Start from `LogisticRegressionGD` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. L1, L2, and Elastic Net are already there; cite the penalty source. |
| B-01 | Naive Bayes core | Levina | 4 | Pending | Start from `NaiveBayes` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Check the counts and Laplace smoothing against lecture [5]; cite the Gaussian part. |
| G-01 | Linear regression core | Tiara | 4 | Done | PR #24 (2026-12-02). `LinearRegressionScratch` in `src/models/linear_regression.py`: batch and mini-batch gradient descent, step 1/L (mini-batch: a step safe for every batch, cited). `tests/test_linear_regression.py`: R² within 0.01 of `LinearRegression` for batch and mini-batch (batch 32), batch loss never increases, mini-batch reproducible with a seed. Notebook: batch GD reaches the normal equation on the plain matrix (max weight difference 1.71e-4 after 13,849 iterations). |
| G-02 | L2 and L1 | Tiara | 3 | Done | PR #24. Tests: a larger `alpha` shrinks the weight norm (L1 and L2), L1 sets weights to exactly 0, a huge penalty leaves the bias at mean(y), coefficients match `Ridge(alpha=n*alpha)` and `Lasso(alpha)` within 1e-6. Ridge and lasso sources cited in the module. |
| G-03 | Normal equation comparator | Tiara | 1 | Done | PR #24. `solver='normal'`, bias not regularized, L1 rejected. Tests: coefficients match gradient descent within 0.01 (no penalty and L2). |

## M2 — Comparisons and algorithm bonuses (Fri 27 Nov 2026)

| ID | Task | Owner | Pts | Status | Next step or verification |
| --- | --- | --- | --- | --- | --- |
| D-03 | Encoding, scaling, imbalance | Riantama | 4 | Done | Base in `src/kaggle/` (`prep.py`: log1p, z-score, thermometer code, one-hot; classes balanced); the final notebooks reuse it. |
| D-04 | Feature selection | Riantama | 2 | Done | Base in `src/kaggle/` (`prep.py`: score-test pairs and top-k selection inside the folds); the final notebooks reuse it. |
| D-05 | PCA | Riantama | 2 | Done | Base in `src/kaggle/` (`prep.py`: PCA option, rejected by CV); the final notebooks reuse it. |
| T-03 | Tree overfitting control | Mishael | 3 | Pending | Start from `C45Tree` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Pessimistic pruning is already there; it is one of the lecture [10] methods. |
| T-04 | Tree save/load and scikit-learn comparison | Mishael | 3 | Pending | Start from `C45Tree` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Save/load and the scikit-learn comparison exist in the Kaggle notebook; move them into the final notebook section. |
| T-05 | Bonus: tree image with `top_n` | Mishael | 3 | Pending | matplotlib or graphviz (Q-04). |
| L-03 | Logistic regression save/load and comparison | Irghi | 3 | Pending | Start from `LogisticRegressionGD` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Save/load and the comparison exist in the Kaggle notebook; move them into the final notebook section. |
| L-04 | Bonus: contour and trajectory video | Irghi | 4 | Pending | `matplotlib.animation` with ffmpeg (Q-04). |
| L-05 | Bonus: optimizer for logistic regression | Irghi | 3 | Pending | Avoid the taught list in `CONSTRAINT.md` section 6. Find the reference first. |
| B-02 | Naive Bayes save/load and comparison | Levina | 3 | Pending | Start from `NaiveBayes` in `src/kaggle/` (`TEAM.md`, working model); port it to `src/models/` with the interface in `ARCHITECTURE.md`. Save/load and the comparison exist in the Kaggle notebook; move them into the final notebook section. |
| B-03 | Bonus: Naive Bayes graph | Levina | 2 | Pending | matplotlib, graphviz, or networkx (Q-04). |
| B-04 | Bonus: optimizer for Naive Bayes | Levina | 3 | Pending | Naive Bayes counts (Q-02). Avoid the taught list in `CONSTRAINT.md` section 6. |
| G-04 | Linear regression save/load, comparison, plots | Tiara | 4 | Done | PR #24. Save/load test passes; in the notebook all four saved models give identical predictions after loading. Comparison table (MAE, RMSE, R² for the three from-scratch models and `LinearRegression`, `Ridge`, `Lasso`) agrees to five decimals. Figures in `output/regression/`: `linreg_pred_vs_actual_residuals.png`, `linreg_comparison_sklearn.png`, `linreg_training_loss.png`, `linreg_batch_vs_minibatch_loss.png`. Fresh-kernel run on Tiara's machine: no errors, but `regression_1.csv` / `regression_2.csv` differ from the recorded hashes by at most 2e-7 (environment floating point; files not committed, flagged to Riantama for K-03). |
| G-05 | Bonus: optimizer for linear regression | Tiara | 3 | In progress | Nesterov acceleration (FISTA for L1) with adaptive restart, `optimizer='nesterov'`; not on the taught list (Q-02). References: Nesterov 1983, Beck and Teboulle 2009, O'Donoghue and Candès 2015. Branch `feat/linreg-optimizer`: notebook bonus section and `tests/test_linear_regression.py` (loss no worse than plain GD with the same budget, fewer iterations to the same tolerance). |

## M3 — Kaggle and integration (Mon 30 Nov 2026)

| ID | Task | Owner | Pts | Status | Next step or verification |
| --- | --- | --- | --- | --- | --- |
| K-01 | Kaggle classification | Riantama | 5 | Done | Single from-scratch LR in `src/kaggle/models.py` (own Kaggle models, `src/models/` untouched). Round 4 (2026-11-20), repeated stratified 5-fold x3 CV AUC: submission 1 (round 3 submission 1 features + score-test base models at alpha 5e-3 + a second score-test stage of 200 (thermometer bit) x (column) varying-coefficient products at 8x L2; elastic net alpha 3e-3, l1_ratio 0.05) 0.99056 ± 0.0011, gap +0.0062, +0.00059 ± 0.00017 (2 SE) over round 3 submission 1 and +0.00081 ± 0.00019 over round 3 submission 2; submission 2 (same features, median imputation, L2) 0.99037 ± 0.0011, +0.00041 ± 0.00016 / +0.00062 ± 0.00017 over the round 3 files. Round 3: CV 0.98996 / 0.98975, public 0.98805 / 0.98781. Best C4.5 0.969, best NB 0.948. Plateau: 10 runs after the best gave no paired gain > 2 SE. Log in `output/experiments/classification_log.md` (section Round 4). |
| K-02 | Kaggle regression | Riantama | 3 | Done | From-scratch GD Linear Regression (Q-03 strict reading). Round 4 (2026-11-20), repeated 5-fold x3 CV RMSE: submission 1 (GD L1 2e-4) 0.37678 ± 0.006, submission 2 (GD L2 1e-5) 0.37927, baseline 6.9676; -0.01132 ± 0.00086 (2 SE, all 15 folds better) over round 3 submission 1 and -0.00985 ± 0.00116 over round 3 submission 2 (round 3: CV 0.38811 / 0.38912, public 0.39733 / 0.39743). Round 4 treats a zero market value or wage as missing (77 no-club rows had been extreme leverage points, -0.0063) and adds varying-coefficient terms (thermometer bits of a x scaled b): 8 fixed pairs (age slope varies with potential, reactions, and money; potential and reactions slopes vary with age and with each other) plus 4 pairs chosen in the training data by a score test (-0.0050 together with the doubled L1). GD L2 matches the normal equation (max prediction difference 7.1e-5). Plateau: 11 runs after the best gave no paired gain > 2 SE; ablations show the round 3 features are not fragile. Log in `output/experiments/regression_log.md` (section Round 4). |
| K-03 | Submissions and reproducibility check | Riantama | 2 | Done | Round 5 (2026-11-28) rewrote all four files in `output/submissions/` with `python -m src.kaggle.submit`, each validated against `sample_submission.csv` (`tests/test_kaggle_submit.py`); sha256 in `output/experiments/submission_hashes_script.sha`. The notebooks `src/experiments/kaggle_classification.ipynb` and `kaggle_regression.ipynb` are self-contained (the `src/kaggle` code is copied in by the builders) and write byte-identical files on a fresh kernel (`python -m nbconvert --execute`, checked 2026-11-28 for all four files; sha256 in `output/experiments/submission_hashes_script.sha`). The four round 5 files were uploaded by the user on 2026-11-28: public classification 0.99050 / 0.98982, regression 0.35738 / 0.35946 (order matches CV). Rounds 5b to 5f then changed `classification_1.csv`, `regression_1.csv`, and `regression_2.csv`; the user uploaded the new submission 1 files on 2026-11-29: public 0.99139 (classification) and 0.35256 (regression). Final picks by CV: both round 5 files plus round 4 submission 1 in each competition. |
| V-01 | SVM core | Riantama | 6 | Done | PR #19 (2026-12-01). `SVMScratch` in `src/models/svm.py` (soft margin, linear / polynomial / RBF, SMO with WSS2 cited, Platt scaling cited). `tests/test_svm.py`: on separable blobs every support vector has y(w.x + b) = 1 within 1e-3; accuracy within 2 points of `SVC` for all three kernels, decision values within 1e-2. |
| V-02 | SVM save/load and scikit-learn comparison | Riantama | 3 | Done | PR #21 (2026-12-01). Final classification notebook, run on Kaggle (kernel v4): same labels as `SVC` on 100% of the 1,605 validation rows for all three kernels, AUC within 5e-6 (linear 0.97907, polynomial 0.98702, RBF 0.98125). `output/classification/svm_knn_sklearn_comparison.csv` and `.png`; loaded model gives identical predictions. |
| KN-01 | KNN core | Riantama | 3 | Done | PR #20 (2026-12-01). `KNNScratch` in `src/models/knn.py` (Euclidean, Manhattan, Minkowski; 0/1 overlap distance for categorical features; uniform and 1/d voting; stable ties). `tests/test_knn.py`: equals `KNeighborsClassifier` for 3 distances x 2 votings; `test_lecture_exercise` reproduces the distance column of lecture [4] slide 10 and gives class 3 for k = 5. |
| KN-02 | KNN save/load and scikit-learn comparison | Riantama | 2 | Done | PR #21 (2026-12-01). Best of 12 settings on the validation split: k = 15, Manhattan, distance voting, AUC 0.98274, identical to `KNeighborsClassifier` (same labels on 100% of rows). Same CSV and figure as V-02; loaded model gives identical predictions. |
| K-04 | Kaggle round 5: SVM and KNN (classification and regression) | Riantama | 3 | Done | 2026-11-28, same 15 folds. Kaggle-only models in `src/kaggle/` (`svm.py`: SMO SVC / SVR with LIBSVM WSS2, kernel blocks, Platt, NCA and alignment kernel learning; `knn.py`: KNN with learned weights, CART regression tree), `src/models/` untouched, so V-01 and KN-01 stay open for the course versions. EDA in `src/kaggle/eda5_*.py` (`output/eda/r5_*`). Classification: one SVM with one combined kernel, linear on the round 4 LR map + 300 x RBF on the raw space with NCA feature weights (gamma 0.05, C 0.01) + 100 x RBF on the LR map (gamma 0.004, round 5b) + 300 x NCA-weighted Laplacian on the raw space (round 5e): best cached run `r5_q_g0.05` CV AUC 0.99257, +0.00201 ± 0.00033 vs round 4 submission 1; exact-pipeline submission 1 `r5_final_classification_1` (NCA on every training row) CV AUC 0.99285, +0.00229 ± 0.00032 vs round 4 submission 1 ( the uploaded two-block version had 0.99259); submission 2 (isotropic RBF block) `r5_final_classification_2` 0.99166, +0.00110 ± 0.00029. Kernel-target alignment, SVR, and plain RBF were worse; KNN with NCA weights 0.98471. Regression: same features, prediction E[round(f)] for the integer target (sigma 0.21, 0.26 for goalkeepers and missing position) with the integer support cut by `potensi` (at most potensi + 1; within potensi ± 1 from age 29, eps 0.06; round 5b): `r5_final_regression_1` CV RMSE 0.35770, -0.01908 vs round 4 submission 1 (uploaded round 5 version without the support 0.36527); submission 2 (L2) 0.36062. SVR, KNN regression (1.20), and the CART tree (1.04) were far worse. Rounds 5b to 5f (edited nearest neighbour, ramp loss, L2-SVM, full NCA, NCA log objective, feature-group and multi-scale kernels, AGOP weights, Laplacian kernels, a polynomial kernel on the map) found the map RBF block and the NCA-Laplacian block. Plateau: 11 (classification) and 10 (regression) runs after the final best without a paired gain > 2 SE. Round 5g (user): market-weighted regression (`src/kaggle/audit_reg_market.py`, `submit_reg_market.py`), CV 0.30461, public 0.29583; one model under assumption Q-11. Public (recorded only): classification 0.99050 / 0.98982, regression 0.35738 / 0.35946. Logs: `output/experiments/*_log.md`, section Round 5. The API drops the competition data source for both competitions, so since 2026-12-01 the final notebooks run on Kaggle as private kernels with the data from the private dataset `riantamaputra/tubes-dai` and the repository code from `riantamaputra/if3070-g06-src`; see `KAGGLE.md` section 8. |
| C-01 | Bonus: cost-sensitive classification | Levina | 5 | Pending | Positive class is phishing (1). A False Negative (phishing that gets through) costs twice a False Positive. Lecture [14] covers attribute measurement cost, not misclassification cost, so it does not apply here. |
| N-01 | Assemble the two final notebooks | Riantama | 3 | In progress | Stage 1 (2026-12-01): `src/notebook_classification.ipynb` and `src/notebook_regression.ipynb` copied from `src/experiments/kaggle_*.ipynb`, with an owner table under Modeling and Validation and one slot per bonus (T-05, L-04, L-05, B-03, B-04, C-01, G-05). The From-Scratch Library cells stay a frozen copy of `src/kaggle/` for the Kaggle section; owner sections import from `src.models` (the Settings cell puts the repository root on `sys.path`). Stage 2: owners fill their own sections, one pull request at a time (`WORKFLOW.md`), then a final "Restart and run all" with the submission hashes checked. |
| X-04 | Curate `output/` | Tiara | 2 | Pending | After N-01. |

## M4 — Report and release (Wed 2 Dec 2026)

| ID | Task | Owner | Pts | Status | Next step or verification |
| --- | --- | --- | --- | --- | --- |
| R-01 | Report: problem, preprocessing, Kaggle | Riantama | 2 | In progress | Draft in `docs/drafts/R-01_deskripsi_preprocessing_kaggle.md` (local, to paste into the shared report). Left: final picks and private leaderboard after the competition closes. |
| R-02 | Report: DTL | Mishael | 2 | Pending | — |
| R-03 | Report: Logistic Regression | Irghi | 2 | Pending | — |
| R-04 | Report: Naive Bayes and cost-sensitive | Levina | 2 | Pending | — |
| R-05 | Report: Linear Regression | Tiara | 2 | Pending | — |
| R-07 | Report: SVM and KNN | Riantama | 2 | In progress | Draft in `docs/drafts/R-07_svm_knn.md` (local) with the Kaggle-run numbers and the lecture exercise check. Left: paste into the shared report. |
| R-06 | Report assembly and PDF export | Levina | 2 | Pending | Needs R-01 to R-05, R-07, and X-02. |
| X-02 | Generative AI form and task division section | Irghi | 2 | Pending | — |
| X-03 | `README.md` | Tiara | 2 | Pending | After N-01. |
| X-01 | Release and Edunex submission | Mishael | 1 | Pending | Tag `v2.0` (Q-05). |

## Open Questions

Ask these as comments on the assignment post in Teams. The assistants do not answer private questions. Record the answer here and update the affected document.

| ID | Question | Why it matters | Asked by | Status |
| --- | --- | --- | --- | --- |
| Q-01 | What is the real dataset? The story says phishing and football, the dataset section says lodging cancellations. | Sets the target type, the positive class for C-01, and whether classification is binary. | Riantama | Answered 2026-11-16 by the Kaggle pages: binary phishing classification and player rating regression. See `KAGGLE.md`. |
| Q-02 | Which algorithms count for the optimization bonus? The spec says "poin 2–4" in one place and "poin 2–5" in another. Does it apply to Naive Bayes, and what counts as "not taught in class"? | Decides L-05, B-04, and G-05, worth 6 points. | Irghi | Assumed 2026-11-28: Logistic Regression or KNN, Naive Bayes, Linear Regression, and SVM count, C4.5 does not, at most three algorithms. Taught methods earn nothing. Details in `CONSTRAINT.md` section 6. |
| Q-03 | Which models are allowed for the regression Kaggle bonus? The allowed list names only classifiers. | Decides K-02. | Riantama | Assumed 2026-11-28: any from-scratch regression algorithm in the references (`CONSTRAINT.md` section 1), such as KNN regression [21] or a regression tree [23]. |
| Q-04 | Which libraries are allowed outside the from-scratch classes: scikit-learn for preprocessing and PCA, imbalanced-learn, graphviz, networkx, ffmpeg, pandas? | Decides D-03 to D-05 and the three visual bonuses. | Riantama | Assumed 2026-11-28: common libraries are allowed outside `src/models/`, but no scikit-learn estimator that learns a predictor goes into a Kaggle pipeline. List in `CONSTRAINT.md` section 6. |
| Q-05 | Is the release tag `v1.0` or `v2.0`? "X is the milestone number." | Decides X-01. | Mishael | Answered 2026-11-28: `v2.0`. |
| Q-06 | Does "model must be saved and loaded" apply to every model or only Linear Regression? | Decides B-02, L-03, T-04, V-02, KN-02, G-04. | Tiara | Assumed 2026-11-28: every from-scratch model. |
| Q-07 | Is one final notebook expected, or one per task? | Decides N-01. | Riantama | Answered 2026-11-28: two notebooks, `src/notebook_classification.ipynb` and `src/notebook_regression.ipynb`. |
| Q-08 | May a group implement both Logistic Regression and KNN and use KNN on Kaggle? | Decides whether KNN can be a Kaggle model. | Riantama | Answered 2026-11-28: KNN is in the spec's allowed bonus list and in the references, and Q-10 puts every reference algorithm in scope. KNN is built (KN-01). |
| Q-09 | The Kaggle team name format is `[GXX]-[Nama Kelompok]`. Are the brackets literal (`[G06]-[NamaTim]`) or placeholders (`G06-NamaTim`)? | The leaderboard bonus identifies groups by name. | Riantama | Answered 2026-11-28: `G06 - NamaTim`. |
| Q-10 | May SVM from scratch be used? It is in the references but not in the bonus paragraph. | Decides V-01, V-02, and K-04. | Riantama | Answered 2026-11-28 by an assistant in a private chat: SVM is expected ("malah harus"). The team extends the answer to every algorithm a reference explains. |
