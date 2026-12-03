# PRD — Tugas Besar 2 IF3070: Supervised Learning

> **Status** Draft v1 · **Owner** Riantama Putra (18224061) · **Team** G06 NamaTim · **Last updated** 2026-11-28
>
> **Source** `docs/Spesifikasi Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026-2027.md` (spec v1.0, 12/11/2026). If this PRD and the spec disagree, the spec wins and this file gets fixed.

## 1. Problem Statement

The course assignment asks each group to design, implement from scratch, experiment with, and analyze supervised learning algorithms on an industry-style case study. There are two tasks, each run as a Kaggle competition:

- **Classification** — <https://www.kaggle.com/competitions/t2-if3070-c-2026-2027/>
- **Regression** — <https://www.kaggle.com/competitions/t2-if3070-r-2026-2027/>

The competitions opened on 2026-11-16 and settle Q-01. Classification is binary phishing URL detection: 81 numeric features, scored by ROC AUC on predicted probabilities. Regression predicts a football player's overall rating (47–91) from 48 features, scored by RMSE. The spec's "Deskripsi Dataset" section (lodging cancellations) and the overbooking wording in the cost-sensitive bonus are outdated. `KAGGLE.md` holds the full competition context, data dictionary, and findings from the files.

The work is graded on mandatory items plus up to 20 bonus points. Five people share it, so the scope, ownership, and rules have to be explicit to avoid duplicated or missing work.

## 2. Goals

| Goal | Metric | Target |
| --- | --- | --- |
| Complete every mandatory item | Functional requirements FR-01 to FR-20 verified | 20 of 20 |
| Complete every bonus item | Bonus points earned | 20 of 20 (the cap) |
| Rank high on Kaggle | Leaderboard score `0.7 * AUC_norm + 0.3 * RMSE_norm` (`KAGGLE.md` section 3) | Rank 1–3 (5 points) |
| Stay reproducible | Rerunning the notebook on a fresh kernel recreates the submitted Kaggle files | Identical files |
| Submit on time | Release link submitted on Edunex | Internal target Wed 2 Dec 2026, hard deadline Thu 3 Dec 2026 22.22 WIB |
| Split work fairly | Effort points per member (`TEAM.md`) | Four members equal, Riantama highest |

## 3. Target Users

- **Assistants (graders)** — Run the notebook, read the report, check Kaggle reproducibility, and hold the demo.
- **Lecturers** — Own the course outcomes the assignment measures.
- **Team G06 NamaTim** — Five students who build and document the work (`TEAM.md`).
- **Coding agent** — Claude Code, working under `CLAUDE.md`, `WORKFLOW.md`, and `CONSTRAINT.md`.

## 4. User Stories

- As an assistant, I want to rerun the notebook from top to bottom so that I can confirm the Kaggle score is reproducible.
  - **Acceptance criteria** — On a fresh kernel with the Kaggle data in `data/`, the notebook finishes without errors and writes submission files identical to the ones submitted.
- As an assistant, I want each from-scratch algorithm compared with its scikit-learn counterpart so that I can judge its correctness.
  - **Acceptance criteria** — The notebook and the report show both results side by side with suitable metrics and at least one visualization per algorithm.
- As an assistant, I want a report that explains each implementation and each preprocessing decision so that I can grade the team's understanding.
  - **Acceptance criteria** — `docs/` holds one PDF with all seven components listed in FR-16.
- As a team member, I want to own one algorithm package with clear completion criteria so that I can work without waiting on others.
  - **Acceptance criteria** — Every task in `TODO.md` has one owner, a due date, and completion criteria in `ARCHITECTURE.md`. Model tasks do not depend on the Kaggle dataset.
- As the Kaggle owner, I want every from-scratch model to follow one interface so that I can swap models in the pipeline without rewriting it.
  - **Acceptance criteria** — Every model implements the contract in `ARCHITECTURE.md` and passes its sanity tests.

## 5. Functional Requirements

### Data pipeline

- **FR-01** Data cleaning handles missing values, duplicates, and invalid values. Rows are removed from training data only, so every test row still gets a prediction. Each step has a stated reason.
- **FR-02** Data transformation covers categorical encoding, normalization or standardization of numeric features, and class-imbalance handling.
- **FR-03** Feature selection identifies the features relevant to the target. Selection that looks at the target is fitted inside each cross-validation training fold.
- **FR-04** Dimensionality reduction (PCA or similar) is implemented and evaluated. It stays in the final pipeline only if it helps, with the reason recorded.
- **FR-05** Models are validated with a train-test split or k-fold cross-validation.
- **FR-06** Preprocessing is fitted on training data only. Training and test data are never combined.

### Models

- **FR-07** Decision Tree Learning from scratch using **C4.5**. It handles numeric features, categorical features, and null values, following lectures [10] to [13]: gain ratio, threshold splits for numeric attributes, fractional handling of missing values, and post-pruning.
- **FR-08** Logistic Regression from scratch with L1, L2, and Elastic Net regularization, trained by maximum likelihood as in lecture [16].
- **FR-09** Naive Bayes from scratch, following lecture [5]: probabilities from counts with Laplace smoothing. A Gaussian likelihood for numeric features is cited.
- **FR-10** FR-07 to FR-09 are also built with scikit-learn and compared with the from-scratch versions. The tree comparison uses `DecisionTreeClassifier(criterion='entropy', ccp_alpha=...)`.
- **FR-11** Linear Regression from scratch for the regression task. Training uses batch or mini-batch gradient descent. It supports L2 and L1 regularization. Numeric features are standardized before training. The bias term is not regularized. The normal equation may be added as a comparator.
- **FR-12** Linear Regression is compared with scikit-learn `LinearRegression`, `Ridge`, and `Lasso` using at least MAE, RMSE, and R², with visualizations such as predicted versus actual and a residual plot.
- **FR-13** Every model can be saved to a file and loaded back.
- **FR-14** At least one Kaggle submission exists for each competition, and the notebook reproduces it. Each file has columns `id,target` with every test `id` exactly once. Classification `target` is a phishing probability, regression `target` is a rating (`KAGGLE.md` section 2).
- **FR-18** SVM from scratch: added 2026-11-28 (Q-10), dropped 2026-12-03 because the assistants answered that SVM is not an allowed Kaggle model (Q-16). The code and its notebook sections were removed.
- **FR-19** KNN from scratch, following lecture [4] and [21]: Euclidean, Manhattan, and Minkowski distance, majority and distance-weighted voting, `k` chosen on validation data. Added 2026-11-28.
- **FR-20** FR-18 and FR-19 are compared with scikit-learn `SVC` and `KNeighborsClassifier`, and both can be Kaggle classification models.

### Deliverables

- **FR-15** The repository contains `src/` (source code), `docs/` (report PDF), `output/` (run results), and `README.md` (short description, setup and run steps, task division).
- **FR-16** The report PDF contains a cover, the problem description, the discussion (implementation of each algorithm with source code, cleaning and preprocessing with reasons, comparison with libraries using metrics and visualizations), conclusions and suggestions, the task division, references, and the Generative AI usage form (page 19 of Panduan AI ITB).
- **FR-17** A GitHub release tagged `v2.0` exists before the deadline (Q-05). The repository is public. The member with the smallest NIM (Mishael, 18224005) submits the release link on Edunex.

### Bonus (20 points, all targeted)

| ID | Requirement | Points | Owner |
| --- | --- | --- | --- |
| FR-B1 | Kaggle leaderboard rank using one from-scratch model that the spec or its references explain (`CONSTRAINT.md` section 1, Q-10), with no ensemble. Leaderboard name equals the group name. | 1–5 | Riantama |
| FR-B2 | Image of the decision tree branches, with a parameter for the top-N branches shown. | 2 | Mishael |
| FR-B3 | Video of the log-loss contour lines and the (θ₀, θ₁) trajectory during training. | 2 | Irghi |
| FR-B4 | Graph image of the relationship between features and the class variable in Naive Bayes. | 2 | Levina |
| FR-B5 | An optimization algorithm not taught in class, explained and referenced, for up to three algorithms. No reference means no points. Methods shown in the lectures do not count (`CONSTRAINT.md` section 6, Q-02). | 6 (2 each) | Irghi, Levina, Tiara |
| FR-B6 | Cost-sensitive classification where a False Negative costs twice a False Positive (spec v1.2). The positive class is phishing (1), so a False Negative is a phishing site that gets through. A notebook section plus analysis in the report. | 3 | Levina |

The spec also lists "Plis baca lorenya" for 100 obrigado. It carries no points. Everyone reads the lore.

## 6. Non-Functional Requirements

- **Reproducibility** — Every source of randomness takes a fixed seed. A rerun produces the same submission files. Failing this voids the Kaggle bonus and sets the Kaggle Submission score to 0.
- **From-scratch purity** — From-scratch classes use math libraries only (NumPy and similar). scikit-learn appears outside them only, for comparisons, preprocessing, and metrics (Q-04).
- **Lecture alignment** — Implementations follow the lecture slides first. Any method adapted from the internet is cited in a code comment and in the report references.
- **Integrity** — The rules in `CONSTRAINT.md` apply to every member and to the coding agent.
- **Traceability** — Commits follow the semantic commit style so each member's contribution is visible.

## 7. Scope

- **In scope** — FR-01 to FR-20, FR-B1 to FR-B6, the report, the README, and the release.
- **Out of scope** — ID3 and CART as extra trees (the spec asks for one DTL algorithm), any ensemble, neural networks, a web or CLI application, and deployment.
- **Open questions** — Tracked as Q-01 to Q-10 in `TODO.md`. All are settled as of 2026-11-28, by an answer or by a team assumption (`CONSTRAINT.md` section 6).
- **Changes**
  - 2026-11-13 — C4.5 chosen for DTL. Logistic Regression chosen over KNN. Riantama owns the data pipeline and both Kaggle competitions. Project documents are written in English.
  - 2026-11-16 — Kaggle competitions opened. Q-01 answered: binary phishing classification and player rating regression. `KAGGLE.md` added.
  - 2026-11-28 — An assistant said SVM from scratch is expected because it is in the references (Q-10). The scope now covers every algorithm in the reference list: SVM and KNN join Logistic Regression. Riantama owns both. Any algorithm a reference explains may be a Kaggle model, for classification and regression, except ensembles.
  - 2026-12-03 — The assistants answered (Q-16): the five from-scratch models of the spec (KNN, DTL, Logistic Regression, Naive Bayes, Linear Regression) are allowed, so SVM is not; an auxiliary model that corrects the residuals of the Linear Regression (HistGradientBoosting) and an auxiliary market-value estimator used to calibrate the rating are not allowed; a from-scratch logistic regression that estimates the probabilities of a missing position as features for the Linear Regression, without the rating target and with the rating from one predict call, is allowed. Round 7 replaced both Kaggle finals (KNN; the round 5b Linear Regression) and removed the SVM.
