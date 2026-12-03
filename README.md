# IF3070_G06_NamaTim

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027 (Supervised Learning), group G06 NamaTim.

## Description

The assignment asks each group to implement supervised learning algorithms from scratch, compare them with scikit-learn, and submit predictions to two Kaggle competitions:

| Task | Competition | Target | Metric |
| --- | --- | --- | --- |
| Classification | [Tugas Besar 2 IF3070: Klasifikasi Phishing](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027) | Probability that a URL is phishing | ROC AUC |
| Regression | [Tugas Besar 2 IF3070: Prediksi Bola](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027) | Overall rating of a football player | RMSE |

The course versions of the algorithms use NumPy only and live in `src/models/`:

| Model | File | Bonus |
| --- | --- | --- |
| Decision Tree Learning (C4.5) | `src/models/decision_tree.py` | tree image with top-N branches, `src/viz/tree_plot.py` |
| Logistic Regression with L1, L2, and Elastic Net | `src/models/logistic_regression.py` | log-loss contour video, `src/viz/logloss_video.py`; Adam optimizer |
| Naive Bayes | `src/models/naive_bayes.py` | feature-class graph, `src/viz/nb_graph.py`; attribute-weighted Naive Bayes with L-BFGS, `src/models/weighted_naive_bayes.py` |
| Linear Regression with batch and mini-batch gradient descent, L2, and L1 | `src/models/linear_regression.py` | Nesterov acceleration |
| KNN with Euclidean, Manhattan, and Minkowski distances | `src/models/knn.py` | |

Every model can be saved and loaded (`src/models/base.py`). scikit-learn is used only outside `src/models/`, for the comparison models, preprocessing, and metrics. The cost-sensitive classification bonus is a section of the classification notebook.

The Kaggle pipeline lives in `src/kaggle/`. Following the assistants' answer of 2026-12-03 (`docs/CONSTRAINT.md`, Q-16), each submission comes from one from-scratch KNN, DTL, Logistic Regression, Naive Bayes, or Linear Regression, with no ensemble, no SVM, and no second model that corrects or calibrates the prediction:

| Task | Model | CV (repeated 5-fold x3) | Public leaderboard |
| --- | --- | --- | --- |
| Classification | `FinalKNN` (`src/kaggle/final_cls.py`): one KNN, k 91, votes weighted by (1 / (1 + d))^8, Manhattan distance on log / median-imputed / standardized features with NCA feature weights learned on the training rows | AUC 0.99037 | AUC 0.99110 |
| Regression | `FinalLinReg` (`src/kaggle/final_reg.py`): the round 5b Linear Regression (gradient descent, L1) on log money, interactions, and thermometer codes, with imputation regressions and a position classifier in the preprocessing, predicting the mean of the rounded rating inside the `potensi` support | RMSE 0.35770 | RMSE 0.35256 |

The experiment logs are in `output/experiments/classification_log.md` and `output/experiments/regression_log.md`.

## Repository Structure

```text
src/models/                          course versions of the algorithms (NumPy only)
src/viz/                             tree image, log-loss video, Naive Bayes graph
src/kaggle/                          Kaggle pipeline: preprocessing, validation, final models, experiment harnesses
src/build_notebook_classification.py builder of the final classification notebook
src/build_notebook_regression.py     builder of the final regression notebook
src/notebook_classification.ipynb    final classification notebook
src/notebook_regression.ipynb        final regression notebook
tests/                               pytest sanity tests
output/                              figures, saved models, submissions, and experiment logs
docs/                                project documents and the report (PDF)
data/                                Kaggle data, git-ignored (see Setup)
```

## Setup

1. Install Python 3.13.
2. Create a virtual environment and install the libraries:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate             # Windows
   source .venv/bin/activate          # Linux or macOS
   pip install -r requirements.txt
   ```

3. Download `train.csv`, `test.csv`, and `sample_submission.csv` from the Data tab of each competition and place them in `data/`:

   ```text
   data/
     t2-if3070-c-2026-2027/   train.csv, test.csv, sample_submission.csv
     t2-if3070-r-2026-2027/   train.csv, test.csv, sample_submission.csv
   ```

   `data/` is git-ignored, so the competition files are never shared (Kaggle rules).

## How to Run

Run the tests from the repository root:

```bash
pytest
```

Run each final notebook from a fresh kernel, in Jupyter with "Restart and run all", or from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace src/notebook_classification.ipynb
jupyter nbconvert --to notebook --execute --inplace src/notebook_regression.ipynb
```

Each notebook writes its figures to `output/classification/` or `output/regression/`, its saved models to `output/models/`, and its submission file to `output/submissions/` (`classification_final.csv`, `regression_final.csv`). The Kaggle Submission section compares the SHA-256 of the written file with the hash of the uploaded file in `output/submissions/submitted.json` and stops with an error if they differ, so a successful run proves that the notebook reproduces the submission. A full run takes about 30 minutes for the regression notebook and about 75 to 105 minutes for the classification notebook on a 22-core CPU, mostly in the course Logistic Regression, the score-test feature selection of the Logistic Regression map, and the live cross-validation of the final models.

The same two files can be written without the notebooks:

```bash
python -m src.kaggle.submit_final cls
python -m src.kaggle.submit_final reg
```

To change a notebook, edit its builder and regenerate it with `python src/build_notebook_classification.py` or `python src/build_notebook_regression.py`.

## Task Division

| Name | NIM | Work |
| --- | --- | --- |
| Mishael Gilland | 18224005 | Decision Tree Learning (C4.5): core, null handling, overfitting control, save/load and scikit-learn comparison; bonus tree image with top-N; report DTL section; release and Edunex submission |
| Irghi Satya Priangga | 18224041 | Logistic Regression: core, L1, L2, Elastic Net, save/load and scikit-learn comparison; bonus log-loss contour and trajectory video; bonus optimization algorithm; report Logistic Regression section; Generative AI usage form and task division section |
| Levina Nathania Bunardi | 18224057 | Naive Bayes: core, save/load and scikit-learn comparison; bonus feature-class graph; bonus optimization algorithm; bonus cost-sensitive classification; report Naive Bayes and cost-sensitive sections; report assembly and PDF export |
| Tiara Kusuma Wardhani | 18224059 | Linear Regression: core, L2 and L1, normal equation comparator, save/load and comparison with three scikit-learn models with plots; bonus optimization algorithm; report Linear Regression section; `README.md` and `output/` curation |
| Riantama Putra | 18224061 | Repository scaffold and shared save/load; EDA, cleaning, transformation, feature selection, PCA, validation harness; Kaggle classification and regression, submissions, reproducibility; final notebook assembly; KNN with scikit-learn comparison (an SVM was built and then dropped after the assistants' answer); report sections on the problem, preprocessing, Kaggle, and KNN |
