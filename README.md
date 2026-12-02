# IF3070_G06_NamaTim

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027 (Supervised Learning), group G06 NamaTim.

## Description

The assignment asks each group to implement supervised learning algorithms from scratch, compare them with scikit-learn, and submit predictions to two Kaggle competitions:

| Task | Competition | Target | Metric |
| --- | --- | --- | --- |
| Classification | [Tugas Besar 2 IF3070: Klasifikasi Phishing](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027) | Probability that a URL is phishing | ROC AUC |
| Regression | [Tugas Besar 2 IF3070: Prediksi Bola](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027) | Overall rating of a football player | RMSE |

The from-scratch models use NumPy only and live in `src/models/`:

| Model | File |
| --- | --- |
| Decision Tree Learning (C4.5) | `src/models/decision_tree.py` |
| Logistic Regression with L1, L2, and Elastic Net | `src/models/logistic_regression.py` |
| Naive Bayes | `src/models/naive_bayes.py` |
| SVM with linear, polynomial, and RBF kernels | `src/models/svm.py` |
| KNN | `src/models/knn.py` |
| Linear Regression with batch and mini-batch gradient descent, L2, and L1 | `src/models/linear_regression.py` |

Every model can be saved and loaded. scikit-learn is used only outside `src/models/`, for the comparison models, preprocessing, and metrics.

> **Will be updated after N-01** (akan diperbarui setelah N-01): the list above follows the plan in `docs/ARCHITECTURE.md`. The decision tree, logistic regression, and Naive Bayes files are still being ported, and the final Kaggle results are added once the two final notebooks are complete.

## Repository Structure

```text
src/models/                        from-scratch models (NumPy only)
src/kaggle/                        Kaggle pipeline, validation, and Kaggle models
src/experiments/                   working notebooks
src/notebook_classification.ipynb  final classification notebook
src/notebook_regression.ipynb      final regression notebook
tests/                             pytest sanity tests
output/                            figures, saved models, submissions, and experiment logs
docs/                              project documents and the report (PDF)
data/                              Kaggle data, git-ignored (see Setup)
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
python -m pytest
```

Open `src/notebook_classification.ipynb` or `src/notebook_regression.ipynb` in Jupyter and run "Restart and run all". Each notebook writes its figures to `output/classification/` or `output/regression/`, its saved models to `output/models/`, and its submission files to `output/submissions/`.

> **Will be updated after N-01** (akan diperbarui setelah N-01): the final run instructions, the submission files to use, and the check that a fresh run reproduces the submitted files.

## Task Division

| Name | NIM | Work |
| --- | --- | --- |
| Mishael Gilland | 18224005 | Decision Tree Learning (C4.5): core, null handling, overfitting control, save/load and scikit-learn comparison; bonus tree image with top-N; report DTL section; release and Edunex submission |
| Irghi Satya Priangga | 18224041 | Logistic Regression: core, L1, L2, Elastic Net, save/load and scikit-learn comparison; bonus log-loss contour and trajectory video; bonus optimization algorithm; report Logistic Regression section; Generative AI usage form and task division section |
| Levina Nathania Bunardi | 18224057 | Naive Bayes: core, save/load and scikit-learn comparison; bonus feature-class graph; bonus optimization algorithm; bonus cost-sensitive classification; report Naive Bayes and cost-sensitive sections; report assembly and PDF export |
| Tiara Kusuma Wardhani | 18224059 | Linear Regression: core, L2 and L1, normal equation comparator, save/load and comparison with three scikit-learn models with plots; bonus optimization algorithm; report Linear Regression section; `README.md` and `output/` curation |
| Riantama Putra | 18224061 | Repository scaffold and shared save/load; EDA, cleaning, transformation, feature selection, PCA, validation harness; Kaggle classification and regression, submissions, reproducibility; final notebook assembly; SVM and KNN with scikit-learn comparisons; report sections on the problem, preprocessing, Kaggle, SVM, and KNN |
