---
version: alpha
name: Tugas Besar 2 IF3070 Figures
description: Shared visual rules for every figure, video, and table in the notebook and the report.
colors:
  scratch: "#2563EB"
  sklearn: "#F97316"
  reference: "#64748B"
  positive: "#DC2626"
  negative: "#16A34A"
  background: "#FFFFFF"
  text: "#1E293B"
typography:
  title:
    fontFamily: DejaVu Sans
    fontSize: 14pt
    fontWeight: 700
  axis-label:
    fontFamily: DejaVu Sans
    fontSize: 11pt
  tick:
    fontFamily: DejaVu Sans
    fontSize: 9pt
figure:
  single: 8x5 in
  wide: 12x5 in
  dpi: 150
components:
  comparison-bar:
    scratchColor: "{colors.scratch}"
    sklearnColor: "{colors.sklearn}"
  identity-line:
    color: "{colors.reference}"
    lineStyle: dashed
  confusion-matrix:
    colormap: Blues
---

## Overview

This project has no user interface. The visual rules cover plots, the tree image, the Naive Bayes graph, and the log-loss video, so five people produce figures that look like one report. The website schema is adapted: `rounded` and `spacing` are replaced by `figure`.

## Colors

- `{colors.scratch}` for every from-scratch model, in every figure.
- `{colors.sklearn}` for every scikit-learn model.
- `{colors.reference}` for reference lines such as the identity line and the zero-residual line.
- `{colors.positive}` and `{colors.negative}` for the two classes. Use them only for classes.
- `{colors.background}` for the figure background and `{colors.text}` for all text.

## Typography

Use the matplotlib default font, DejaVu Sans, with the `title`, `axis-label`, and `tick` sizes. Every figure has a title, labeled axes with units where they exist, and a legend when it shows more than one series.

## Layout

Use `figure.single` for one plot and `figure.wide` for two plots side by side, with the from-scratch model on the left and scikit-learn on the right. Save at `figure.dpi`.

Save files as `output/<task>/<algorithm>_<content>.<ext>`, where `<task>` is `classification` or `regression`. Example: `output/regression/linreg_residuals.png`.

## Naming for EDA and Multi-Model Files

> **Applied 2026-12-03 (X-04, N-01).** The final notebooks write the new names below (`savefig` and `to_csv` paths in the builders), and the files with the old names were removed from `output/`. New EDA figures of the final notebooks follow the same rule (`eda_<content>`), and the Kaggle model's figures use `kaggle_<content>` or the algorithm name (`svm_<content>`).

The rule above does not say what goes in `<algorithm>` when a file shows no single algorithm. Proposed values for that slot:

| Slot value | Use | Example |
| --- | --- | --- |
| `eda` | Data understanding, before any model | `eda_target_distribution.png` |
| `all` | Every model of the task in one figure or table | `all_roc_validation.png` |
| `<algo1>-<algo2>` | A few named algorithms, joined with a hyphen so the first underscore still ends the algorithm part | `svm-knn_sklearn_comparison.png` |
| `kaggle` | The Kaggle pipeline as a whole, such as the experiment search | `kaggle_search_trajectory.png` |

Mapping applied to the files that did not follow the rule (all written by Riantama's sections):

| Current file | Proposed file | Written by |
| --- | --- | --- |
| `output/classification/comparison_sklearn_auc.png` | `output/classification/all_sklearn_comparison_auc.png` | Classification notebook, Comparison with scikit-learn |
| `output/classification/models_roc_validation.png` | `output/classification/all_roc_validation.png` | Classification notebook, Model Evaluation |
| `output/classification/search_trajectory.png` | `output/classification/kaggle_search_trajectory.png` | Classification notebook, Improvements |
| `output/classification/eda_univariate_auc.png` | No change: follows the rule with `eda` | Classification notebook, Explore Data |
| `output/classification/svm_knn_sklearn_comparison.png` | `output/classification/svm-knn_sklearn_comparison.png` | Classification notebook, course SVM and KNN comparison |
| `output/classification/svm_knn_sklearn_comparison.csv` | `output/classification/svm-knn_sklearn_comparison.csv` | Same cell (also named in `TODO.md`, V-02) |
| `output/regression/eda_relations.png` | No change: follows the rule with `eda` | Regression notebook, Explore Data |
| `output/regression/target_distribution.png` | `output/regression/eda_target_distribution.png` | Regression notebook, Class Balance |
| `output/regression/search_trajectory.png` | `output/regression/kaggle_search_trajectory.png` | Regression notebook, Improvements |

Out of scope: `output/eda/`, `output/experiments/`, `output/models/`, and `output/submissions/` are working outputs of `src/kaggle/` scripts and the notebooks, read back by notebooks or named in `KAGGLE.md` and `TODO.md`, so they keep their names. If the report needs a figure from `output/eda/`, it is regenerated in a final notebook under `output/<task>/eda_<content>.png` instead of renaming the script output.

### Figures for the report

Every figure below is written by a final notebook, so a fresh run reproduces it (status after the 2026-12-03 freeze run).

| Report part (task) | Figure | Status |
| --- | --- | --- |
| Problem description (R-01) | `classification/eda_univariate_auc.png`, `eda_rate_per_bin.png`, `eda_mutual_information.png`, `eda_correlation_clusters.png`, `eda_pca_by_class.png`, `eda_missing_vs_target.png`, `eda_duplicates_overlap.png` | Exist |
| Problem description (R-01) | `regression/eda_target_distribution.png`, `eda_relations.png`, `eda_rating_per_bin.png`, `eda_correlation_ratio.png`, `eda_correlation_clusters.png`, `eda_pca_by_rating.png`, `eda_missing_vs_target.png`, `eda_potential_noise.png`, `eda_price_vs_rating.png`, `eda_duplicates_overlap.png` | Exist |
| Kaggle (R-01) | `classification/kaggle_search_trajectory.png`, `regression/kaggle_search_trajectory.png` | Exist |
| Kaggle (R-01) | `classification/all_roc_validation.png`, `classification/svm_error_analysis.png`, `classification/svm_learned_shapes.png`, `regression/kaggle_error_by_segment.png` | Exist |
| Comparison with libraries, classification summary (R-01 or R-06) | `classification/all_sklearn_comparison_auc.png` | Exists |
| DTL (R-02) | `classification/c45_sklearn_comparison.png` | Exists (T-04) |
| DTL bonus (R-02) | `classification/c45_tree_top5.png`, `classification/c45_tree_top15.png` | Exist (T-05) |
| Logistic Regression (R-03) | `classification/logreg_sklearn_comparison.png` | Exists (L-03) |
| Logistic Regression bonus (R-03) | `classification/logreg_loss_contour.mp4` | Exists (L-04) |
| Logistic Regression bonus (R-03) | `classification/logreg_optimizer_adam.png` | Exists (L-05) |
| Naive Bayes (R-04) | `classification/nb_sklearn_comparison.png` | Exists (B-02) |
| Naive Bayes bonus (R-04) | `classification/nb_graph.png`, `classification/nb_optimizer_lbfgs.png` | Exist (B-03, B-04) |
| Cost-sensitive (R-04) | `classification/svm-logreg-nb_cost_sensitive.png`, `classification/svm_cost_sensitive_confusion.png` | Exist (C-01) |
| Linear Regression (R-05) | `regression/linreg_comparison_sklearn.png`, `regression/linreg_pred_vs_actual_residuals.png` | Exist |
| Linear Regression (R-05) | `regression/linreg_training_loss.png`, `regression/linreg_batch_vs_minibatch_loss.png` | Exist |
| Linear Regression bonus (R-05) | `regression/linreg_optimizer_nesterov.png` | Exists |
| SVM and KNN (R-07) | `classification/svm-knn_sklearn_comparison.png`, `classification/svm_nca_weights.png` | Exist |

`classification/logreg_training_loss.png` belongs to the Kaggle Logistic Regression, not to the course version (L-01). To avoid a clash, the course version's figures could use `logreg_course_<content>`, as the saved models already do (`classification_knn_course.pkl`).

## Elevation & Depth

Not used. Figures are flat, with no shadows and no 3D effects.

## Shapes

In the tree image and the Naive Bayes graph, draw decision and feature nodes as rectangles and class or leaf nodes as ellipses.

## Components

- `comparison-bar` shows one metric for a from-scratch model next to its scikit-learn counterpart.
- `identity-line` marks perfect prediction in predicted-versus-actual plots and zero in residual plots.
- `confusion-matrix` uses one sequential colormap and prints the count in every cell.

## Do's and Don'ts

- **Do** — Keep one color per role across all figures, so blue always means from-scratch.
- **Do** — Report the same metric with the same number of decimals in a table and in its figure.
- **Don't** — Use red and green for anything except the two classes.
- **Don't** — Paste a screenshot of a notebook cell into the report. Save the figure to `output/` and insert that file.
