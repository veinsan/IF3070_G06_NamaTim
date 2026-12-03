"""Builder for kaggle_classification.ipynb. Run: python src/experiments/build_kaggle_classification.py"""
from pathlib import Path

from nbtools import HR, TEAM, TOC, code, library_cells, log_cell, md, section, settings_code, write_notebook

RESULTS = Path(__file__).resolve().parents[2] / "output" / "experiments" / "classification_results.jsonl"

OUT = Path(__file__).parent / "kaggle_classification.ipynb"
cells = []

# ---------------------------------------------------------------------------
# Banner + TOC
# ---------------------------------------------------------------------------
cells.append(md(
    f"{HR}\n\n"
    "# Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial: Phishing Classification\n\n"
    "*Kaggle classification track (t2-if3070-c-2026-2027). Every model that produces a submission is implemented "
    "from scratch with NumPy.*"
))
cells.append(md(TEAM))
cells.append(md(TOC + "12. [**Domain similarity experiments**](#12)\n"))

# ---------------------------------------------------------------------------
# 1 Introduction
# ---------------------------------------------------------------------------
cells.append(section("Introduction", "1"))
cells.append(md("This section frames the problem, the metric, the data, and the approach."))
cells.append(md(
    "## Overview\n\n"
    "Phishing sites imitate legitimate pages to steal credentials and payment data. A detector that scores a URL "
    "from its structure, page content, and external signals can warn users before they enter anything. The "
    "competition stresses that predictions must stay useful on URL patterns that differ from the training examples."
))
cells.append(md(
    "## Aim\n\n"
    "Build one from-scratch classifier that outputs the probability that a URL is phishing, choose its settings "
    "with local cross-validation only, and write two reproducible Kaggle submissions from two different "
    "configurations."
))
cells.append(md(
    "## Metric\n\n"
    "**ROC AUC** is the probability that a randomly chosen phishing URL receives a higher score than a randomly "
    "chosen legitimate URL. It depends only on the ranking of the scores, so the submission contains probabilities "
    "and not hard labels.\n\n"
    "$$\\text{AUC} = P\\left(s(x^{+}) > s(x^{-})\\right) = \\frac{\\sum_{i \\in P}\\text{rank}_i - |P|(|P|+1)/2}{|P|\\,|N|}$$\n\n"
    "The leaderboard bonus uses $\\text{AUC}_{norm} = \\text{clip}((\\text{AUC} - 0.5) / 0.5, 0, 1)$ with weight 70%."
))
cells.append(md(
    "## Dataset\n\n"
    "Data comes from the Kaggle competition *Tugas Besar 2 IF3070: Klasifikasi Phishing* at "
    "https://www.kaggle.com/competitions/t2-if3070-c-2026-2027.\n\n"
    "The training set has 8,021 URLs (4,027 phishing, 3,994 legitimate) and the test set has 3,409 URLs. All 81 "
    "features are numeric, in four groups.\n\n"
    "**Attributes**\n\n"
    "1. URL structure: lengths, character counts (`jumlah_titik`, `jumlah_garis_miring`, ...), IP host, port, TLD flags\n"
    "2. Domain and text: word-length statistics, brand names, phishing keywords, suspicious TLD\n"
    "3. Page content: hyperlink counts and ratios, external CSS, login form, iframes, popups, safe anchors\n"
    "4. External signals: WHOIS, domain age (`usia_domain`), registration length, web traffic, DNS, Google index, PageRank\n\n"
    "**Target**\n\n"
    "`target`: 1 phishing, 0 legitimate"
))
cells.append(md(
    "## Approach\n\n"
    "Five from-scratch classifiers are compared: KNN, C4.5, Logistic Regression (L1, L2, Elastic Net), Naive Bayes, "
    "and SVM. The submissions come from one SVM with one combined kernel: a linear kernel on the Logistic Regression "
    "feature map described next, plus an RBF kernel on the raw (log, imputed, standardized) features whose feature "
    "weights are learned with NCA on the training rows, plus (submission 1) a short-range RBF kernel on the feature "
    "map itself. The linear block carries the smooth per-feature shapes, and "
    "the short-range RBF block corrects the score where close rows share a label more often than the per-feature "
    "model predicts. Logistic Regression wins clearly among the per-feature models once each feature is given a "
    "flexible, smooth shape. Each numeric feature with "
    "more than 10 distinct values is expanded into a thermometer code over 32 training quantiles, and with L2 this acts "
    "as a smoothness prior on the per-feature effect. The whole thermometer block is copied once more for rows with "
    "`indeks_google = 1`, so indexed and unindexed domains get their own shape per feature. 30 pairwise interactions "
    "ranked by a score test on the training rows are added with a penalty eight times stronger than on the other "
    "weights, and a second score-test stage adds 150 varying-coefficient products (a thermometer bit of one feature "
    "times another standardized feature, so the slope of the second feature changes above a cut of the first). Missing "
    "values are filled with one regression per missingness pattern instead of the median. The second submission is "
    "the same SVM with an isotropic RBF block (no learned feature weights).\n\n"
    "```\n"
    "raw features (81)\n"
    "    |\n"
    "    +-- sentinel -1 -> NaN, NaN indicators, log1p (skewed), z-score                  [raw part]\n"
    "    +-- impute: one least-squares model per NaN pattern                               [missing values]\n"
    "    +-- thermometer code x > q_i over 32 train quantiles (> 10 distinct values)       [shape part]\n"
    "    +-- indeks_google x thermometer block                                             [index-specific shapes]\n"
    "    +-- 30 products ranked by a score test, 8x L2 (column scale 0.35)                 [interaction part]\n"
    "    +-- 200 (thermometer bit) x (feature) products, second score-test stage, 8x L2    [varying slopes]\n"
    "         |                                            = feature map phi(x), 1,437 columns\n"
    "    raw part z (81 log / imputed / z-scored columns), NCA feature weights theta       [RBF space]\n"
    "         |\n"
    "    SVM (SMO), kernel phi(x).phi(x') + 300 exp(-sum_d theta_d (z_d - z'_d)^2) + 100 exp(-0.004 ||phi(x) - phi(x')||^2)\n"
    "               + 300 exp(-sum_d sqrt(theta_d) |z_d - z'_d|), C = 0.01 -> Platt -> P(phishing)\n"
    "```\n\n"
    "Decisions come from repeated stratified 5-fold cross-validation (3 repeats, seeds 0 to 2) with every "
    "preprocessing statistic fitted inside the training fold. The full experiment log is in "
    "`output/experiments/classification_log.md`."
))

# ---------------------------------------------------------------------------
# 2 Initialization
# ---------------------------------------------------------------------------
cells.append(section("Initialization", "2"))
cells.append(md("This section prepares the environment, the settings, and the data files."))
cells.append(md(
    "## Environment Setup\n\n"
    "The notebook runs on CPU in a few minutes. The install line is commented by default, and `requirements.txt` "
    "at the repository root lists the same libraries."
))
cells.append(code("# %pip install -q numpy pandas matplotlib scikit-learn"))
cells.append(md(
    "## Import Libraries\n\n"
    "Every library import of the notebook is kept in this cell. The from-scratch code follows in the next "
    "subsection, so nothing is imported from the repository."
))
cells.append(code(
    "import hashlib\n"
    "import json\n"
    "import os\n"
    "import random\n"
    "import sys\n"
    "from pathlib import Path\n"
    "\n"
    "import matplotlib.pyplot as plt\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve\n"
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.naive_bayes import CategoricalNB, GaussianNB\n"
    "from sklearn.neighbors import KNeighborsClassifier\n"
    "from sklearn.svm import SVC as SkSVC\n"
    "from sklearn.tree import DecisionTreeClassifier"
))
cells += library_cells([("eda", ["ks_stat"]), ("exp_cls", ["TREE_PREP", "NB_BIN_PREP", "drop_conflicts"])])
cells.append(md(
    "## Settings\n\n"
    "Paths and shared constants are kept in this class. On Kaggle the data comes from `/kaggle/input/<slug>` and the "
    "submissions go to `/kaggle/working`; in the repository the data comes from `data/<slug>` and the submissions go "
    "to `output/submissions/`."
))
cells.append(code(settings_code("t2-if3070-c-2026-2027", "classification", "classification_results.jsonl")))
cells.append(md("## Seed Everything\n\nA fixed seed keeps the results reproducible."))
cells.append(code(
    "def seed_everything(seed: int):\n"
    "    random.seed(seed)\n"
    "    os.environ['PYTHONHASHSEED'] = str(seed)\n"
    "    np.random.seed(seed)\n"
    "\n"
    "seed_everything(CFG.SEED)"
))
cells.append(md(
    "## Load Dataset\n\n"
    "The competition files are read here. The `id` column stays as text because some values resemble numbers."
))
cells.append(code(
    "train_df = pd.read_csv(CFG.DATA_DIR / 'train.csv', dtype={'id': str})\n"
    "test_df  = pd.read_csv(CFG.DATA_DIR / 'test.csv', dtype={'id': str})\n"
    "sample_df = pd.read_csv(CFG.DATA_DIR / 'sample_submission.csv', dtype={'id': str})\n"
    "FEATURES = [c for c in train_df.columns if c not in ('id', 'target')]\n"
    "\n"
    "print(f'Train: {train_df.shape}  Test: {test_df.shape}  Features: {len(FEATURES)}')"
))

# ---------------------------------------------------------------------------
# 3 Data Understanding
# ---------------------------------------------------------------------------
cells.append(section("Data Understanding (Optional)", "3"))
cells.append(md("Data understanding builds the knowledge that later preparation decisions rest on."))
cells.append(md(
    "## Describe Data\n\n"
    "This part covers the size, the attribute types, and the value ranges. Binary columns are separated from counts "
    "and ratios because they need different handling."
))
cells.append(code(
    "binary = [c for c in FEATURES if set(train_df[c].dropna().unique()) <= {0, 1}]\n"
    "numeric = [c for c in FEATURES if c not in binary]\n"
    "print(f'binary 0/1 columns: {len(binary)}, other numeric columns: {len(numeric)}')\n"
    "print('dtypes:', train_df[FEATURES].dtypes.value_counts().to_dict())\n"
    "train_df[numeric].describe().T[['mean', 'std', 'min', '50%', 'max']].round(3).head(20)"
))
cells.append(md(
    "#### Insights\n\n"
    "> All 81 features are numeric, so no categorical encoding is required. 31 columns are binary flags and the rest "
    "are counts, lengths, and ratios with very different scales, for example `panjang_url` up to 1,659 and "
    "`lalu_lintas_web` up to about 10.8 million."
))
cells.append(md(
    "## Explore Data\n\n"
    "This part covers the class distribution and the univariate strength of each feature, measured by its AUC on "
    "the training set. An AUC far from 0.5 in either direction means a useful feature."
))
cells.append(code(
    "y_all = train_df['target'].values\n"
    "print(train_df['target'].value_counts().rename({1: 'phishing', 0: 'legitimate'}).to_dict())\n"
    "\n"
    "uni = pd.DataFrame({'feature': FEATURES,\n"
    "                    'auc': [_auc(y_all, train_df[c].fillna(train_df[c].median()).values) for c in FEATURES]})\n"
    "uni['strength'] = (uni['auc'] - 0.5).abs()\n"
    "uni = uni.sort_values('strength', ascending=False).reset_index(drop=True)\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "top = uni.head(15)[::-1]\n"
    "axes[0].barh(top['feature'], top['auc'], color=[CFG.POSITIVE if a > 0.5 else CFG.NEGATIVE for a in top['auc']])\n"
    "axes[0].axvline(0.5, color=CFG.REFERENCE, ls='--')\n"
    "axes[0].set_title('Univariate AUC, top 15'); axes[0].set_xlabel('AUC (red: higher means phishing)')\n"
    "for cls, col, lab in [(0, CFG.NEGATIVE, 'legitimate'), (1, CFG.POSITIVE, 'phishing')]:\n"
    "    axes[1].hist(np.log1p(train_df.loc[y_all == cls, 'jumlah_hyperlink'].dropna()), bins=40, alpha=.55, color=col, label=lab, density=True)\n"
    "axes[1].set_title('log1p(jumlah_hyperlink) by class'); axes[1].set_xlabel('log1p(count)'); axes[1].legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_univariate_auc.png'); plt.show()"
))
cells.append(md(
    "#### Insights\n\n"
    "> The classes are balanced (50.2% phishing). `indeks_google` alone reaches AUC 0.856, and page-content counts "
    "such as `jumlah_hyperlink` are strong in the inverted direction: legitimate pages link to many more pages.\n\n"
    "> Several effects are not linear in the raw value, as the bimodal hyperlink histogram shows. This is the first "
    "hint that a linear model needs flexible per-feature shapes."
))
cells.append(md(
    "## Verify Data Quality\n\n"
    "This part covers completeness, sentinel values, duplicates, and the difference between the train and test "
    "distributions. The test features are only inspected here, and nothing is fitted on them."
))
cells.append(code(
    "quality = pd.DataFrame({\n"
    "    'nan_train': train_df[FEATURES].isna().sum(),\n"
    "    'nan_test': test_df[FEATURES].isna().sum(),\n"
    "    'minus1_train': (train_df[FEATURES] == -1).sum(),\n"
    "    'ks_train_vs_test': [ks_stat(train_df[c].values.astype(float), test_df[c].values.astype(float)) for c in FEATURES],\n"
    "})\n"
    "nan_rate = pd.DataFrame({c: train_df.groupby('target')[c].apply(lambda s: s.isna().mean()) for c in FEATURES}).T\n"
    "quality[['nan_rate_legit', 'nan_rate_phish']] = nan_rate.values\n"
    "print('exact duplicate feature rows:', train_df[FEATURES].duplicated().sum())\n"
    "print('max KS shift:', quality['ks_train_vs_test'].max().round(4))\n"
    "quality[(quality.nan_train > 0) | (quality.minus1_train > 0)].round(3)"
))
cells.append(md(
    "#### Insights\n\n"
    "> Eight columns contain NaN (3 to 12% of rows), and the NaN rate is almost the same in both classes, so "
    "missingness itself carries little signal. `usia_domain` uses -1 for unavailable values in 1,211 rows and "
    "`durasi_registrasi_domain` in 31 rows. These are missing values, not real ages.\n\n"
    "> There are no duplicate rows and the train/test shift is small (maximum KS statistic 0.026), so local "
    "cross-validation should transfer to the leaderboard."
))

# ---------------------------------------------------------------------------
# 4 Split
# ---------------------------------------------------------------------------
cells.append(section("Training and Validation Split", "4"))
cells.append(md(
    "The split comes before data preparation so that validation data stays unseen. Only `train.csv` is split, and "
    "`test.csv` serves the Kaggle submission alone. A stratified 80/20 split is used for the walkthrough and the "
    "library comparison. Model selection itself uses repeated stratified 5-fold cross-validation (section 7), "
    "because one 20% split has an AUC noise of about 0.002, which is larger than most of the differences being judged."
))
cells.append(code(
    "train_set, val_set = train_test_split(train_df, test_size=0.2, stratify=train_df['target'], random_state=CFG.SEED)\n"
    "X_tr, y_tr = train_set.drop(columns='target'), train_set['target'].values\n"
    "X_va, y_va = val_set.drop(columns='target'), val_set['target'].values\n"
    "print(f'train {X_tr.shape} positive rate {y_tr.mean():.3f} | val {X_va.shape} positive rate {y_va.mean():.3f}')"
))

# ---------------------------------------------------------------------------
# 5 Data Preparation
# ---------------------------------------------------------------------------
cells.append(section("Data Preparation", "5"))
cells.append(md(
    "Each process below applies where the data calls for it, and the Insights block under it records the reason "
    "for the decision. The cross-validation numbers quoted come from the experiment log, loaded below."
))
cells.append(md(
    "Preparation steps may use `sklearn`. Every statistic comes from the training split only, then transforms the "
    "other sets. The steps are implemented in `ClsPrep` (`src/kaggle/prep.py`), and each one is shown here on its own."
))
cells.append(log_cell(RESULTS))
cells.append(md(
    "## Select Data\n\n"
    "Selection decides which records and attributes stay. The `id` column is dropped, since it carries no signal "
    "(AUC of the id as a hex number is 0.500). A univariate filter that keeps the strongest columns was tested inside "
    "every training fold."
))
cells.append(code(
    "id_auc = _auc(y_all, train_df['id'].apply(lambda s: int(s, 16)).values)\n"
    "print(f'AUC of id as a number: {id_auc:.4f}')\n"
    "cv_table(['lr_thermo32_pairs15_a3e-3', 'lr_T32P15_sel60', 'lr_T32P15_sel40'])"
))
cells.append(md(
    "#### Insights\n\n"
    "> All 81 features are kept. Keeping the top 60 changes nothing (within noise) and keeping the top 40 loses "
    "about 0.002 AUC. The L2 penalty already shrinks weak features, so a hard filter only throws away information."
))
cells.append(md("## Clean Data\n\nCleaning raises data quality to the level the chosen models need."))
cells.append(md(
    "### Missing Values\n\n"
    "The -1 sentinel in `usia_domain` and `durasi_registrasi_domain` is converted to NaN. Every column with NaN gets "
    "a 0/1 indicator. Several columns with NaN are well predicted by the complete ones (for example `panjang_url` from "
    "the other URL counts), so submission 1 fills a missing value with a least-squares regression fitted on the "
    "training rows that share the row's missingness pattern: every column observed in that pattern is a predictor "
    "(the pattern submodel of Mercaldo and Blume, Biostatistics 2020). Patterns with fewer than 200 complete training "
    "rows fall back to one regression on the complete columns, and imputed values are clipped to the training range. "
    "Submission 2 uses the training median. C4.5 and Naive Bayes keep NaN instead, since both handle it natively."
))
cells.append(code(
    "demo = ClsPrep(log=False, scale=False).fit(X_tr, y_tr)\n"
    "print('columns with NaN in train:', demo.nan_cols_)\n"
    "print('training medians:', demo.median_[demo.nan_cols_].round(3).to_dict())\n"
    "print('NaN left after transform (val):', int(np.isnan(demo.transform(X_va)).sum()))\n"
    "\n"
    "imp = ClsPrep(**CLS_POOL).fit(X_tr, y_tr)\n"
    "print('pattern models:', len(imp.imp_pat_), '| fallback models:', len(imp.imp_))\n"
    "# recovery check: hide observed values in the validation split, impute them back, compare with the median\n"
    "for col in ['panjang_url', 'jumlah_garis_miring', 'usia_domain']:\n"
    "    rows = X_va[X_va[col].notna() & (X_va[col] != -1)]\n"
    "    hidden = rows.copy(); hidden[col] = np.nan\n"
    "    Xt0, Xb = imp._base(rows), imp._base(hidden)\n"
    "    for X_ in (Xt0, Xb):\n"
    "        X_[imp.log_cols_] = np.log1p(X_[imp.log_cols_].clip(lower=0))\n"
    "    t = Xt0[col].values\n"
    "    r2 = 1 - np.mean((imp._fill(Xb)[col].values - t) ** 2) / np.mean((t - imp.median_[col]) ** 2)\n"
    "    print(f'{col:20s} share of the median error removed by the imputation: {r2:.3f}')\n"
    "cv_table(['lr_log', 'lr_no_nanind', 'lr_sentinel_keep', 'r2_split_add_a3e-3', 'r3_imp_linear', 'r3_imp_pattern',\n"
    "          'r3_sc30_ps0.35', 'r3_sp3_imp'])"
))
cells.append(md(
    "#### Insights\n\n"
    "> Treating -1 as a real age costs 0.0007 AUC (significant in paired folds), so the sentinel is mapped to NaN. "
    "The indicators themselves are neutral, as the equal NaN rates in both classes predicted. They are kept because "
    "they cost nothing and protect against a different NaN pattern in the test set.\n\n"
    "> The imputed value recovers much of the hidden one where the median recovers none. In the additive model this "
    "is worth only about 0.0001 AUC, but with the pairwise products it adds 0.0002 (significant in paired folds): a "
    "product of a median-filled value with another column is a fake interaction, while an imputed value keeps the "
    "product close to its true value."
))
cells.append(md(
    "### Duplicates\n\n"
    "Exact duplicates are checked on the full feature vector. Near duplicates are checked on the URL-structure block "
    "only, where two rows can share the same URL shape but a different label."
))
cells.append(code(
    "print('exact duplicates in train:', int(train_df[FEATURES].duplicated().sum()))\n"
    "kept, _ = drop_conflicts(X_tr, y_tr)\n"
    "print('training rows in conflicting URL-block groups:', len(X_tr) - len(kept))\n"
    "cv_table(['lr_thermo32_pairs15_a3e-3', 'lr_T32P15_clean'])"
))
cells.append(md(
    "#### Insights\n\n"
    "> There are no exact duplicates. Only a handful of rows conflict on the URL block, and dropping them from the "
    "training folds does not change the CV score, so no rows are removed."
))
cells.append(md(
    "### Outliers\n\n"
    "Counts such as `jumlah_hyperlink` and `lalu_lintas_web` are heavily right-skewed. `log1p` is applied to the "
    "non-negative columns whose training skew exceeds 1, and winsorizing was tested as an alternative."
))
cells.append(code(
    "print('log1p columns:', len(ClsPrep().fit(X_tr).log_cols_))\n"
    "skew = X_tr[numeric].skew().sort_values(ascending=False).head(8).round(2)\n"
    "print(skew.to_dict())\n"
    "cv_table(['lr_raw_scaled', 'lr_log', 'lr_clip001', 'lr_logskew0.5'])"
))
cells.append(md(
    "#### Insights\n\n"
    "> `log1p` lifts plain Logistic Regression from 0.9794 to 0.9820 AUC because extreme counts no longer dominate "
    "the linear score. Winsorizing on top of it and a lower skew threshold are within noise. In the final model, the "
    "thermometer code makes the shape part insensitive to outliers anyway, since it only uses quantile ranks."
))
cells.append(md(
    "### Data Errors\n\n"
    "This part checks ratios and flags against their documented ranges."
))
cells.append(code(
    "ratio_cols = [c for c in FEATURES if c.startswith('rasio_')]\n"
    "pct_cols = ['tautan_dalam_tag', 'rasio_media_internal', 'rasio_media_eksternal', 'anchor_aman']\n"
    "print('ratios outside [0, 1]:', {c: int(((train_df[c] < 0) | (train_df[c] > 1)).sum()) for c in ratio_cols if c not in pct_cols})\n"
    "print('percentages outside [0, 100]:', {c: int(((train_df[c] < 0) | (train_df[c] > 100)).sum()) for c in pct_cols})\n"
    "print('negative values outside sentinel columns:', int((train_df[[c for c in FEATURES if c not in ('usia_domain', 'durasi_registrasi_domain')]] < 0).sum().sum()))\n"
    "print('laporan_statistik values:', sorted(train_df['laporan_statistik'].unique()))"
))
cells.append(md(
    "#### Insights\n\n"
    "> No negative value appears outside the two sentinel columns and the percentages are inside 0 to 100. "
    "`rasio_redirect_eksternal` has 143 values slightly above 1 (up to 2.0), a small jitter like rounding noise. "
    "These rows are kept unchanged: the thermometer code only uses quantile ranks, so the jitter cannot move a row by "
    "more than one bin. `laporan_statistik` takes values 0 to 3 although the dictionary calls it a flag, and it is "
    "treated as an ordinal count."
))
cells.append(md("## Construct Data\n\nConstruction derives attributes and transforms values for modeling."))
cells.append(md(
    "### Attribute Construction\n\n"
    "Three kinds of attributes are added. A thermometer code $[x > q_1], \\dots, [x > q_{31}]$ over 32 training "
    "quantiles lets the linear model learn a free, monotone or nonmonotone shape per feature. With L2 on these "
    "weights, a jump between neighbouring bins is penalized, which smooths the shape. Count columns with 11 to 32 "
    "distinct values get the code too (the quantile edges collapse to their levels). The thermometer block is then "
    "multiplied by `indeks_google`, a second copy that is active only for indexed domains, so the two groups can have "
    "different shapes. Both submissions also add 30 pairwise products, chosen by Rao's score test on the residuals of "
    "the model without them (the FAST ranking of Lou et al., KDD 2013), all inside the training data. A second stage "
    "scores every product of a thermometer bit $[x_a > q_i]$ with another standardized feature $z_b$ on the residuals "
    "of the model that already has the 30 pairs, and keeps the best ones: $[x_a > q_i] \\cdot z_b$ lets the slope of "
    "$b$ change above one cut of $a$, a varying-coefficient term (Hastie and Tibshirani, JRSS-B 1993)."
))
cells.append(code(
    "best = ClsPrep(**CLS_POOL).fit(X_tr, y_tr)\n"
    "Xt = best.transform(X_tr)\n"
    "names = pd.Series(best.names_)\n"
    "print('raw:', len(best.cols_) + len(best.nan_cols_), '| thermometer:', names.str.startswith('thr_').sum(),\n"
    "      '| index-specific copies:', names.str.startswith('indeks_google*').sum())\n"
    "print('score-test pairs (first 5):', best.pairs_[:5])\n"
    "print('bit x feature products:', len(best.pairs2_), '| first 5:', best.pairs2_[:5])\n"
    "cv_table(['lr_log', 'lr_bins10_a1e-3', 'lr_spl8_a1e-3', 'lr_thermo32_a3e-3', 'lr_thermo32_pairs15_a3e-3',\n"
    "          'r2_thp15_mu10', 'r2_split_thermo_a5e-3', 'r2_split_add_a3e-3', 'r2_spa_sc30',\n"
    "          'r3_sc30_seg', 'r3_sc30_stable', 'r3_sc30_ps0.5', 'r3_sc30_ps0.35', 'r3_sc60_ps0.35', 'r3_sp3_imp',\n"
    "          'r4_p2_nan10', 'r4_p2_thr2_30', 'r4_p2_thr30', 'r4_p2_thr60', 'r4_p2_thr100', 'r4_p2_thr150', 'r4_p2_thr200'])"
))
cells.append(md(
    "#### Insights\n\n"
    "> Per-feature shapes give the largest gain of the whole study: one-hot bins raise AUC from 0.9820 to 0.9870, "
    "and the thermometer code adds a further 0.0005 that is significant in paired folds. Giving the low-cardinality "
    "counts a shape adds 0.0006 (round 1 had dropped their bins when it moved from 10 to 32 bins). Generic pairs of "
    "the strongest features helped by 0.0005, but most of that turns out to be conditional on `indeks_google`: once "
    "indexed and unindexed domains get separate shapes, the additive model reaches 0.9890 and the 15 generic pairs add "
    "nothing. Score-test pairs on top move the mean by about 0.0003, but with the same penalty as the other weights "
    "the gain varies too much across folds. Restricting the candidates to one index group or ranking them by "
    "stability selection makes it worse. What works is a stronger penalty on the pair block only: the same 30 pairs "
    "with eight times the L2 give 0.9898, a stable gain over both round 2 submissions. More pairs (60, 100) add "
    "nothing.\n\n"
    "> Round 4 widened the pool instead of adding more products of raw features. Products of a NaN indicator with a "
    "feature are worse, and quadrant products of two thermometer bits (two tree-like splits) add only 0.00005. "
    "Products of a thermometer bit with a feature work and keep paying as the pool grows: +0.00011 AUC with 30 "
    "products, +0.00019 with 60, +0.00027 with 100, and +0.00034 with 150 over the round 3 model, each step more "
    "than two paired standard errors, while 200 products add nothing more. The gap grows slowly with the pool "
    "(0.0064 to 0.0069)."
))
cells.append(md(
    "### Feature Scaling\n\n"
    "The raw part is standardized with the training mean and standard deviation. Thermometer columns are already "
    "0/1, and products are formed from standardized values. The pair block and the bit x feature block are then "
    "multiplied by 0.35: a weight $w$ on $0.35x$ costs $\\alpha w^2$, which is a penalty $\\alpha / 0.35^2 \\approx "
    "8\\alpha$ on the product itself."
))
cells.append(code(
    "Xt = best.transform(X_tr)\n"
    "raw_part = Xt[:, :len(best.cols_)]\n"
    "print('raw part train mean (max |.|):', np.abs(raw_part.mean(0)).max().round(6), '| std range:', raw_part.std(0).min().round(3), raw_part.std(0).max().round(3))"
))
cells.append(md(
    "#### Insights\n\n"
    "> Standardization puts every raw column on the same scale, so one L2 penalty treats them fairly and gradient "
    "descent gets a well-conditioned problem with step size $1/L$ from the spectral norm. Rescaling the other blocks "
    "(index-specific copy, shared thermometer, raw slopes) the same way was within noise or worse, so only the pair "
    "block gets its own strength."
))
cells.append(md(
    "### Encoding\n\n"
    "There are no categorical columns, so no one-hot encoding of categories is needed. Numeric columns are encoded "
    "for the models that need it: Logistic Regression gets the thermometer code, and Naive Bayes gets the quantile "
    "bin index as a categorical value."
))
cells.append(code(
    "nb_prep = ClsPrep(**NB_BIN_PREP, bins=10).fit(X_tr)\n"
    "print('Naive Bayes encoding example (bin index of first 3 columns, 5 rows):')\n"
    "print(nb_prep.transform(X_va)[:5, :3])\n"
    "cv_table(['nb_gauss_raw', 'nb_gauss_log', 'nb_bins10'])"
))
cells.append(md(
    "#### Insights\n\n"
    "> Encoding is what makes Naive Bayes usable here. The Gaussian assumption fails on skewed counts (AUC 0.814), "
    "log helps (0.905), and discretizing into 10 quantile bins removes the distribution assumption altogether "
    "(0.948)."
))
cells.append(md(
    "### Dimensionality Reduction\n\n"
    "PCA is fitted on the training split and evaluated with the same model, both on the raw block and on the "
    "expanded matrix."
))
cells.append(code(
    "pca_prep = ClsPrep(pca=0.99).fit(X_tr)\n"
    "print('components for 99% variance:', pca_prep.pca_.n_components_, 'of', len(pca_prep.names_))\n"
    "cv_table(['lr_log', 'lr_pca0.99', 'lr_pca20', 'lr_bins10_a1e-3', 'lr_bins10_pca50'])"
))
cells.append(md(
    "#### Insights\n\n"
    "> PCA never helps. Twenty components lose 0.009 AUC and even 99% of the variance loses a little. PCA keeps "
    "directions of large variance, while AUC depends on a few directions that separate the classes, and the "
    "expanded 0/1 shape features lose their meaning when they are mixed. PCA is therefore not used."
))
cells.append(md("## Class Balance\n\nThis part covers the proportion of each class in the training data."))
cells.append(code(
    "print(pd.Series(y_tr).value_counts(normalize=True).rename({0: 'legitimate', 1: 'phishing'}).round(4).to_dict())"
))
cells.append(md(
    "#### Insights\n\n"
    "> The classes are balanced (50/50), and AUC does not depend on the class prior, so no resampling or class "
    "weighting is applied."
))
cells.append(md(
    "## Format Data\n\n"
    "Formatting produces the structure the models read: a dense float64 NumPy matrix with no NaN for Logistic "
    "Regression, and raw arrays with NaN for C4.5 and Naive Bayes."
))
cells.append(code(
    "Xv = best.transform(X_va)\n"
    "print('LR matrix:', Xt.shape, Xt.dtype, '| NaN:', int(np.isnan(Xt).sum()), '| val:', Xv.shape)"
))

# ---------------------------------------------------------------------------
# 6 Pipeline
# ---------------------------------------------------------------------------
cells.append(section("Preparation Pipeline", "6"))
cells.append(md(
    "The pipeline combines the preparation steps so they run in one consistent order. `ClsPrep.fit` learns every "
    "statistic from the rows it receives, and `transform` only applies them. One pipeline per model family is used."
))
cells.append(code(
    "PIPELINES = {\n"
    "    'lr': CLS_POOL,                         # also the linear block of the SVM kernel\n"
    "    'lr_median': dict(CLS_POOL, impute='median'),\n"
    "    'raw': dict(impute='pattern'),          # z space of the RBF block and of KNN\n"
    "    'c45': TREE_PREP,\n"
    "    'nb': dict(NB_BIN_PREP, bins=10),\n"
    "}\n"
    "\n"
    "def prepare(kind, X_fit, y_fit, *others):\n"
    "    prep = ClsPrep(**PIPELINES[kind]).fit(X_fit, y_fit)\n"
    "    return prep, [prep.transform(X_fit)] + [prep.transform(o) for o in others]\n"
    "\n"
    "for kind in PIPELINES:\n"
    "    p, (a, b) = prepare(kind, X_tr, y_tr, X_va)\n"
    "    print(f'{kind:12s} train {a.shape}  val {b.shape}  NaN kept: {bool(np.isnan(a).any())}')"
))

# ---------------------------------------------------------------------------
# 7 Modeling
# ---------------------------------------------------------------------------
cells.append(section("Modeling and Validation", "7"))
cells.append(md(
    "The target is `target` (1 phishing). The models here are implemented from scratch with NumPy (the "
    "From-Scratch Library cells of section 2). Each one is trained on the training split and scored on the "
    "validation split."
))
cells.append(md("## K-Nearest Neighbors\n\nThis part covers the nearest neighbor classifier and its validation."))
cells.append(md(
    "KNN follows lectures [4] and [21]: Euclidean distance on the log-transformed, imputed, standardized features, "
    "and distance-weighted voting, so `predict_proba` is the weighted vote share. KNN suffers from irrelevant "
    "features [21], so the second variant learns one weight per feature on the training rows with diagonal "
    "Neighbourhood Components Analysis (Goldberger et al., NIPS 2004): the weights maximize the leave-one-out "
    "accuracy of a soft nearest-neighbour rule. Ties in distance break by training-row order."
))
cells.append(code(
    "results = {}\n"
    "\n"
    "def record(name, p_va, model=None):\n"
    "    results[name] = dict(auc=roc_auc_score(y_va, p_va), acc=accuracy_score(y_va, p_va >= 0.5),\n"
    "                         f1=f1_score(y_va, p_va >= 0.5), proba=p_va)\n"
    "    print(f\"{name:44s} AUC {results[name]['auc']:.4f}  acc {results[name]['acc']:.4f}  F1 {results[name]['f1']:.4f}\")\n"
    "\n"
    "zprep, (Ztr, Zva) = prepare('raw', X_tr, y_tr, X_va)\n"
    "raw_cols = np.array(zprep.kinds_) == 'raw'   # the NaN indicators carry no signal (equal NaN rates per class)\n"
    "Ztr, Zva = Ztr[:, raw_cols], Zva[:, raw_cols]\n"
    "knn_models = {\n"
    "    'KNN k=15 (Euclidean, distance-weighted)': KNN(k=15),\n"
    "    'KNN k=15, NCA feature weights': KNN(k=15, learn='nca', nca_kw=dict(n_iter=60)),\n"
    "}\n"
    "for name, m in knn_models.items():\n"
    "    record(name, m.fit(Ztr, y_tr).predict_proba(Zva)[:, 1])\n"
    "w_nca = pd.Series(knn_models['KNN k=15, NCA feature weights'].w_, index=np.array(zprep.names_)[raw_cols])\n"
    "print('largest NCA feature weights:', w_nca.sort_values(ascending=False).head(6).round(2).to_dict())"
))
cells.append(md(
    "#### Insights\n\n"
    "> Plain KNN treats all 81 standardized features alike and stays far below the linear models (about 0.970 AUC on "
    "this split). The NCA weights lift it to about 0.981, because the distance then concentrates on the columns whose "
    "neighbourhoods share a label (for example hyphens, repeated characters, the copyright flag, domain age, and web "
    "traffic). KNN still stays below Logistic Regression; its real use here is the learned metric, which the SVM "
    "below reuses in its RBF block."
))
cells.append(md(
    "## Decision Tree Learning\n\n"
    "This part covers C4.5: gain ratio among attributes with at least average gain, binary thresholds for numeric "
    "attributes with the MDL correction, fractional cases for missing values, error-based pruning with confidence "
    "factor `cf`, and Laplace-corrected leaf probabilities."
))
cells.append(code(
    "_, (Ttr, Tva) = prepare('c45', X_tr, y_tr, X_va)\n"
    "for name, kw in [('C4.5 cf=0.25', {}), ('C4.5 unpruned', dict(pruning=False)), ('C4.5 cf=0.5 leaf=5', dict(cf=0.5, min_samples_leaf=5, min_samples_split=10))]:\n"
    "    tree = C45Tree(**kw).fit(Ttr, y_tr)\n"
    "    record(name, tree.predict_proba(Tva)[:, 1])\n"
    "    print(f'    nodes: {tree.n_nodes()}')"
))
cells.append(md(
    "#### Insights\n\n"
    "> Pruning shrinks the tree a lot at almost the same AUC. A single tree splits the score into a few hundred "
    "constant regions, so its ranking is coarse, and it stays about 0.02 AUC below Logistic Regression."
))
cells.append(md(
    "## Logistic Regression\n\n"
    "This part covers the model with L1, L2, and Elastic Net regularization. The loss is the mean log-loss plus "
    "$\\alpha\\left(\\rho\\lVert w\\rVert_1 + \\tfrac{1-\\rho}{2}\\lVert w\\rVert_2^2\\right)$ and the bias is never "
    "penalized. L1 is applied with the proximal soft-threshold step, and Nesterov momentum with adaptive restart "
    "speeds up batch gradient descent."
))
cells.append(code(
    "_, (Ltr, Lva) = prepare('lr', X_tr, y_tr, X_va)\n"
    "lr_models = {\n"
    "    'LR L2 (alpha 3e-3)': LogisticRegressionGD(penalty='l2', alpha=3e-3, n_iter=20000),\n"
    "    'LR L1 (alpha 3e-4)': LogisticRegressionGD(penalty='l1', alpha=3e-4, n_iter=20000),\n"
    "    'LR ElasticNet (alpha 3e-3, 5% L1)': LogisticRegressionGD(penalty='elasticnet', alpha=3e-3, l1_ratio=0.05, n_iter=20000),\n"
    "}\n"
    "for name, m in lr_models.items():\n"
    "    m.fit(Ltr, y_tr)\n"
    "    record(name, m.predict_proba(Lva)[:, 1])\n"
    "    print(f'    iterations {m.n_iter_}, zero weights {(m.coef_ == 0).sum()} of {m.coef_.size}')\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "for name, m in lr_models.items():\n"
    "    ax.plot(m.history_, label=name)\n"
    "ax.set_yscale('log'); ax.set_xlabel('iteration'); ax.set_ylabel('penalized log-loss')\n"
    "ax.set_title('Logistic Regression training objective'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'logreg_training_loss.png'); plt.show()"
))
cells.append(md(
    "#### Insights\n\n"
    "> All three penalties reach almost the same validation AUC (0.9888 to 0.9898). L1 sets 71% of the weights to "
    "exactly zero, which gives piecewise-constant shapes, the elastic net with 5% L1 sets 27% to zero, and L2 keeps "
    "every weight and gives smooth shapes. In repeated CV a large L1 share loses (0.98672 for an elastic net with half "
    "L1 against 0.98719 for L2 on 20 thermometer bins), but a 5% L1 share on the round 4 features matches L2 (0.99056 "
    "against 0.99053) with a smaller train-validation gap, so the first submission uses it and the second keeps L2."
))
cells.append(md(
    "## Naive Bayes\n\n"
    "This part covers Naive Bayes in log space. Gaussian likelihoods are used for numeric inputs and Laplace-smoothed "
    "categorical likelihoods for binned inputs. A missing value drops out of the product."
))
cells.append(code(
    "_, (Ntr, Nva) = prepare('nb', X_tr, y_tr, X_va)\n"
    "nb_cat = NaiveBayes(categorical_features=list(range(Ntr.shape[1]))).fit(Ntr, y_tr)\n"
    "record('NB categorical (10 bins)', nb_cat.predict_proba(Nva)[:, 1])\n"
    "gprep = ClsPrep(nan_ind=False, impute='none').fit(X_tr)\n"
    "nb_gauss = NaiveBayes().fit(gprep.transform(X_tr), y_tr)\n"
    "record('NB Gaussian (log1p)', nb_gauss.predict_proba(gprep.transform(X_va))[:, 1])"
))
cells.append(md(
    "#### Insights\n\n"
    "> Discretized Naive Bayes beats the Gaussian version but stays far below the other two models. The URL-length "
    "features are strongly correlated, and Naive Bayes counts their shared evidence several times, which pushes "
    "probabilities to the extremes and blurs the ranking."
))
cells.append(md(
    "## Support Vector Machine\n\n"
    "This part covers the soft-margin SVM of lectures [17] to [19]: maximize the margin $2/\\lVert w\\rVert$ with "
    "slack variables and penalty $C$, solved in the dual with a kernel. NumPy has no quadratic programming solver, "
    "so the dual is solved with SMO (Platt 1998) using the second-order working-set selection and update rules of "
    "LIBSVM (Fan, Chen, and Lin, JMLR 2005). `predict_proba` maps the decision value through a Platt sigmoid fitted "
    "on the training rows, which leaves the ranking and the AUC unchanged.\n\n"
    "The submitted kernel is one sum of four blocks, so the SVM stays one model with one kernel (as in multiple "
    "kernel learning):\n\n"
    "$$K(x, x') = \\phi(x)^\\top \\phi(x') + w \\exp\\Big(-\\sum_d \\theta_d (z_d - z'_d)^2\\Big) + v \\exp\\big(-\\eta \\lVert \\phi(x) - \\phi(x') \\rVert^2\\big) + u \\exp\\Big(-\\sum_d \\sqrt{\\theta_d}\\, |z_d - z'_d|\\Big)$$\n\n"
    "$\\phi$ is the Logistic Regression feature map of section 5 (thermometer shapes, index copy, pairs, bit x "
    "feature products), and $z$ is the raw space (log1p, imputation, z-score). The linear block gives the SVM the "
    "same smooth per-feature shapes as Logistic Regression. The RBF block adds a local correction: rows that are "
    "close in the raw space share the label more often than the per-feature model predicts (section 11). The feature "
    "weights $\\theta_d$ are learned on the training rows with diagonal NCA, rescaled to mean $\\gamma = 0.05$ (0.06 for the isotropic hedge), and "
    "$w = 300$ (200 for the isotropic hedge), $C = 0.01$ come from repeated CV. The third block ($v = 100$, "
    "$\\eta = 0.004$, submission 1 only) measures closeness in the feature map itself, that is in quantile ranks of "
    "the thermometer code, which is robust to the heavy tails of the raw counts. The fourth block ($u = 300$, "
    "submission 1 only) is a weighted Laplacian kernel (Chapelle, Haffner, and Vapnik 1999) on the same NCA metric: "
    "an L1 distance is less dominated by one large difference than the squared distance, and the two together rank "
    "better than either."
))
cells.append(code(
    "preps_s, blocks_nca, Str, (Sva,) = svc_matrices(FINAL['classification_1'], X_tr, y_tr, [X_va])\n"
    "lin_b, nca_b, pb_b, lap_b = blocks_nca\n"
    "iso_b = dict(RBF_ISO, cols=nca_b['cols']); iso_b.pop('sel')\n"
    "svm_models = {\n"
    "    'SVM linear kernel on the LR map, C=0.01': SVC(C=0.01, blocks=[lin_b], dtype=np.float32),\n"
    "    'SVM RBF kernel on z, C=10, gamma=0.003': SVC(C=10.0, blocks=[dict(kind='rbf', gamma=0.003, cols=nca_b['cols'])], dtype=np.float32),\n"
    "    'SVM linear + RBF kernel (isotropic)': SVC(C=0.01, blocks=[lin_b, iso_b], dtype=np.float32),\n"
    "    'SVM linear + RBF kernel, NCA weights': SVC(C=0.01, blocks=[lin_b, nca_b], dtype=np.float32),\n"
    "    'SVM submitted kernel (+ RBF on the map)': SVC(C=0.01, blocks=blocks_nca, dtype=np.float32),\n"
    "}\n"
    "for name, m in svm_models.items():\n"
    "    t0 = time.time(); m.fit(Str, y_tr)\n"
    "    record(name, m.predict_proba(Sva)[:, 1])\n"
    "    print(f'    support vectors {m.n_sv_} ({m.n_bound_} at C), SMO iterations {m.n_iter_}, {time.time() - t0:.1f} s')\n"
    "\n"
    "theta = pd.Series(svm_models['SVM submitted kernel (+ RBF on the map)'].blocks_[1]['theta'],\n"
    "                  index=np.array(preps_s['z'].names_)[np.array(preps_s['z'].kinds_) == 'raw'])\n"
    "fig, ax = plt.subplots(figsize=(10, 5))\n"
    "top = theta.sort_values(ascending=False).head(20)[::-1]\n"
    "ax.barh(top.index, top.values, color=CFG.SCRATCH); ax.axvline(0.06, color=CFG.REFERENCE, ls='--', label='isotropic gamma')\n"
    "ax.set_xlabel('learned feature weight theta_d'); ax.set_title('RBF block: NCA feature weights (training split)'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm_nca_weights.png'); plt.show()"
))
cells.append(md(
    "#### Insights\n\n"
    "> The linear kernel on the Logistic Regression map gives the same ranking as Logistic Regression: hinge loss and "
    "log-loss lead to almost the same weights on these features. A plain RBF kernel on the raw space is clearly "
    "weaker, because it weighs every feature equally and cannot form the sharp per-feature shapes. The sum of the "
    "two kernels is better than either, and learning the feature weights of the RBF block adds more: NCA "
    "concentrates the distance on the columns that decide which neighbours share a label."
))
cells.append(md("## Model Evaluation\n\nThis part compares the validation results of all models."))
cells.append(code(
    "table = pd.DataFrame({k: {m: v[m] for m in ('auc', 'acc', 'f1')} for k, v in results.items()}).T.sort_values('auc', ascending=False)\n"
    "display(table.round(4))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "for name in ['SVM submitted kernel (+ RBF on the map)', 'LR ElasticNet (alpha 3e-3, 5% L1)', 'KNN k=15, NCA feature weights',\n"
    "             'C4.5 cf=0.5 leaf=5', 'NB categorical (10 bins)']:\n"
    "    fpr, tpr, _ = roc_curve(y_va, results[name]['proba'])\n"
    "    ax.plot(fpr, tpr, label=f\"{name} (AUC {results[name]['auc']:.4f})\")\n"
    "ax.plot([0, 1], [0, 1], color=CFG.REFERENCE, ls='--')\n"
    "ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate'); ax.set_title('ROC on the validation split'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'models_roc_validation.png'); plt.show()"
))
cells.append(md(
    "#### Insights\n\n"
    "> Logistic Regression with smooth per-feature shapes ranks best on every metric, followed by C4.5 and then Naive "
    "Bayes. The same order holds in repeated cross-validation below."
))
cells.append(md(
    "## Improvements (Optional)\n\n"
    "This part covers the tuning that chose the submissions. The two submitted configurations are re-run here with "
    "repeated stratified 5-fold cross-validation (3 repeats, 15 folds), so their scores are reproduced live rather "
    "than copied. The full search history follows."
))
cells.append(code(
    "def fp_for(cfg):\n"
    "    def fp(dtr, ytr, dfs):\n"
    "        _, blocks, Xtr_, Xs = svc_matrices(cfg, dtr, ytr, dfs)\n"
    "        m = SVC(C=cfg['C'], blocks=blocks, dtype=np.float32).fit(Xtr_, ytr)\n"
    "        return [m.predict_proba(X_)[:, 1] for X_ in Xs]\n"
    "    return fp\n"
    "\n"
    "X_all = train_df.drop(columns='target')\n"
    "# the NCA kernel needs about 2 GB per worker: at most 6 folds run at the same time\n"
    "cv_live = {name: repeated_cv('cls', X_all, y_all, fp_for(FINAL[name]), n_jobs=min(6, os.cpu_count()))\n"
    "           for name in ('classification_1', 'classification_2')}\n"
    "display(pd.DataFrame(cv_live).T[['cv', 'std', 'rep_std', 'train', 'gap']].round(5))\n"
    "d, se = paired(cv_live['classification_2'], cv_live['classification_1'])\n"
    "print(f'paired difference (1 - 2): {d:+.5f} +/- {se:.5f} (2 SE)')\n"
    "for name in cv_live:\n"
    "    d, se = paired(dict(folds=LOG.loc['r4_pb_en', 'folds']), cv_live[name])\n"
    "    print(f'{name} vs round 4 submission 1 (Logistic Regression, same 15 folds): {d:+.5f} +/- {se:.5f} (2 SE)')"
))
cells.append(code(
    "hist = LOG[['hypothesis', 'cv', 'std', 'gap']].sort_values('cv', ascending=False)\n"
    "print(f'{len(hist)} logged experiments')\n"
    "hist.head(15).round(5)"
))
cells.append(code(
    "fig, ax = plt.subplots(figsize=(12, 5))\n"
    "order = LOG.reset_index()\n"
    "ax.plot(order.index, order['cv'], 'o', color=CFG.REFERENCE, ms=4, label='experiment')\n"
    "ax.plot(order.index, order['cv'].cummax(), color=CFG.SCRATCH, label='best so far')\n"
    "ax.set_ylim(0.94, 0.995); ax.set_xlabel('experiment (chronological)'); ax.set_ylabel('repeated 5-fold CV AUC')\n"
    "ax.set_title('Classification search trajectory'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'search_trajectory.png'); plt.show()"
))
cells.append(md(
    "#### Insights\n\n"
    "> Rounds 1 to 4 built the Logistic Regression feature map (0.99056 for the round 4 submission 1). Round 5 keeps "
    "that map as the linear block of an SVM kernel and adds an RBF block on the raw features. A plain RBF SVM is "
    "weaker than Logistic Regression (about 0.988), and a linear SVM on the map matches it (0.990), but the sum of "
    "the two kernels gains about 0.0011 AUC over the round 4 submission (more than three paired standard errors): "
    "the out-of-fold residuals of the round 4 model are correlated between close rows, and a short-range RBF term "
    "(gamma 0.06, weight 200) can follow that, while the linear block keeps the smooth per-feature shapes. Learning "
    "the RBF feature weights with NCA on the training rows adds about 0.0006 more, and learning them on more "
    "training rows helps further. A third, short-range RBF block on the feature map itself adds about 0.0001 more, and a fourth, "
    "Laplacian block on the NCA metric about 0.0002 more. AGOP feature weights (Recursive Feature Machine) instead "
    "of NCA, a degree-2 polynomial kernel on the thermometer map, and a full NCA projection did not help. "
    "Kernel-target alignment as the learning criterion was worse, because it moves the weight to the few features "
    "that the linear block already covers. Removing training rows that look mislabeled (edited nearest neighbour), "
    "a ramp loss, a full NCA projection, feature-group kernels, and a squared hinge did not help. The second "
    "submission is the SVM with the linear and isotropic RBF blocks only, a hedge in case the learned metric "
    "transfers worse to test.\n\n"
    "> The search stopped when eleven experiments in a row after the best run (weight and bandwidth of the "
    "Laplacian and RBF blocks, a degree-2 polynomial block on the map, and C) "
    "failed to beat it by more than two paired standard errors."
))

# ---------------------------------------------------------------------------
# 8 sklearn comparison
# ---------------------------------------------------------------------------
cells.append(section("Comparison with scikit-learn", "8"))
cells.append(md(
    "This section compares each from-scratch model with its `scikit-learn` counterpart on the same split and the "
    "same input matrix. The tree comparison uses `DecisionTreeClassifier(criterion='entropy', ccp_alpha=...)` as the "
    "specification asks. scikit-learn's `C` equals $1 / (\\alpha n)$ for our penalty scaling."
))
cells.append(code(
    "n = len(y_tr)\n"
    "sk = {}\n"
    "sk_tree = DecisionTreeClassifier(criterion='entropy', ccp_alpha=0.002, min_samples_leaf=5, random_state=CFG.SEED).fit(Ttr, y_tr)\n"
    "sk['C4.5 cf=0.5 leaf=5'] = sk_tree.predict_proba(Tva)[:, 1]\n"
    "sk['LR L2 (alpha 3e-3)'] = LogisticRegression(C=1 / (3e-3 * n), max_iter=5000).fit(Ltr, y_tr).predict_proba(Lva)[:, 1]\n"
    "sk['LR L1 (alpha 3e-4)'] = LogisticRegression(penalty='l1', C=1 / (3e-4 * n), solver='saga', max_iter=5000, random_state=CFG.SEED).fit(Ltr, y_tr).predict_proba(Lva)[:, 1]\n"
    "sk['LR ElasticNet (alpha 3e-3, 5% L1)'] = LogisticRegression(penalty='elasticnet', l1_ratio=0.05, C=1 / (3e-3 * n), solver='saga', max_iter=5000, random_state=CFG.SEED).fit(Ltr, y_tr).predict_proba(Lva)[:, 1]\n"
    "sk['NB categorical (10 bins)'] = CategoricalNB(alpha=1.0, min_categories=11).fit(np.nan_to_num(Ntr, nan=0).astype(int), y_tr).predict_proba(np.nan_to_num(Nva, nan=0).astype(int))[:, 1]\n"
    "sk['NB Gaussian (log1p)'] = GaussianNB().fit(np.nan_to_num(gprep.transform(X_tr), nan=0), y_tr).predict_proba(np.nan_to_num(gprep.transform(X_va), nan=0))[:, 1]\n"
    "# SVC with the same kernel and C: the combined kernel is passed as a precomputed matrix (sigmoid of the decision\n"
    "# value, so p >= 0.5 is the SVM decision rule)\n"
    "m_svm = svm_models['SVM submitted kernel (+ RBF on the map)']\n"
    "K_tr, K_va = kernel(Str, Str, m_svm.blocks_), kernel(Sva, Str, m_svm.blocks_)\n"
    "sk['SVM submitted kernel (+ RBF on the map)'] = 1 / (1 + np.exp(-SkSVC(C=0.01, kernel='precomputed').fit(K_tr, y_tr).decision_function(K_va)))\n"
    "zc = nca_b['cols']\n"
    "sk['SVM RBF kernel on z, C=10, gamma=0.003'] = 1 / (1 + np.exp(-SkSVC(C=10.0, kernel='rbf', gamma=0.003).fit(Str[:, zc], y_tr).decision_function(Sva[:, zc])))\n"
    "sk['KNN k=15 (Euclidean, distance-weighted)'] = KNeighborsClassifier(15, weights='distance').fit(Ztr, y_tr).predict_proba(Zva)[:, 1]\n"
    "w_k = knn_models['KNN k=15, NCA feature weights'].w_\n"
    "sk['KNN k=15, NCA feature weights'] = KNeighborsClassifier(15, weights='distance').fit(Ztr * w_k, y_tr).predict_proba(Zva * w_k)[:, 1]\n"
    "\n"
    "comp = pd.DataFrame({name: {'scratch AUC': results[name]['auc'], 'sklearn AUC': roc_auc_score(y_va, p),\n"
    "                            'scratch acc': results[name]['acc'], 'sklearn acc': accuracy_score(y_va, p >= 0.5)}\n"
    "                     for name, p in sk.items()}).T\n"
    "display(comp.round(4))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(12, 5))\n"
    "x = np.arange(len(comp))\n"
    "ax.bar(x - 0.2, comp['scratch AUC'], 0.4, color=CFG.SCRATCH, label='from scratch')\n"
    "ax.bar(x + 0.2, comp['sklearn AUC'], 0.4, color=CFG.SKLEARN, label='scikit-learn')\n"
    "ax.set_xticks(x, comp.index, rotation=25, ha='right'); ax.set_ylim(0.85, 1.0); ax.set_ylabel('validation AUC')\n"
    "ax.set_title('From scratch vs scikit-learn'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'comparison_sklearn_auc.png'); plt.show()"
))
cells.append(md(
    "#### Insights\n\n"
    "> The Logistic Regression pairs agree to the fourth decimal because both minimize the same convex objective, "
    "which also confirms that our gradient descent converges. The Naive Bayes pairs differ only through missing "
    "values: ours drops a missing feature from the product, while scikit-learn needs them filled in.\n\n"
    "> The SVM pairs agree closely: scikit-learn's `SVC` solves the same dual with the same kernel matrix and $C$ "
    "(LIBSVM's SMO), so the remaining differences come from the stopping tolerance and, for our model, the Platt "
    "sigmoid, which does not change the ranking. The KNN pairs give the same neighbours and votes, so the same "
    "scores.\n\n"
    "> The two trees end close in AUC, but they get there differently. scikit-learn grows a CART-style tree with "
    "information gain and prunes by cost complexity, while ours uses gain ratio, the MDL threshold correction, "
    "fractional cases for missing values, and error-based pruning. On this split, our Laplace leaves give the better "
    "accuracy at 0.5 and the scikit-learn tree the slightly better AUC."
))

# ---------------------------------------------------------------------------
# 9 Save / load
# ---------------------------------------------------------------------------
cells.append(section("Saving and Loading Models", "9"))
cells.append(md(
    "This section stores the trained models with `save()` and restores them with `load()`, then checks that the "
    "restored models predict exactly the same probabilities."
))
cells.append(code(
    "to_save = {'c45': (tree, Tva), 'logreg_l2': (lr_models['LR L2 (alpha 3e-3)'], Lva), 'naive_bayes': (nb_cat, Nva),\n"
    "           'svm_nca': (svm_models['SVM submitted kernel (+ RBF on the map)'], Sva), 'knn_nca': (knn_models['KNN k=15, NCA feature weights'], Zva)}\n"
    "for name, (model, Xcheck) in to_save.items():\n"
    "    path = CFG.MODEL_DIR / f'classification_{name}.pkl'\n"
    "    model.save(path)\n"
    "    restored = type(model).load(path)\n"
    "    same = np.array_equal(restored.predict_proba(Xcheck), model.predict_proba(Xcheck))\n"
    "    print(f'{name:12s} -> {path.name}  identical predictions: {same}')"
))

# ---------------------------------------------------------------------------
# 10 Submission
# ---------------------------------------------------------------------------
cells.append(section("Kaggle Submission", "10"))
cells.append(md(
    "The final pipeline and model are fitted on the original training set, and the test set is only transformed. "
    "Each submission comes from one from-scratch SVM with one combined kernel, trained once on all 8,021 rows, with "
    "no averaging over folds or seeds. The files contain the `id` and `target` columns, where `target` is the phishing "
    "probability, and they are validated against `sample_submission.csv`."
))
cells.append(code(
    "X_full, y_full = train_df.drop(columns='target'), train_df['target'].values\n"
    "final_models = {}\n"
    "for name in ('classification_1', 'classification_2'):\n"
    "    cfg = FINAL[name]\n"
    "    preps_f, blocks_f, X_fit, (X_test,) = svc_matrices(cfg, X_full, y_full, [test_df])\n"
    "    model = SVC(C=cfg['C'], blocks=blocks_f, dtype=np.float32).fit(X_fit, y_full)\n"
    "    proba = model.predict_proba(X_test)[:, 1]\n"
    "    path, digest = write(name, 'cls', proba, test_df, sample_df)\n"
    "    final_models[name] = (preps_f, blocks_f, model, proba)\n"
    "    print(f'{path.name}: {len(proba)} rows, mean {proba.mean():.4f}, CV AUC {cv_live[name][\"cv\"]:.5f}, sha256 {digest[:16]}')\n"
    "if CFG.ON_KAGGLE:\n"
    "    # a notebook submission reads submission.csv from the output folder: submission 1\n"
    "    (CFG.SUB_DIR / 'submission.csv').write_bytes((CFG.SUB_DIR / 'classification_1.csv').read_bytes())\n"
    "pd.read_csv(path, dtype={'id': str}).head()"
))

# ---------------------------------------------------------------------------
# 11 Error analysis
# ---------------------------------------------------------------------------
cells.append(section("Error Analysis", "11"))
cells.append(md(
    "The analysis supports each step taken in this notebook. It looks at where the chosen model fails on the "
    "validation split, which features drive it, and whether the test set looks like the training data."
))
cells.append(code(
    "p_best = results['SVM submitted kernel (+ RBF on the map)']['proba']\n"
    "cm = confusion_matrix(y_va, p_best >= 0.5)\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "axes[0].imshow(cm, cmap='Blues')\n"
    "for (i, j), v in np.ndenumerate(cm):\n"
    "    axes[0].text(j, i, str(v), ha='center', va='center', fontsize=12)\n"
    "axes[0].set_xticks([0, 1], ['legitimate', 'phishing']); axes[0].set_yticks([0, 1], ['legitimate', 'phishing'])\n"
    "axes[0].set_xlabel('predicted'); axes[0].set_ylabel('actual'); axes[0].set_title('Confusion matrix at 0.5')\n"
    "axes[1].hist(p_best[y_va == 0], bins=40, alpha=.6, color=CFG.NEGATIVE, label='legitimate')\n"
    "axes[1].hist(p_best[y_va == 1], bins=40, alpha=.6, color=CFG.POSITIVE, label='phishing')\n"
    "axes[1].set_yscale('log'); axes[1].set_xlabel('predicted probability'); axes[1].set_title('Score distribution by class'); axes[1].legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm_error_analysis.png'); plt.show()"
))
cells.append(code(
    "seg = pd.DataFrame({'y': y_va, 'p': p_best, 'indexed': X_va['indeks_google'].values,\n"
    "                    'has_nan': X_va[FEATURES].isna().any(axis=1).values, 'age_missing': (X_va['usia_domain'] == -1).values})\n"
    "rows = []\n"
    "for col in ('indexed', 'has_nan', 'age_missing'):\n"
    "    for v, g in seg.groupby(col):\n"
    "        rows.append({'segment': f'{col}={v}', 'n': len(g), 'phishing rate': g.y.mean(), 'AUC': roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan,\n"
    "                     'errors at 0.5': int(((g.p >= 0.5) != g.y).sum())})\n"
    "pd.DataFrame(rows).round(4)"
))
cells.append(code(
    "preps1, blocks1, model1, proba1 = final_models['classification_1']\n"
    "prep1 = preps1['pb']\n"
    "# weights of the linear block of the kernel: w = sum_i alpha_i y_i phi(x_i) over the support vectors\n"
    "coef = pd.Series(model1.sv_[:, blocks1[0]['cols']].T @ model1.coef_, index=prep1.names_)\n"
    "split_w = coef[[n for n in prep1.names_ if n.startswith('indeks_google*')]].abs().sort_values(ascending=False).head(8)\n"
    "print('largest index-specific shape weights:'); print(split_w.round(3).to_string())\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "for ax, feat in zip(axes, ['jumlah_hyperlink', 'usia_domain']):\n"
    "    thr = coef[[n for n in prep1.names_ if n.startswith(f'thr_{feat}_')]].values\n"
    "    thr_ix = coef[[n for n in prep1.names_ if n.startswith(f'indeks_google*thr_{feat}_')]].values\n"
    "    edges = prep1.edges_[feat]\n"
    "    ax.step(edges, np.cumsum(thr), where='post', color=CFG.SCRATCH, label='indeks_google = 0')\n"
    "    ax.step(edges, np.cumsum(thr + thr_ix), where='post', color=CFG.REFERENCE, label='indeks_google = 1')\n"
    "    ax.legend()\n"
    "    ax.set_title(f'Learned shape of {feat}'); ax.set_xlabel(f'{feat} (log1p scale)' if feat in prep1.log_cols_ else feat); ax.set_ylabel('contribution to the decision value')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm_learned_shapes.png'); plt.show()"
))
cells.append(code(
    "ks = quality['ks_train_vs_test'].sort_values(ascending=False).head(5)\n"
    "print('largest train/test KS shifts:', ks.round(4).to_dict())\n"
    "test_p = final_models['classification_1'][3]\n"
    "print(f'mean predicted probability: validation {p_best.mean():.4f}, test {test_p.mean():.4f}, train prior {y_all.mean():.4f}')\n"
    "print(f'share of confident predictions (p<0.05 or p>0.95): test {np.mean((test_p < 0.05) | (test_p > 0.95)):.3f}, validation {np.mean((p_best < 0.05) | (p_best > 0.95)):.3f}')"
))
cells.append(md(
    "#### Insights\n\n"
    "> Errors are few and sit in the middle of the score range. Rows with missing values and rows with an unknown "
    "domain age are ranked about as well as the rest, which supports the imputation and indicator choices of "
    "section 5. The weakest segment is domains not indexed by Google (AUC about 0.965): only "
    "12% of them are phishing, so the few phishing URLs there have to be found from the other signals alone.\n\n"
    "> The learned shapes are clearly not linear. Hyperlink count has almost no effect up to about 10 links and then "
    "pushes strongly towards legitimate. Very young domains lean towards phishing, middle ages are flat, and very old "
    "domains are clearly legitimate. This is the structure the thermometer code was added to capture. The two curves "
    "per feature differ between indexed and unindexed domains, which is what the index-specific copy of the "
    "thermometer block adds over a single shared shape.\n\n"
    "> The test set shows almost the same mean predicted probability as the validation split (0.49 against 0.50, in "
    "line with the slightly lower `indeks_google` rate in test) and the same share of confident predictions (0.78 "
    "against 0.77), and no raw feature shifts by more than 0.026 KS (0.034 over all model columns). The main risk for "
    "the private leaderboard is therefore ordinary sampling noise (AUC fold std about 0.0011) rather than distribution shift."
))

from notebook_followup import classification_followup, definitions

cells += classification_followup()
cells.append(md("""### Histogram similarity for the domain SVM

Each feature is binned using training ranks, with a separate bin for missing values. A single kernel measures disagreement between bins, weighted by mutual information estimated on training labels. G09 documents histogram Naive Bayes and mutual information in [PR 4](https://github.com/gelatonnn/IF3070_G09_YesWeRHackers/pull/4). This SVM implementation was tested on G06 data.

The sharper SVM scored 0.993128 mean fold AUC. Adding the histogram term scored 0.993173, winning 8 of 15 folds. Seed 0 was used for selection. Mean AUC also improved on seeds 1 and 2. The team reported a public AUC of 0.99255 for this CSV."""))
cells.append(code(definitions("exp_cls_rank_features", ["map_features", "components"])))
cells.append(code("""from scipy.spatial.distance import cdist
hist_train = train_df.drop(columns='target')
hist_maps = map_features(hist_train, pd.concat([hist_train, test_df], ignore_index=True), domain_y)

def hist_kernel_for_submission(on_test):
    rank, bins, evidence, weights = hist_maps
    n = len(hist_train)
    ref = (rank[:n], bins[:n], evidence[:n], weights)
    offset, size = (n, len(test_df)) if on_test else (0, n)
    result = np.empty((size, n), dtype=np.float32)
    for start in range(0, size, 320):
        stop = min(start+320, size)
        part = slice(start+offset, stop+offset)
        query = (rank[part], bins[part], evidence[part], weights)
        result[start:stop] = 150 * components(query, ref)[1]
    return result

with threadpool_limits(limits=2):
    hist_prob = predict_domain_svm(prepared_domain, domain_y, metric_power=1.5, extra=hist_kernel_for_submission)
hist_path, digest = write('classification_hist', 'cls', hist_prob, test_df, sample_df)
saved_hist = pd.read_csv(hist_path, dtype={'id': str})
validate(saved_hist, sample_df, 'cls')
assert saved_hist.id.equals(sample_df.id)
print(hist_path.name, len(saved_hist), digest)
if CFG.ON_KAGGLE:
    (CFG.SUB_DIR / 'submission.csv').write_bytes(hist_path.read_bytes())"""))
cells.append(md("""### Adaptive training margin for the histogram SVM

For each training row, find its 20 nearest other training rows in kernel distance. Increase the target margin slightly when those neighbours disagree with its label more often than average. Neighbour labels affect training only. Prediction uses the fitted single SVM.

On the selection seed the reference and adaptive margins scored 0.993313 and 0.993365. On the two confirmation seeds they averaged 0.993103 and 0.993141. The public score for the adaptive margin is pending."""))
cells.append(code(definitions("exp_cls_landmarks", ["hist_add", "disagreement"])))
cells.append(code("""def adaptive_margin_probabilities(prepared, train, test, labels):
    ref, query, _, theta = prepared
    n = len(labels)
    joined = pd.concat([train, test], ignore_index=True)
    features = tuple(np.concatenate([a, b]) for a, b in zip(ref, query))
    gram = domain_svm_kernel(features, ref, theta, 1.5)
    _, bins, _, weights = map_features(train, joined, labels)
    hist_add(gram, bins, bins[:n], weights)
    signed = 2.0 * labels - 1
    margin = 1 + 0.3 * disagreement(gram, labels)
    alpha, _, rho, _ = smo(gram[:n], signed, -margin, .01)
    coefficients = alpha * signed
    a, b = _platt(gram[:n] @ coefficients - rho, labels)
    assert a < 0
    return 1 / (1 + np.exp(a * (gram[n:] @ coefficients - rho) + b))

with threadpool_limits(limits=2):
    adaptive_prob = adaptive_margin_probabilities(prepared_domain, hist_train, test_df, domain_y)
adaptive_path, digest = write('classification_hist_hard_light', 'cls', adaptive_prob, test_df, sample_df)
adaptive_saved = pd.read_csv(adaptive_path, dtype={'id': str})
validate(adaptive_saved, sample_df, 'cls')
assert adaptive_saved.id.equals(sample_df.id)
print(adaptive_path.name, len(adaptive_saved), digest)
if CFG.ON_KAGGLE:
    (CFG.SUB_DIR / 'submission.csv').write_bytes(adaptive_path.read_bytes())"""))
cells.append(md("""### Alternative similarity functions

Two alternatives retain the same single SVM. The bounded distance limits the influence of one extreme feature. The supervised interval map learns contiguous bins from training labels, with a penalty for additional splits. The interval kernel won 11 of 15 paired folds and reached mean AUC 0.993228, versus 0.993173 for the reference. The bounded kernel reached 0.993206. Kaggle exports the interval candidate as submission.csv. Set RUN_ALTERNATIVE_EXPORTS locally to reproduce both named files."""))
cells.append(code(definitions("exp_cls_bounded", ["bounded_blocks"]) + "\n\n" + definitions("exp_cls_intervals", ["adaptive_bins", "interval_blocks"])))
cells.append(code("""RUN_ALTERNATIVE_EXPORTS = CFG.ON_KAGGLE

def alternative_probabilities(prepared, train, test, labels, variant):
    ref, query, _, theta = prepared
    n = len(train)
    rows = pd.concat([train, test], ignore_index=True)
    features = tuple(np.concatenate([a, b]) for a, b in zip(ref, query))
    gram = domain_svm_kernel(features, ref, theta, 1.5)
    _, bins, _, weights = map_features(train, rows, labels)
    hist_add(gram, bins, bins[:n], weights)
    if variant == 'bounded':
        gram += 200 * bounded_blocks(features[1], ref[1], theta)[0]
    elif variant == 'interval':
        gram = gram + 150 * interval_blocks(train, rows, labels, n)[0]
    else:
        raise ValueError(variant)
    signed = 2.0 * labels - 1
    alpha, _, rho, _ = smo(gram[:n], signed, -np.ones(n), .01)
    coef = alpha * signed
    a, b = _platt(gram[:n] @ coef - rho, labels)
    assert a < 0
    return 1 / (1 + np.exp(a * (gram[n:] @ coef - rho) + b))

if RUN_ALTERNATIVE_EXPORTS:
    with threadpool_limits(limits=2):
        for variant in ['bounded', 'interval']:
            prob = alternative_probabilities(prepared_domain, hist_train, test_df, domain_y, variant)
            path, digest = write('classification_hist_' + variant, 'cls', prob, test_df, sample_df)
            saved = pd.read_csv(path, dtype={'id': str})
            validate(saved, sample_df, 'cls')
            assert saved.id.equals(sample_df.id)
            print(path.name, digest)
            if CFG.ON_KAGGLE and variant == 'interval':
                (CFG.SUB_DIR / 'submission.csv').write_bytes(path.read_bytes())"""))
cells.append(md("""### Public result and local experiment replay

The team reported public AUC **0.99262** for the supervised interval submission and **0.99255** for the histogram reference. The interval gain was **0.00007**. The gap to **0.99304** is **0.00042**.

The optional cell below replays the latest screening and confirmation comparisons using the project scripts and the saved fold caches. The export cells above train from the competition CSVs."""))
cells.append(code("""RUN_HISTOGRAM_CV = False
if RUN_HISTOGRAM_CV:
    import sys
    import subprocess
    for experiment, selected in [('landmarks', 'hard_light'), ('bounded', 'bounded'), ('intervals', 'interval')]:
        command = [sys.executable, '-m', 'src.kaggle.exp_cls_' + experiment]
        subprocess.run(command + ['--seeds', '0'], cwd=CFG.ROOT, check=True)
        subprocess.run(command + ['--seeds', '1', '2', '--models', 'reference', selected],
                       cwd=CFG.ROOT, check=True)"""))
write_notebook(cells, OUT)
