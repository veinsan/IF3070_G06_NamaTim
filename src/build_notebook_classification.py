"""Builder of notebook_classification.ipynb: python src/build_notebook_classification.py

Generated once from the notebook on main (owner sections copied verbatim), then edited by hand.
Every cell is a string literal below; run this script to regenerate the notebook.
"""
import json
import sys
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = Path(__file__).parent / "notebook_classification.ipynb"
HR = "---"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "id": uuid4().hex[:8], "metadata": {}, "source": source}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "id": uuid4().hex[:8], "metadata": {}, "outputs": [],
            "source": source}


def section(title: str, anchor: str) -> dict:
    return md(f"{HR}\n\n# {title} <a name=\"{anchor}\"></a>\n\n{HR}")


cells = []

# [cls 0]
cells.append(md(
    "---\n"
    "\n"
    "# Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial: Phishing Classification\n"
    "\n"
    "*Kaggle classification track (t2-if3070-c-2026-2027). Every model that produces a submission is implemented from scratch with NumPy.*"
))

# [cls 1]
cells.append(md(
    "---\n"
    "\n"
    "## Group 06 NamaTim\n"
    "\n"
    "- Mishael Gilland (18224005)\n"
    "- Irghi Satya Priangga (18224041)\n"
    "- Levina Nathania Bunardi (18224057)\n"
    "- Tiara Kusuma Wardhani (18224059)\n"
    "- Riantama Putra (18224061)"
))

# [cls 2]
cells.append(md(
    "---\n"
    "\n"
    "## Table of Contents\n"
    "\n"
    "1. [**Introduction**](#1)\n"
    "2. [**Initialization**](#2)\n"
    "3. [**Data Understanding (Optional)**](#3)\n"
    "4. [**Training and Validation Split**](#4)\n"
    "5. [**Data Preparation**](#5)\n"
    "6. [**Preparation Pipeline**](#6)\n"
    "7. [**Modeling and Validation**](#7)\n"
    "8. [**Comparison with scikit-learn**](#8)\n"
    "9. [**Saving and Loading Models**](#9)\n"
    "10. [**Kaggle Submission**](#10)\n"
    "11. [**Error Analysis**](#11)"
))

# [cls 3]
cells.append(md(
    "---\n"
    "\n"
    "# Introduction <a name=\"1\"></a>\n"
    "\n"
    "---"
))

# [cls 4]
cells.append(md(
    "This section frames the problem, the metric, the data, and the approach."
))

# [cls 5]
cells.append(md(
    "## Overview\n"
    "\n"
    "Phishing sites imitate legitimate pages to steal credentials and payment data. A detector that scores a URL from its structure, page content, and external signals can warn users before they enter anything. The competition stresses that predictions must stay useful on URL patterns that differ from the training examples."
))

# [cls 6]
cells.append(md(
    "## Aim\n"
    "\n"
    "Build one from-scratch classifier that outputs the probability that a URL is phishing, choose every setting with local cross-validation only, and write a Kaggle submission that this notebook reproduces byte for byte. The course versions of KNN, C4.5, Logistic Regression, Naive Bayes, and SVM are built on the same split and compared with scikit-learn."
))

# [cls 7]
cells.append(md(
    "## Metric\n"
    "\n"
    "**ROC AUC** is the probability that a randomly chosen phishing URL receives a higher score than a randomly chosen legitimate URL. It depends only on the ranking of the scores, so the submission contains probabilities and not hard labels.\n"
    "\n"
    "$$\\text{AUC} = P\\left(s(x^{+}) > s(x^{-})\\right) = \\frac{\\sum_{i \\in P}\\text{rank}_i - |P|(|P|+1)/2}{|P|\\,|N|}$$\n"
    "\n"
    "The leaderboard bonus uses $\\text{AUC}_{norm} = \\text{clip}((\\text{AUC} - 0.5) / 0.5, 0, 1)$ with weight 70%."
))

# [cls 8]
cells.append(md(
    "## Dataset\n"
    "\n"
    "Data comes from the Kaggle competition *Tugas Besar 2 IF3070: Klasifikasi Phishing* at https://www.kaggle.com/competitions/t2-if3070-c-2026-2027.\n"
    "\n"
    "The training set has 8,021 URLs (4,027 phishing, 3,994 legitimate) and the test set has 3,409 URLs. All 81 features are numeric, in four groups.\n"
    "\n"
    "**Attributes**\n"
    "\n"
    "1. URL structure: lengths, character counts (`jumlah_titik`, `jumlah_garis_miring`, ...), IP host, port, TLD flags\n"
    "2. Domain and text: word-length statistics, brand names, phishing keywords, suspicious TLD\n"
    "3. Page content: hyperlink counts and ratios, external CSS, login form, iframes, popups, safe anchors\n"
    "4. External signals: WHOIS, domain age (`usia_domain`), registration length, web traffic, DNS, Google index, PageRank\n"
    "\n"
    "**Target**\n"
    "\n"
    "`target`: 1 phishing, 0 legitimate"
))

# [cls 9]
cells.append(md(
    "## Approach\n"
    "\n"
    "Five from-scratch classifiers are compared on one stratified 80/20 split: KNN, C4.5, Logistic Regression (L1, L2, Elastic Net), Naive Bayes, and SVM. The Kaggle submission comes from one SVM, solved with SMO, whose kernel is one weighted sum of eight blocks. Each block measures how close two URLs are in a different view of the same row, and the SVM learns a single set of dual coefficients for the sum, so it stays one model with one kernel (the multiple kernel learning form), not an ensemble.\n"
    "\n"
    "1. A linear block on the Logistic Regression feature map $\\phi(x)$ with 1,437 columns: a thermometer code over 32 training quantiles per feature, a copy of it for `indeks_google = 1`, 30 pairs chosen by a score test, and 200 products of a thermometer bit with another feature. This block carries the smooth per-feature shapes that make Logistic Regression the best per-feature model. Inside this block the `indeks_google = 1` copy counts half.\n"
    "2. An RBF block on the same map, which measures closeness in quantile space.\n"
    "3. An RBF block on the raw space $z$ (log1p, one imputation model per missingness pattern, z-score) with one weight per feature learned by NCA on the training rows.\n"
    "4. A Laplacian block on the same learned metric. The L1 distance is less dominated by one large difference than the L2 distance.\n"
    "5. A domain block. URLs whose domain age, registration length, and web traffic agree within a few percent share a domain record, and the label of a domain tends to repeat across its URLs.\n"
    "6. A histogram block on 16 rank bins per feature, where each mismatch is weighted by how much that feature tells about the class.\n"
    "7. An interval block on per-feature intervals that an optimal partition of the training labels chooses, with a penalty for each extra interval.\n"
    "8. A group block: an RBF block that only compares rows with the same `indeks_google`, with feature weights learned by NCA on the training rows of that group. Rows with and without a Google index resemble each other through different features.\n"
    "\n"
    "```\n"
    "raw features (81)\n"
    "    |\n"
    "    +-- sentinel -1 -> NaN, log1p, per-pattern imputation, z-score ----------> z (81 columns)\n"
    "    +-- thermometer code, index copy, score-test pairs, bit x feature ------> phi(x) (1,437 columns)\n"
    "    +-- log domain age, log registration length, log web traffic -----------> u(x) (3 columns)\n"
    "    +-- 16 rank bins and supervised intervals per feature -------------------> bin codes\n"
    "         |\n"
    "    K = phi.phi' (index copy x 0.5) + 100 RBF(phi) + 300 RBF_theta(z) + 450 Lap_theta(z) + 200 K_dom(u)\n"
    "        + 150 K_hist + 150 K_int + 150 [same index] RBF_theta_g(z)\n"
    "         |\n"
    "    SVM (SMO, C = 0.01) -> Platt scaling -> P(phishing)\n"
    "```\n"
    "\n"
    "Every statistic is fitted on the training rows only, and inside each training fold during cross-validation. Settings come from repeated stratified 5-fold cross-validation (3 repeats, 15 folds), and a change is kept only when its paired gain over the same 15 folds is larger than two standard errors. The full log is in `output/experiments/classification_log.md`."
))

# [cls 10]
cells.append(section("Initialization", "2"))

# [cls 11]
cells.append(md(
    "This section prepares the environment, the settings, and the data files."
))

# [cls 12]
cells.append(md(
    "## Environment Setup\n"
    "\n"
    "The notebook runs locally on CPU. A full run takes about two hours on a 22-core machine, most of it in the cross-validation of the final kernel, the final fit, and the score-test feature selection of the Logistic Regression map, which every Logistic Regression pipeline repeats. The install line is commented by default, and `requirements.txt` at the repository root lists the same libraries."
))

# [cls 13]
cells.append(code(
    "# %pip install -q numpy pandas scipy matplotlib scikit-learn threadpoolctl"
))

# [cls 14]
cells.append(md(
    "## Import Libraries\n"
    "\n"
    "Every library import of the notebook is kept in this cell. The from-scratch code is imported from the repository: `src/kaggle/` holds the Kaggle pipeline (preprocessing, validation, and the from-scratch models it uses), and the course versions of the algorithms live in `src/models/`, imported in each owner's subsection. The repository root is put on the path first, so the notebook runs from `src/` or from the root."
))

# [cls 15]
cells.append(code(
    "import hashlib\n"
    "import json\n"
    "import os\n"
    "import random\n"
    "import sys\n"
    "import time\n"
    "import warnings\n"
    "from pathlib import Path\n"
    "\n"
    "REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'kaggle').is_dir())\n"
    "sys.path.insert(0, str(REPO_ROOT))\n"
    "# scikit-learn 1.8 deprecates the `penalty` argument that the comparison cells still pass; the results are unchanged\n"
    "warnings.filterwarnings('ignore', category=FutureWarning)\n"
    "warnings.filterwarnings('ignore', message='Inconsistent values: penalty')\n"
    "\n"
    "import matplotlib.pyplot as plt\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "from scipy.cluster.hierarchy import fcluster, leaves_list, linkage\n"
    "from scipy.spatial.distance import cdist, squareform\n"
    "from sklearn.decomposition import PCA\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve\n"
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.naive_bayes import CategoricalNB, GaussianNB\n"
    "from sklearn.neighbors import KNeighborsClassifier\n"
    "from sklearn.svm import SVC as SkSVC\n"
    "from sklearn.tree import DecisionTreeClassifier\n"
    "from threadpoolctl import threadpool_limits\n"
    "\n"
    "from src.kaggle.cv import make_splits, paired, repeated_cv, score\n"
    "from src.kaggle.eda import ks_stat\n"
    "from src.kaggle.exp_cls import NB_BIN_PREP, TREE_PREP, drop_conflicts\n"
    "from src.kaggle.final_cls import WEIGHTS, FinalSVM, domain_profile\n"
    "from src.kaggle.knn import KNN\n"
    "from src.kaggle.models import C45Tree, LogisticRegressionGD\n"
    "from src.kaggle.prep import ClsPrep, _auc\n"
    "from src.kaggle.submit import CLS_POOL, FINAL, RBF_ISO, svc_matrices, write\n"
    "from src.kaggle.svm import SVC, kernel"
))

# [cls 25]
cells.append(md(
    "## Settings\n"
    "\n"
    "Paths and shared constants are kept in this class. The data comes from `data/<slug>/` and the submission goes to `output/submissions/`, both under the repository root. `N_JOBS` sets how many cross-validation folds run at the same time, and `BLAS_THREADS` fixes the number of math threads of the final fit, so the submission file is identical on every run."
))

# [cls 26]
cells.append(code(
    "class Settings:\n"
    "    SEED         = 42\n"
    "    SLUG         = 't2-if3070-c-2026-2027'\n"
    "    ROOT         = REPO_ROOT\n"
    "    DATA_DIR     = ROOT / 'data' / SLUG\n"
    "    OUTPUT_DIR   = ROOT / 'output'\n"
    "    SUB_DIR      = OUTPUT_DIR / 'submissions'\n"
    "    FIG_DIR      = OUTPUT_DIR / 'classification'\n"
    "    MODEL_DIR    = OUTPUT_DIR / 'models'\n"
    "    LOG_FILE     = OUTPUT_DIR / 'experiments' / 'classification_results.jsonl'\n"
    "    N_JOBS       = min(6, os.cpu_count())\n"
    "    BLAS_THREADS = 2\n"
    "    ON_KAGGLE    = False\n"
    "    SCRATCH      = '#2563EB'\n"
    "    SKLEARN      = '#F97316'\n"
    "    REFERENCE    = '#64748B'\n"
    "    POSITIVE     = '#DC2626'\n"
    "    NEGATIVE     = '#16A34A'\n"
    "\n"
    "CFG = Settings()\n"
    "for d in (CFG.OUTPUT_DIR, CFG.FIG_DIR, CFG.MODEL_DIR, CFG.SUB_DIR):\n"
    "    d.mkdir(parents=True, exist_ok=True)\n"
    "plt.rcParams.update({'figure.dpi': 100, 'savefig.dpi': 150, 'axes.titlesize': 14, 'axes.labelsize': 11})\n"
    "print('data:', CFG.DATA_DIR)"
))

# [cls 27]
cells.append(md(
    "## Seed Everything\n"
    "\n"
    "A fixed seed keeps the results reproducible."
))

# [cls 28]
cells.append(code(
    "def seed_everything(seed: int):\n"
    "    random.seed(seed)\n"
    "    os.environ['PYTHONHASHSEED'] = str(seed)\n"
    "    np.random.seed(seed)\n"
    "\n"
    "seed_everything(CFG.SEED)"
))

# [cls 29]
cells.append(md(
    "## Load Dataset\n"
    "\n"
    "The competition files are read here. The `id` column stays as text because some values resemble numbers."
))

# [cls 30]
cells.append(code(
    "train_df = pd.read_csv(CFG.DATA_DIR / 'train.csv', dtype={'id': str})\n"
    "test_df  = pd.read_csv(CFG.DATA_DIR / 'test.csv', dtype={'id': str})\n"
    "sample_df = pd.read_csv(CFG.DATA_DIR / 'sample_submission.csv', dtype={'id': str})\n"
    "FEATURES = [c for c in train_df.columns if c not in ('id', 'target')]\n"
    "\n"
    "print(f'Train: {train_df.shape}  Test: {test_df.shape}  Features: {len(FEATURES)}')"
))

# [cls 31]
cells.append(md(
    "---\n"
    "\n"
    "# Data Understanding (Optional) <a name=\"3\"></a>\n"
    "\n"
    "---"
))

# [cls 32]
cells.append(md(
    "Data understanding builds the knowledge that later preparation decisions rest on."
))

# [cls 33]
cells.append(md(
    "## Describe Data\n"
    "\n"
    "This part covers the size, the attribute types, and the value ranges. Binary columns are separated from counts and ratios because they need different handling."
))

# [cls 34]
cells.append(code(
    "binary = [c for c in FEATURES if set(train_df[c].dropna().unique()) <= {0, 1}]\n"
    "numeric = [c for c in FEATURES if c not in binary]\n"
    "print(f'binary 0/1 columns: {len(binary)}, other numeric columns: {len(numeric)}')\n"
    "print('dtypes:', train_df[FEATURES].dtypes.value_counts().to_dict())\n"
    "train_df[numeric].describe().T[['mean', 'std', 'min', '50%', 'max']].round(3).head(20)"
))

# [cls 35]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> All 81 features are numeric, so no categorical encoding is required. 31 columns are binary flags and the rest are counts, lengths, and ratios with very different scales, for example `panjang_url` up to 1,659 and `lalu_lintas_web` up to about 10.8 million."
))

# [cls 36]
cells.append(md(
    "## Explore Data\n"
    "\n"
    "This part covers the class distribution and the univariate strength of each feature, measured by its AUC on the training set. An AUC far from 0.5 in either direction means a useful feature."
))

# [cls 37]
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

# [cls 38]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The classes are balanced (50.2% phishing). `indeks_google` alone reaches AUC 0.856, and page-content counts such as `jumlah_hyperlink` are strong in the inverted direction: legitimate pages link to many more pages.\n"
    "\n"
    "> Several effects are not linear in the raw value, as the bimodal hyperlink histogram shows. This is the first hint that a linear model needs flexible per-feature shapes."
))

# [eda shape]
cells.append(md(
    "### Phishing Rate per Bin\n"
    "\n"
    "The univariate AUC only measures a monotone effect. Here each of the six strongest features is cut into up to 20 quantile bins of the training rows, and the phishing rate is drawn per bin, with missing values as their own point. The marker size follows the number of rows in the bin."
))

# [eda shape]
cells.append(code(
    "def rate_per_bin(x, y, bins=20):\n"
    "    x = np.asarray(x, float)\n"
    "    ok = np.isfinite(x)\n"
    "    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)[1:-1]))\n"
    "    code = np.searchsorted(edges, x[ok], side='right')\n"
    "    frame = pd.DataFrame({'bin': code, 'x': x[ok], 'y': y[ok]}).groupby('bin').agg(x=('x', 'median'), rate=('y', 'mean'), n=('y', 'size'))\n"
    "    nan_rate = (y[~ok].mean(), int((~ok).sum())) if (~ok).any() else (np.nan, 0)\n"
    "    return frame, nan_rate\n"
    "\n"
    "shape_feats = uni['feature'].head(6).tolist()\n"
    "fig, axes = plt.subplots(2, 3, figsize=(12, 7))\n"
    "shape_summary = {}\n"
    "for ax, feat in zip(axes.ravel(), shape_feats):\n"
    "    frame, (nan_rate, nan_n) = rate_per_bin(train_df[feat].values, y_all)\n"
    "    pos = np.arange(len(frame))\n"
    "    ax.plot(pos, frame['rate'], color=CFG.SCRATCH, lw=1)\n"
    "    ax.scatter(pos, frame['rate'], s=8 + 120 * frame['n'] / frame['n'].max(), color=CFG.SCRATCH)\n"
    "    if nan_n:\n"
    "        ax.scatter([-1], [nan_rate], marker='x', color=CFG.REFERENCE, s=60, label=f'missing (n={nan_n})')\n"
    "        ax.legend(fontsize=8)\n"
    "    ax.axhline(y_all.mean(), color=CFG.REFERENCE, ls='--', lw=1)\n"
    "    ticks = pos[::max(1, len(pos) // 4)]\n"
    "    ax.set_xticks(ticks, [f'{v:.3g}' for v in frame['x'].values[ticks]], fontsize=8)\n"
    "    ax.set_ylim(-0.03, 1.03); ax.set_title(feat, fontsize=11); ax.set_ylabel('phishing rate')\n"
    "    ax.set_xlabel('bin median (quantile bins)', fontsize=9)\n"
    "    shape_summary[feat] = (round(frame['rate'].min(), 3), round(frame['rate'].max(), 3), len(frame))\n"
    "fig.suptitle('Phishing rate per quantile bin of the training rows', fontsize=14, fontweight='bold')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_rate_per_bin.png'); plt.show()\n"
    "print({k: f'rate {lo} to {hi} over {n} bins' for k, (lo, hi, n) in shape_summary.items()})"
))

# [eda shape insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Every one of the six strongest features has a nonlinear shape. `jumlah_hyperlink` stays near 0.8 phishing up to about 30 links and then falls to 0.06. `lalu_lintas_web` is 0.81 phishing at 0, where no traffic is known, drops to 0.07 to 0.29 in the middle bins, and rises again to 0.69 in the top bins. `usia_domain` swings between 0.27 and 0.95 before its last bin falls to 0.05. One slope per feature cannot follow these curves. This is why the Logistic Regression features use a thermometer code over 32 quantiles, which gives each feature a free step function, and why the final kernel adds a histogram block and an interval block on per-feature bins."
))

# [eda mi]
cells.append(md(
    "### Mutual Information with the Class\n"
    "\n"
    "Mutual information $I(X; Y) = \\sum_{x, y} p(x, y) \\log_2 \\frac{p(x, y)}{p(x) p(y)}$ measures any dependence between a feature and the class, not only a monotone one. Each feature is cut into 16 quantile bins of the training rows (missing values get their own bin), and the counts give $I$ in bits. A feature with a high $I$ but a univariate AUC close to 0.5 has a non-monotone effect."
))

# [eda mi]
cells.append(code(
    "def mutual_info_bits(x, y, bins=16):\n"
    "    x = np.asarray(x, float)\n"
    "    code = np.full(len(x), bins)\n"
    "    ok = np.isfinite(x)\n"
    "    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)[1:-1]))\n"
    "    code[ok] = np.searchsorted(edges, x[ok], side='right')\n"
    "    joint = np.zeros((bins + 1, 2))\n"
    "    np.add.at(joint, (code, y), 1)\n"
    "    p = joint / joint.sum()\n"
    "    expected = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)\n"
    "    nz = p > 0\n"
    "    return float((p[nz] * np.log2(p[nz] / expected[nz])).sum())\n"
    "\n"
    "uni['mi_bits'] = [mutual_info_bits(train_df[c].values, y_all) for c in uni['feature']]\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "top_mi = uni.sort_values('mi_bits', ascending=False).head(20)[::-1]\n"
    "axes[0].barh(top_mi['feature'], top_mi['mi_bits'], color=CFG.SCRATCH)\n"
    "axes[0].set_xlabel('mutual information with the class (bits)'); axes[0].set_title('Top 20 features by mutual information')\n"
    "axes[1].scatter(uni['strength'], uni['mi_bits'], s=14, color=CFG.SCRATCH)\n"
    "for _, r in uni[(uni['mi_bits'] > 0.05) & (uni['strength'] < 0.15)].iterrows():\n"
    "    axes[1].annotate(r['feature'], (r['strength'], r['mi_bits']), fontsize=8, color=CFG.REFERENCE)\n"
    "axes[1].set_xlabel('|univariate AUC - 0.5|'); axes[1].set_ylabel('mutual information (bits)')\n"
    "axes[1].set_title('Monotone strength against any dependence')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_mutual_information.png'); plt.show()\n"
    "print('total MI of the 81 features (bits):', round(uni['mi_bits'].sum(), 3), '| class entropy 1 bit')\n"
    "print('non-monotone (MI > 0.05 bit, |AUC - 0.5| < 0.15):', uni.loc[(uni['mi_bits'] > 0.05) & (uni['strength'] < 0.15), 'feature'].tolist())\n"
    "display(uni.sort_values('mi_bits', ascending=False).head(10).round(4))"
))

# [eda mi insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The 81 features together carry 3.76 bits of mutual information while the class holds only 1 bit, so most of the information is shared between features. Seventeen features carry more than 0.05 bit although their univariate AUC is within 0.15 of 0.5, among them the hyperlink ratios, `anchor_aman`, `tautan_dalam_tag`, and the path word lengths. Their effect is real but not monotone, so a filter by AUC or by correlation with the class would drop them by mistake. No univariate filter is used for that reason (the cross-validation check in Select Data agrees), and the histogram and interval blocks weight each feature by its own mutual information instead of its AUC."
))

# [eda corr]
cells.append(md(
    "### Correlation Clusters\n"
    "\n"
    "The Spearman rank correlation of every pair of features is clustered with average linkage on the distance $1 - |\\rho|$. Features that end in one cluster at $|\\rho| \\ge 0.8$ carry almost the same information."
))

# [eda corr]
cells.append(code(
    "ranked = train_df[FEATURES].rank()\n"
    "ranked = ranked.fillna(ranked.median())\n"
    "rho = np.nan_to_num(np.corrcoef(ranked.values.T))\n"
    "dist = 1 - np.abs(rho)\n"
    "np.fill_diagonal(dist, 0)\n"
    "tree_link = linkage(squareform(dist, checks=False), method='average')\n"
    "order = leaves_list(tree_link)\n"
    "groups = fcluster(tree_link, t=0.2, criterion='distance')\n"
    "clusters = [np.array(FEATURES)[groups == g].tolist() for g in np.unique(groups) if (groups == g).sum() > 1]\n"
    "fig, ax = plt.subplots(figsize=(10, 9))\n"
    "im = ax.imshow(np.abs(rho)[np.ix_(order, order)], cmap='Blues', vmin=0, vmax=1)\n"
    "ax.set_xticks(range(len(order)), np.array(FEATURES)[order], rotation=90, fontsize=5)\n"
    "ax.set_yticks(range(len(order)), np.array(FEATURES)[order], fontsize=5)\n"
    "ax.set_title('|Spearman correlation|, features ordered by cluster')\n"
    "fig.colorbar(im, ax=ax, shrink=0.7)\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_correlation_clusters.png'); plt.show()\n"
    "print(f'{len(clusters)} clusters with |rho| >= 0.8 cover {sum(map(len, clusters))} of {len(FEATURES)} features:')\n"
    "for c in sorted(clusters, key=len, reverse=True):\n"
    "    print('   ', c)"
))

# [eda corr insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Only three pairs reach |rho| >= 0.8: the longest and the average word length of the host, the same pair for the path, and the URL length with the raw word length. Most of the redundancy that the mutual information shows is therefore not pairwise. It is spread over groups of moderately correlated features, which PCA cannot compress well, as the next part shows. No feature is merged or dropped. The shared evidence still matters for Naive Bayes, which multiplies the likelihoods as if the features were independent. That is why it ranks last here and why its optimizer bonus (B-04) learns a weight per feature."
))

# [eda pca]
cells.append(md(
    "### PCA Projection by Class\n"
    "\n"
    "The features are log-transformed where skewed, filled with the training median, and standardized, then projected on the first two principal components of the training rows. Test rows are drawn in grey under the training rows."
))

# [eda pca]
cells.append(code(
    "num_view = train_df[FEATURES].copy(), test_df[FEATURES].copy()\n"
    "skewed = [c for c in FEATURES if train_df[c].min() >= -1 and train_df[c].skew() > 1]\n"
    "views = []\n"
    "for frame in num_view:\n"
    "    frame[skewed] = np.log1p(frame[skewed].clip(lower=0))\n"
    "    views.append(frame)\n"
    "med, sd = views[0].median(), views[0].std().replace(0, 1)\n"
    "Z_eda = [((v.fillna(med) - views[0].fillna(med).mean()) / sd).values for v in views]\n"
    "pca_eda = PCA(n_components=2, random_state=CFG.SEED).fit(Z_eda[0])\n"
    "P_tr, P_te = pca_eda.transform(Z_eda[0]), pca_eda.transform(Z_eda[1])\n"
    "fig, ax = plt.subplots(figsize=(8, 6))\n"
    "ax.scatter(P_te[:, 0], P_te[:, 1], s=4, color='#CBD5E1', label='test')\n"
    "for cls, col, lab in [(0, CFG.NEGATIVE, 'legitimate'), (1, CFG.POSITIVE, 'phishing')]:\n"
    "    ax.scatter(P_tr[y_all == cls, 0], P_tr[y_all == cls, 1], s=4, alpha=.45, color=col, label=lab)\n"
    "ev = pca_eda.explained_variance_ratio_\n"
    "ax.set_xlabel(f'PC1 ({ev[0]:.1%} of the variance)'); ax.set_ylabel(f'PC2 ({ev[1]:.1%})')\n"
    "ax.set_title('First two principal components'); ax.legend(markerscale=3)\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_pca_by_class.png'); plt.show()\n"
    "pc_auc = [max(_auc(y_all, P_tr[:, k]), 1 - _auc(y_all, P_tr[:, k])) for k in range(2)]\n"
    "print(f'variance explained by PC1 + PC2: {ev.sum():.3f}; AUC of PC1 alone {pc_auc[0]:.3f}, of PC2 alone {pc_auc[1]:.3f}')"
))

# [eda pca insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The first two components hold only 14.7% of the variance, and the classes overlap heavily in them: PC1 alone reaches AUC 0.78, below the 0.86 of `indeks_google` alone. Phishing rows spread into a long tail along PC1 (long URLs with many special characters), while legitimate rows sit in a tighter cloud. The test rows cover the same region as the training rows. The class signal lives in many small directions and in local neighbourhoods, not in a few directions of large variance. PCA is therefore not used as a preprocessing step (Dimensionality Reduction below confirms it with cross-validation), and the final kernel relies on local RBF and Laplacian blocks."
))


# [cls 39]
cells.append(md(
    "## Verify Data Quality\n"
    "\n"
    "This part covers completeness, sentinel values, duplicates, and the difference between the train and test distributions. The test features are only inspected here, and nothing is fitted on them."
))

# [cls 40]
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
    "print('max KS shift:', round(float(quality['ks_train_vs_test'].max()), 4))\n"
    "quality[(quality.nan_train > 0) | (quality.minus1_train > 0)].round(3)"
))

# [cls 41]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Eight columns contain NaN (3 to 12% of rows), and the NaN rate is almost the same in both classes, so missingness itself carries little signal. `usia_domain` uses -1 for unavailable values in 1,211 rows and `durasi_registrasi_domain` in 31 rows. These are missing values, not real ages.\n"
    "\n"
    "> There are no duplicate rows and the train/test shift is small (maximum KS statistic 0.026), so local cross-validation should transfer to the leaderboard."
))

# [eda missing]
cells.append(md(
    "### Missingness and the Class\n"
    "\n"
    "A missing value can carry signal of its own, for example when a page could not be fetched. For every column with NaN the phishing rate of the rows where it is missing is compared with the rate where it is present, with a two-proportion z statistic."
))

# [eda missing]
cells.append(code(
    "nan_cols = [c for c in FEATURES if train_df[c].isna().any()] + ['usia_domain (-1)', 'durasi_registrasi_domain (-1)']\n"
    "rows = []\n"
    "for c in nan_cols:\n"
    "    miss = (train_df[c.split(' ')[0]] == -1).values if c.endswith('(-1)') else train_df[c].isna().values\n"
    "    p1, p0, n1, n0 = y_all[miss].mean(), y_all[~miss].mean(), miss.sum(), (~miss).sum()\n"
    "    pooled = y_all.mean()\n"
    "    z = (p1 - p0) / np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))\n"
    "    rows.append(dict(column=c, missing_rows=int(n1), rate_missing=p1, rate_present=p0, z=z))\n"
    "miss_table = pd.DataFrame(rows).sort_values('z', key=np.abs, ascending=False)\n"
    "fig, ax = plt.subplots(figsize=(10, 5))\n"
    "x = np.arange(len(miss_table))\n"
    "ax.bar(x - 0.2, miss_table['rate_missing'], 0.4, color=CFG.SCRATCH, label='value missing')\n"
    "ax.bar(x + 0.2, miss_table['rate_present'], 0.4, color=CFG.REFERENCE, label='value present')\n"
    "ax.set_xticks(x, miss_table['column'], rotation=30, ha='right', fontsize=9)\n"
    "ax.set_ylabel('phishing rate'); ax.set_title('Phishing rate with and without the value'); ax.legend(loc='lower right')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_missing_vs_target.png'); plt.show()\n"
    "miss_table.round(3)"
))

# [eda missing insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The 81 features together carry 3.76 bits of mutual information while the class holds only 1 bit, so most of the information is shared between features. Seventeen features carry more than 0.05 bit although their univariate AUC is within 0.15 of 0.5, among them the hyperlink ratios, `anchor_aman`, `tautan_dalam_tag`, and the path word lengths. Their effect is real but not monotone, so a filter by AUC or by correlation with the class would drop them by mistake. No univariate filter is used for that reason (the cross-validation check in Select Data agrees), and the histogram and interval blocks weight each feature by its own mutual information instead of its AUC.SSING"
))

# [eda overlap]
cells.append(md(
    "### Duplicates and Train-Test Overlap\n"
    "\n"
    "Exact copies are searched on the full feature vector, within each file and across them. Near copies are measured by the distance from each row to its nearest training row in the standardized space of the PCA above: leave-one-out inside the training set, and from each test row to the training set. If the test rows were much closer to the training rows than the training rows are to each other, cross-validation would underestimate the error on test. The last check groups URLs by their domain record (domain age, registration length, and web traffic within a few percent), the view behind the domain block of the final kernel."
))

# [eda overlap]
cells.append(code(
    "full_tr, full_te = train_df[FEATURES].round(6).fillna(-999), test_df[FEATURES].round(6).fillna(-999)\n"
    "key_tr = pd.util.hash_pandas_object(full_tr, index=False)\n"
    "key_te = pd.util.hash_pandas_object(full_te, index=False)\n"
    "print('exact duplicates: train', int(key_tr.duplicated().sum()), '| test', int(key_te.duplicated().sum()),\n"
    "      '| test rows equal to a train row', int(key_te.isin(set(key_tr)).sum()))\n"
    "\n"
    "def nearest(A, B, same=False):\n"
    "    best = np.empty(len(A))\n"
    "    for start in range(0, len(A), 1000):\n"
    "        d = cdist(A[start:start + 1000], B)\n"
    "        if same:\n"
    "            d[np.arange(len(d)), np.arange(start, start + len(d))] = np.inf\n"
    "        best[start:start + 1000] = d.min(1)\n"
    "    return best\n"
    "\n"
    "nn_tr, nn_te = nearest(Z_eda[0], Z_eda[0], same=True), nearest(Z_eda[1], Z_eda[0])\n"
    "q = [1, 5, 25, 50, 75]\n"
    "print('nearest-train distance quantiles', q)\n"
    "print('    train (leave-one-out):', np.percentile(nn_tr, q).round(2))\n"
    "print('    test                 :', np.percentile(nn_te, q).round(2))\n"
    "\n"
    "dom_tr, ok_tr = domain_profile(train_df)\n"
    "dom_te, ok_te = domain_profile(test_df)\n"
    "close_tr = (cdist(dom_tr, dom_tr, 'sqeuclidean') < 1) & ok_tr[:, None] & ok_tr[None, :]\n"
    "np.fill_diagonal(close_tr, False)\n"
    "n_close = close_tr.sum(1)\n"
    "share_pos = np.where(n_close > 0, (close_tr * y_all).sum(1) / np.maximum(n_close, 1), np.nan)\n"
    "has = n_close > 0\n"
    "agree = np.mean((share_pos[has] > 0.5) == (y_all[has] == 1))\n"
    "te_has = ((cdist(dom_te, dom_tr, 'sqeuclidean') < 1) & ok_te[:, None] & ok_tr[None, :]).any(1)\n"
    "print(f'training rows with another training row of the same domain record: {has.mean():.3f}; '\n"
    "      f'the majority label of those rows matches the row label in {agree:.3f} of cases')\n"
    "print(f'test rows with a training row of the same domain record: {te_has.mean():.3f}')\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "bins_nn = np.linspace(0, np.percentile(np.r_[nn_tr, nn_te], 99), 50)\n"
    "axes[0].hist(nn_tr, bins=bins_nn, density=True, alpha=.6, color=CFG.SCRATCH, label='train to train (leave-one-out)')\n"
    "axes[0].hist(nn_te, bins=bins_nn, density=True, alpha=.6, color=CFG.REFERENCE, label='test to train')\n"
    "axes[0].set_xlabel('distance to the nearest training row'); axes[0].set_title('Near copies'); axes[0].legend()\n"
    "size = pd.Series(n_close[has]).clip(upper=60)\n"
    "purity = np.maximum(share_pos[has], 1 - share_pos[has])\n"
    "axes[1].scatter(size + np.random.default_rng(CFG.SEED).uniform(-.3, .3, len(size)), purity, s=5, alpha=.3, color=CFG.SCRATCH)\n"
    "axes[1].set_xlabel('other training rows with the same domain record (capped at 60)'); axes[1].set_ylabel('share of the majority label')\n"
    "axes[1].set_title('Label purity of domain-record groups')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_duplicates_overlap.png'); plt.show()"
))

# [eda overlap insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> There are no exact duplicates within or across the two files, and the nearest training row is as far from a test row as from another training row (median distances 4.70 and 4.68). No near copy can inflate cross-validation against the test set. Domain records behave differently. 52.6% of the training rows share their domain record with another training row, and for 90.8% of them the majority label of that group equals their own label. 51.5% of the test rows share a domain record with a training row. The domain block of the final kernel uses exactly this: a test URL on a domain that the training set already knows is pulled toward the label of that domain."
))

# [eda adversarial]
cells.append(md(
    "### Adversarial Validation\n"
    "\n"
    "A classifier is asked to tell training rows from test rows. If it cannot do better than chance (AUC 0.5), the two files come from the same distribution and random cross-validation folds are a fair stand-in for the test set. The classifier is the from-scratch Logistic Regression of `src/kaggle/models.py` on the standardized features of the PCA view, scored with 5-fold stratified cross-validation."
))

# [eda adversarial]
cells.append(code(
    "X_adv = np.vstack(Z_eda)\n"
    "y_adv = np.r_[np.zeros(len(Z_eda[0]), int), np.ones(len(Z_eda[1]), int)]\n"
    "adv_oof = np.zeros(len(y_adv))\n"
    "for a, b in make_splits('cls', pd.DataFrame(X_adv), y_adv, seeds=(CFG.SEED,)):\n"
    "    adv = LogisticRegressionGD(penalty='l2', alpha=1e-3, n_iter=3000).fit(X_adv[a], y_adv[a])\n"
    "    adv_oof[b] = adv.predict_proba(X_adv[b])[:, 1]\n"
    "adv_auc = roc_auc_score(y_adv, adv_oof)\n"
    "adv_full = LogisticRegressionGD(penalty='l2', alpha=1e-3, n_iter=3000).fit(X_adv, y_adv)\n"
    "coef = pd.Series(adv_full.coef_, index=FEATURES).sort_values(key=np.abs, ascending=False)\n"
    "print(f'adversarial AUC (train vs test, 5-fold): {adv_auc:.4f}')\n"
    "print('largest weights:', coef.head(5).round(3).to_dict())\n"
    "print('top KS shifts:', quality['ks_train_vs_test'].sort_values(ascending=False).head(5).round(4).to_dict())"
))

# [eda adversarial insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The adversarial classifier reaches AUC 0.506, which is chance level, and the largest Kolmogorov-Smirnov distance between a training column and its test column is 0.026. The test set comes from the same distribution as the training set. The repeated stratified 5-fold cross-validation used in this notebook is therefore a fair estimate of the test score, and no reweighting of the training rows toward the test set is needed."
))


# [cls 42]
cells.append(md(
    "---\n"
    "\n"
    "# Training and Validation Split <a name=\"4\"></a>\n"
    "\n"
    "---"
))

# [cls 43]
cells.append(md(
    "The split comes before data preparation so that validation data stays unseen. Only `train.csv` is split, and `test.csv` serves the Kaggle submission alone. A stratified 80/20 split is used for the walkthrough and the library comparison. Model selection itself uses repeated stratified 5-fold cross-validation (section 7), because one 20% split has an AUC noise of about 0.002, which is larger than most of the differences being judged."
))

# [cls 44]
cells.append(code(
    "train_set, val_set = train_test_split(train_df, test_size=0.2, stratify=train_df['target'], random_state=CFG.SEED)\n"
    "X_tr, y_tr = train_set.drop(columns='target'), train_set['target'].values\n"
    "X_va, y_va = val_set.drop(columns='target'), val_set['target'].values\n"
    "print(f'train {X_tr.shape} positive rate {y_tr.mean():.3f} | val {X_va.shape} positive rate {y_va.mean():.3f}')"
))

# [cls 45]
cells.append(md(
    "---\n"
    "\n"
    "# Data Preparation <a name=\"5\"></a>\n"
    "\n"
    "---"
))

# [cls 46]
cells.append(md(
    "Each process below applies where the data calls for it, and the Insights block under it records the reason for the decision. The cross-validation numbers quoted come from the experiment log, loaded below."
))

# [cls 47]
cells.append(md(
    "Preparation steps may use `sklearn`. Every statistic comes from the training split only, then transforms the other sets. The steps are implemented in `ClsPrep` (`src/kaggle/prep.py`), and each one is shown here on its own."
))

# [cls 48]
cells.append(code(
    "# every cross-validation run of the search, appended by the experiment scripts in src/kaggle/\n"
    "LOG = pd.read_json(CFG.LOG_FILE, lines=True).drop_duplicates('name', keep='last').set_index('name')\n"
    "print(f'{len(LOG)} logged experiments')\n"
    "\n"
    "def cv_table(names):\n"
    "    return LOG.loc[names, ['hypothesis', 'cv', 'std', 'gap']].round(5)\n"
    "\n"
    "def paired_log(ref, other):\n"
    "    return paired(dict(folds=LOG.loc[ref, 'folds']), dict(folds=LOG.loc[other, 'folds']))"
))

# [cls 49]
cells.append(md(
    "## Select Data\n"
    "\n"
    "Selection decides which records and attributes stay. The `id` column is dropped, since it carries no signal (AUC of the id as a hex number is 0.500). A univariate filter that keeps the strongest columns was tested inside every training fold."
))

# [cls 50]
cells.append(code(
    "id_auc = _auc(y_all, train_df['id'].apply(lambda s: int(s, 16)).values)\n"
    "print(f'AUC of id as a number: {id_auc:.4f}')\n"
    "cv_table(['lr_thermo32_pairs15_a3e-3', 'lr_T32P15_sel60', 'lr_T32P15_sel40'])"
))

# [cls 51]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> All 81 features are kept. Keeping the top 60 changes nothing (within noise) and keeping the top 40 loses about 0.002 AUC. The L2 penalty already shrinks weak features, so a hard filter only throws away information."
))

# [cls 52]
cells.append(md(
    "## Clean Data\n"
    "\n"
    "Cleaning raises data quality to the level the chosen models need."
))

# [cls 53]
cells.append(md(
    "### Missing Values\n"
    "\n"
    "The -1 sentinel in `usia_domain` and `durasi_registrasi_domain` is converted to NaN. Every column with NaN gets a 0/1 indicator. Several columns with NaN are well predicted by the complete ones (for example `panjang_url` from the other URL counts), so submission 1 fills a missing value with a least-squares regression fitted on the training rows that share the row's missingness pattern: every column observed in that pattern is a predictor (the pattern submodel of Mercaldo and Blume, Biostatistics 2020). Patterns with fewer than 200 complete training rows fall back to one regression on the complete columns, and imputed values are clipped to the training range. Submission 2 uses the training median. C4.5 and Naive Bayes keep NaN instead, since both handle it natively."
))

# [cls 54]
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

# [cls 55]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Treating -1 as a real age costs 0.0007 AUC (significant in paired folds), so the sentinel is mapped to NaN. The indicators themselves are neutral, as the equal NaN rates in both classes predicted. They are kept because they cost nothing and protect against a different NaN pattern in the test set.\n"
    "\n"
    "> The imputed value recovers much of the hidden one where the median recovers none. In the additive model this is worth only about 0.0001 AUC, but with the pairwise products it adds 0.0002 (significant in paired folds): a product of a median-filled value with another column is a fake interaction, while an imputed value keeps the product close to its true value."
))

# [cls 56]
cells.append(md(
    "### Duplicates\n"
    "\n"
    "Exact duplicates are checked on the full feature vector. Near duplicates are checked on the URL-structure block only, where two rows can share the same URL shape but a different label."
))

# [cls 57]
cells.append(code(
    "print('exact duplicates in train:', int(train_df[FEATURES].duplicated().sum()))\n"
    "kept, _ = drop_conflicts(X_tr, y_tr)\n"
    "print('training rows in conflicting URL-block groups:', len(X_tr) - len(kept))\n"
    "cv_table(['lr_thermo32_pairs15_a3e-3', 'lr_T32P15_clean'])"
))

# [cls 58]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> There are no exact duplicates. Only a handful of rows conflict on the URL block, and dropping them from the training folds does not change the CV score, so no rows are removed."
))

# [cls 59]
cells.append(md(
    "### Outliers\n"
    "\n"
    "Counts such as `jumlah_hyperlink` and `lalu_lintas_web` are heavily right-skewed. `log1p` is applied to the non-negative columns whose training skew exceeds 1, and winsorizing was tested as an alternative."
))

# [cls 60]
cells.append(code(
    "print('log1p columns:', len(ClsPrep().fit(X_tr).log_cols_))\n"
    "skew = X_tr[numeric].skew().sort_values(ascending=False).head(8).round(2)\n"
    "print(skew.to_dict())\n"
    "cv_table(['lr_raw_scaled', 'lr_log', 'lr_clip001', 'lr_logskew0.5'])"
))

# [cls 61]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> `log1p` lifts plain Logistic Regression from 0.9794 to 0.9820 AUC because extreme counts no longer dominate the linear score. Winsorizing on top of it and a lower skew threshold are within noise. In the final model, the thermometer code makes the shape part insensitive to outliers anyway, since it only uses quantile ranks."
))

# [cls 62]
cells.append(md(
    "### Data Errors\n"
    "\n"
    "This part checks ratios and flags against their documented ranges."
))

# [cls 63]
cells.append(code(
    "ratio_cols = [c for c in FEATURES if c.startswith('rasio_')]\n"
    "pct_cols = ['tautan_dalam_tag', 'rasio_media_internal', 'rasio_media_eksternal', 'anchor_aman']\n"
    "print('ratios outside [0, 1]:', {c: int(((train_df[c] < 0) | (train_df[c] > 1)).sum()) for c in ratio_cols if c not in pct_cols})\n"
    "print('percentages outside [0, 100]:', {c: int(((train_df[c] < 0) | (train_df[c] > 100)).sum()) for c in pct_cols})\n"
    "print('negative values outside sentinel columns:', int((train_df[[c for c in FEATURES if c not in ('usia_domain', 'durasi_registrasi_domain')]] < 0).sum().sum()))\n"
    "print('laporan_statistik values:', sorted(train_df['laporan_statistik'].unique()))"
))

# [cls 64]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> No negative value appears outside the two sentinel columns and the percentages are inside 0 to 100. `rasio_redirect_eksternal` has 143 values slightly above 1 (up to 2.0), a small jitter like rounding noise. These rows are kept unchanged: the thermometer code only uses quantile ranks, so the jitter cannot move a row by more than one bin. `laporan_statistik` takes values 0 to 3 although the dictionary calls it a flag, and it is treated as an ordinal count."
))

# [cls 65]
cells.append(md(
    "## Construct Data\n"
    "\n"
    "Construction derives attributes and transforms values for modeling."
))

# [cls 66]
cells.append(md(
    "### Attribute Construction\n"
    "\n"
    "Three kinds of attributes are added. A thermometer code $[x > q_1], \\dots, [x > q_{31}]$ over 32 training quantiles lets the linear model learn a free, monotone or nonmonotone shape per feature. With L2 on these weights, a jump between neighbouring bins is penalized, which smooths the shape. Count columns with 11 to 32 distinct values get the code too (the quantile edges collapse to their levels). The thermometer block is then multiplied by `indeks_google`, a second copy that is active only for indexed domains, so the two groups can have different shapes. Both submissions also add 30 pairwise products, chosen by Rao's score test on the residuals of the model without them (the FAST ranking of Lou et al., KDD 2013), all inside the training data. A second stage scores every product of a thermometer bit $[x_a > q_i]$ with another standardized feature $z_b$ on the residuals of the model that already has the 30 pairs, and keeps the best ones: $[x_a > q_i] \\cdot z_b$ lets the slope of $b$ change above one cut of $a$, a varying-coefficient term (Hastie and Tibshirani, JRSS-B 1993)."
))

# [cls 67]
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

# [cls 68]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Per-feature shapes give the largest gain of the whole study: one-hot bins raise AUC from 0.9820 to 0.9870, and the thermometer code adds a further 0.0005 that is significant in paired folds. Giving the low-cardinality counts a shape adds 0.0006 (round 1 had dropped their bins when it moved from 10 to 32 bins). Generic pairs of the strongest features helped by 0.0005, but most of that turns out to be conditional on `indeks_google`: once indexed and unindexed domains get separate shapes, the additive model reaches 0.9890 and the 15 generic pairs add nothing. Score-test pairs on top move the mean by about 0.0003, but with the same penalty as the other weights the gain varies too much across folds. Restricting the candidates to one index group or ranking them by stability selection makes it worse. What works is a stronger penalty on the pair block only: the same 30 pairs with eight times the L2 give 0.9898, a stable gain over both round 2 submissions. More pairs (60, 100) add nothing.\n"
    "\n"
    "> Round 4 widened the pool instead of adding more products of raw features. Products of a NaN indicator with a feature are worse, and quadrant products of two thermometer bits (two tree-like splits) add only 0.00005. Products of a thermometer bit with a feature work and keep paying as the pool grows: +0.00011 AUC with 30 products, +0.00019 with 60, +0.00027 with 100, and +0.00034 with 150 over the round 3 model, each step more than two paired standard errors, while 200 products add nothing more. The gap grows slowly with the pool (0.0064 to 0.0069)."
))

# [cls 69]
cells.append(md(
    "### Feature Scaling\n"
    "\n"
    "The raw part is standardized with the training mean and standard deviation. Thermometer columns are already 0/1, and products are formed from standardized values. The pair block and the bit x feature block are then multiplied by 0.35: a weight $w$ on $0.35x$ costs $\\alpha w^2$, which is a penalty $\\alpha / 0.35^2 \\approx 8\\alpha$ on the product itself."
))

# [cls 70]
cells.append(code(
    "Xt = best.transform(X_tr)\n"
    "raw_part = Xt[:, :len(best.cols_)]\n"
    "print('raw part train mean (max |.|):', np.abs(raw_part.mean(0)).max().round(6), '| std range:', raw_part.std(0).min().round(3), raw_part.std(0).max().round(3))"
))

# [cls 71]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Standardization puts every raw column on the same scale, so one L2 penalty treats them fairly and gradient descent gets a well-conditioned problem with step size $1/L$ from the spectral norm. Rescaling the other blocks (index-specific copy, shared thermometer, raw slopes) the same way was within noise or worse, so only the pair block gets its own strength."
))

# [cls 72]
cells.append(md(
    "### Encoding\n"
    "\n"
    "There are no categorical columns, so no one-hot encoding of categories is needed. Numeric columns are encoded for the models that need it: Logistic Regression gets the thermometer code, and Naive Bayes gets the quantile bin index as a categorical value."
))

# [cls 73]
cells.append(code(
    "nb_prep = ClsPrep(**NB_BIN_PREP, bins=10).fit(X_tr)\n"
    "print('Naive Bayes encoding example (bin index of first 3 columns, 5 rows):')\n"
    "print(nb_prep.transform(X_va)[:5, :3])\n"
    "cv_table(['nb_gauss_raw', 'nb_gauss_log', 'nb_bins10'])"
))

# [cls 74]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Encoding is what makes Naive Bayes usable here. The Gaussian assumption fails on skewed counts (AUC 0.814), log helps (0.905), and discretizing into 10 quantile bins removes the distribution assumption altogether (0.948)."
))

# [cls 75]
cells.append(md(
    "### Dimensionality Reduction\n"
    "\n"
    "PCA is fitted on the training split and evaluated with the same model, both on the raw block and on the expanded matrix."
))

# [cls 76]
cells.append(code(
    "pca_prep = ClsPrep(pca=0.99).fit(X_tr)\n"
    "print('components for 99% variance:', pca_prep.pca_.n_components_, 'of', len(pca_prep.names_))\n"
    "cv_table(['lr_log', 'lr_pca0.99', 'lr_pca20', 'lr_bins10_a1e-3', 'lr_bins10_pca50'])"
))

# [cls 77]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> PCA never helps. Twenty components lose 0.009 AUC and even 99% of the variance loses a little. PCA keeps directions of large variance, while AUC depends on a few directions that separate the classes, and the expanded 0/1 shape features lose their meaning when they are mixed. PCA is therefore not used."
))

# [cls 78]
cells.append(md(
    "## Class Balance\n"
    "\n"
    "This part covers the proportion of each class in the training data."
))

# [cls 79]
cells.append(code(
    "print(pd.Series(y_tr).value_counts(normalize=True).rename({0: 'legitimate', 1: 'phishing'}).round(4).to_dict())"
))

# [cls 80]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The classes are balanced (50/50), and AUC does not depend on the class prior, so no resampling or class weighting is applied."
))

# [cls 81]
cells.append(md(
    "## Format Data\n"
    "\n"
    "Formatting produces the structure the models read: a dense float64 NumPy matrix with no NaN for Logistic Regression, and raw arrays with NaN for C4.5 and Naive Bayes."
))

# [cls 82]
cells.append(code(
    "Xv = best.transform(X_va)\n"
    "print('LR matrix:', Xt.shape, Xt.dtype, '| NaN:', int(np.isnan(Xt).sum()), '| val:', Xv.shape)"
))

# [cls 83]
cells.append(md(
    "---\n"
    "\n"
    "# Preparation Pipeline <a name=\"6\"></a>\n"
    "\n"
    "---"
))

# [cls 84]
cells.append(md(
    "The pipeline combines the preparation steps so they run in one consistent order. `ClsPrep.fit` learns every statistic from the rows it receives, and `transform` only applies them. One pipeline per model family is used."
))

# [cls 85]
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

# [cls 86]
cells.append(md(
    "---\n"
    "\n"
    "# Modeling and Validation <a name=\"7\"></a>\n"
    "\n"
    "---"
))

# [cls 87]
cells.append(md(
    "Each subsection below belongs to one owner (`docs/TEAM.md`). An owner edits only the cells of their own subsection: replace the Kaggle model with the ported one from `src/models/`, keep the `record(...)` call so the Model Evaluation table picks it up, and fill the bonus slot.\n"
    "\n"
    "| Subsection | Owner | Tasks |\n"
    "| --- | --- | --- |\n"
    "| K-Nearest Neighbors | Riantama | KN-01, KN-02 |\n"
    "| Decision Tree Learning | Mishael | T-01 to T-05 |\n"
    "| Logistic Regression | Irghi | L-01 to L-05 |\n"
    "| Naive Bayes | Levina | B-01 to B-04 |\n"
    "| Support Vector Machine | Riantama | V-01, V-02 |\n"
    "| Cost-Sensitive Classification | Levina | C-01 |"
))

# [cls 88]
cells.append(md(
    "The target is `target` (1 phishing). The models here are implemented from scratch with NumPy and imported in section 2 from `src/kaggle/` (the Kaggle pipeline) or in each subsection from `src/models/` (the course versions). Each one is trained on the training split and scored on the validation split."
))

# [cls 89]
cells.append(md(
    "## K-Nearest Neighbors\n"
    "\n"
    "This part covers the nearest neighbor classifier and its validation."
))

# [cls 90]
cells.append(md(
    "KNN follows lectures [4] and [21]: Euclidean distance on the log-transformed, imputed, standardized features, and distance-weighted voting, so `predict_proba` is the weighted vote share. KNN suffers from irrelevant features [21], so the second variant learns one weight per feature on the training rows with diagonal Neighbourhood Components Analysis (Goldberger et al., NIPS 2004): the weights maximize the leave-one-out accuracy of a soft nearest-neighbour rule. Ties in distance break by training-row order."
))

# [cls 91]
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

# [cls 92]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Plain KNN treats all 81 standardized features alike and stays far below the linear models (about 0.970 AUC on this split). The NCA weights lift it to about 0.981, because the distance then concentrates on the columns whose neighbourhoods share a label (for example hyphens, repeated characters, the copyright flag, domain age, and web traffic). KNN still stays below Logistic Regression; its real use here is the learned metric, which the SVM below reuses in its RBF block."
))

# [cls 93]
cells.append(md(
    "### Course Version (KN-01)\n"
    "\n"
    "`KNNScratch` in `src/models/knn.py` is the lecture version [4], [21] without learned weights: Euclidean, Manhattan, or Minkowski distance on the same standardized features, majority (`uniform`) or distance-weighted (`distance`, weight $1/d$) voting, and `predict_proba` as the vote share. Neighbours at equal distance are ordered by training-row index, and a tied vote goes to the first class. $k$, the distance, and the voting are chosen on the validation split, never on the test set [4]."
))

# [cls 94]
cells.append(code(
    "from src.models.knn import KNNScratch\n"
    "\n"
    "knn_grid = pd.DataFrame([\n"
    "    dict(k=k, metric=metric, weights=w,\n"
    "         auc=roc_auc_score(y_va, KNNScratch(k=k, metric=metric, weights=w).fit(Ztr, y_tr).predict_proba(Zva)[:, 1]))\n"
    "    for k in (5, 15, 31) for metric in ('euclidean', 'manhattan') for w in ('uniform', 'distance')])\n"
    "display(knn_grid.sort_values('auc', ascending=False).head(6).round(4))\n"
    "best = knn_grid.loc[knn_grid['auc'].idxmax()]\n"
    "knn_course = KNNScratch(k=int(best['k']), metric=best['metric'], weights=best['weights']).fit(Ztr, y_tr)\n"
    "KNN_COURSE = f'KNN course (k={knn_course.k}, {knn_course.metric}, {knn_course.weights})'\n"
    "record(KNN_COURSE, knn_course.predict_proba(Zva)[:, 1])"
))

# [cls 95]
cells.append(md(
    "## Decision Tree Learning\n"
    "\n"
    "This part covers C4.5: gain ratio among attributes with at least average gain, binary thresholds for numeric attributes with the MDL correction, fractional cases for missing values, error-based pruning with confidence factor `cf`, and Laplace-corrected leaf probabilities."
))

# [cls 96]
cells.append(code(
    "_, (Ttr, Tva) = prepare('c45', X_tr, y_tr, X_va)\n"
    "for name, kw in [('C4.5 cf=0.25', {}), ('C4.5 unpruned', dict(pruning=False)), ('C4.5 cf=0.5 leaf=5', dict(cf=0.5, min_samples_leaf=5, min_samples_split=10))]:\n"
    "    tree = C45Tree(**kw).fit(Ttr, y_tr)\n"
    "    record(name, tree.predict_proba(Tva)[:, 1])\n"
    "    print(f'    nodes: {tree.n_nodes()}')"
))

# [cls 97]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Pruning shrinks the tree a lot at almost the same AUC. A single tree splits the score into a few hundred constant regions, so its ranking is coarse, and it stays about 0.02 AUC below Logistic Regression."
))

# [cls 98]
cells.append(md(
    "### Course Version and Comparison with scikit-learn (T-01 to T-04)\n"
    "\n"
    "`DecisionTreeC45` in `src/models/decision_tree.py` is the lecture version [8] to [13]: gain ratio among attributes with at least average gain [13], a binary threshold between sorted neighbouring values for numeric attributes [11], one branch per value for categorical attributes, where a value with no rows at the node becomes a leaf with the parent's majority class [8], [22], fractional cases for missing values at fit and predict time [12], and pessimistic post-pruning on the training data [10]. It runs on the same features as above (`TREE_PREP`, NaN kept, no imputation). Every phishing feature is numeric, so the empty-branch rule never applies here and the course tree gives the same probabilities as the Kaggle `C45Tree`.\n"
    "\n"
    "`DecisionTreeClassifier(criterion='entropy', ccp_alpha=...)` is the scikit-learn tree the specification asks for. It is a CART-style tree [23], not C4.5, so the two trees are not expected to match: it picks splits by information gain instead of gain ratio, makes binary splits only, sends a missing value to the one side learned at fit time instead of every branch with a fractional weight, and prunes by cost complexity instead of the pessimistic error estimate. Each course setting is paired with the scikit-learn setting closest to it: no pruning with `ccp_alpha=0`, and pruning with `ccp_alpha=0.002`, with the same minimum leaf and split sizes. *agreement* is the share of validation rows with the same predicted label. The table and the figure are saved to `output/classification/`, and the model is saved, loaded, and checked for identical predictions."
))

# [cls 99]
cells.append(code(
    "from src.models.decision_tree import DecisionTreeC45\n"
    "\n"
    "dtl_pairs = {\n"
    "    'C4.5 course, unpruned': (DecisionTreeC45(pruning=False),\n"
    "                              DecisionTreeClassifier(criterion='entropy', ccp_alpha=0.0, min_samples_leaf=2,\n"
    "                                                     min_samples_split=4, random_state=CFG.SEED)),\n"
    "    'C4.5 course, cf=0.25': (DecisionTreeC45(),\n"
    "                             DecisionTreeClassifier(criterion='entropy', ccp_alpha=0.002, min_samples_leaf=2,\n"
    "                                                    min_samples_split=4, random_state=CFG.SEED)),\n"
    "    'C4.5 course, cf=0.5 leaf=5': (DecisionTreeC45(cf=0.5, min_samples_leaf=5, min_samples_split=10),\n"
    "                                   DecisionTreeClassifier(criterion='entropy', ccp_alpha=0.002, min_samples_leaf=5,\n"
    "                                                          min_samples_split=10, random_state=CFG.SEED)),\n"
    "}\n"
    "rows = []\n"
    "for name, (ours, sk_m) in dtl_pairs.items():\n"
    "    ours.fit(Ttr, y_tr)\n"
    "    sk_m.fit(Ttr, y_tr)\n"
    "    record(name, ours.predict_proba(Tva)[:, 1])\n"
    "    agree = (ours.predict(Tva) == sk_m.predict(Tva)).mean()\n"
    "    for impl, m, nodes in [('from scratch', ours, ours.n_nodes()), ('scikit-learn', sk_m, sk_m.tree_.node_count)]:\n"
    "        p = m.predict_proba(Tva)[:, 1]\n"
    "        rows.append(dict(model=name, implementation=impl, auc=roc_auc_score(y_va, p), acc=accuracy_score(y_va, p >= 0.5),\n"
    "                         f1=f1_score(y_va, p >= 0.5), nodes=nodes, agreement=agree))\n"
    "# the course tree must reproduce the Kaggle C45Tree run above (same features, no categorical attributes)\n"
    "print('same probabilities as the Kaggle C4.5 cf=0.25:',\n"
    "      np.allclose(results['C4.5 course, cf=0.25']['proba'], results['C4.5 cf=0.25']['proba']))\n"
    "dtl_cmp = pd.DataFrame(rows)\n"
    "dtl_cmp.to_csv(CFG.FIG_DIR / 'c45_sklearn_comparison.csv', index=False)\n"
    "display(dtl_cmp.round(4))\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "names = list(dtl_pairs)\n"
    "x = np.arange(len(names))\n"
    "for ax, col, label in [(axes[0], 'auc', 'validation AUC'), (axes[1], 'nodes', 'number of nodes')]:\n"
    "    for off, impl, color in [(-0.2, 'from scratch', CFG.SCRATCH), (0.2, 'scikit-learn', CFG.SKLEARN)]:\n"
    "        vals = dtl_cmp[dtl_cmp.implementation == impl].set_index('model').loc[names, col]\n"
    "        bars = ax.bar(x + off, vals, width=0.4, color=color, label=impl)\n"
    "        ax.bar_label(bars, fmt='%.4f' if col == 'auc' else '%d', fontsize=9)\n"
    "    ax.set_xticks(x, [n.replace('C4.5 course, ', '') for n in names])\n"
    "    ax.set_ylabel(label)\n"
    "axes[0].set_ylim(max(0.5, dtl_cmp.auc.min() - 0.02), 1.0)\n"
    "axes[0].set_title('Decision tree: validation AUC')\n"
    "axes[1].set_title('Decision tree: tree size')\n"
    "axes[0].legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'c45_sklearn_comparison.png'); plt.show()\n"
    "\n"
    "dtl_course = dtl_pairs['C4.5 course, cf=0.25'][0]\n"
    "path = CFG.MODEL_DIR / 'classification_c45_course.pkl'\n"
    "dtl_course.save(path)\n"
    "same = np.array_equal(DecisionTreeC45.load(path).predict_proba(Tva), dtl_course.predict_proba(Tva))\n"
    "print(f'c45_course -> {path.name}  identical predictions: {same}')"
))

# [cls 100]
cells.append(md(
    "### Bonus: Tree Image with Top-N Branches\n"
    "\n"
    "> **Owner:** Mishael (T-05). Code in `src/viz/tree_plot.py`; the images are saved to `output/classification/`.\n"
    "\n"
    "`plot_tree(model, top_n, path)` draws the `top_n` splits that carry the most training weight. They are chosen best-first from the root, so the drawing is always one connected tree; a child that is not drawn appears as a dashed box with the size and majority class of its subtree. Following `docs/DESIGN.md`, splits are rectangles and leaves are ellipses coloured by class (green legitimate, red phishing, darker when purer). Each edge shows the threshold and, in brackets, the share of training weight that went down that branch, which is also the weight a row with a missing value gets on that branch [12]. The pruned course tree from above is drawn with two values of `top_n`, and the thresholds are in the original units because `TREE_PREP` neither logs nor scales."
))

# [cls 101]
cells.append(code(
    "from IPython.display import Image\n"
    "from src.viz.tree_plot import plot_tree\n"
    "\n"
    "tprep, _ = prepare('c45', X_tr, y_tr)  # same features as Ttr, kept for the column names\n"
    "for n in (5, 15):\n"
    "    path = CFG.FIG_DIR / f'c45_tree_top{n}.png'\n"
    "    shown = plot_tree(dtl_course, n, path, feature_names=tprep.names_, class_names=['legitimate', 'phishing'])\n"
    "    print(f'top_n = {n}: {shown} of the splits drawn -> {path.name}')\n"
    "    display(Image(filename=str(path)))"
))

# [cls 102]
cells.append(md(
    "## Logistic Regression\n"
    "\n"
    "This part covers the model with L1, L2, and Elastic Net regularization. The loss is the mean log-loss plus $\\alpha\\left(\\rho\\lVert w\\rVert_1 + \\tfrac{1-\\rho}{2}\\lVert w\\rVert_2^2\\right)$ and the bias is never penalized. L1 is applied with the proximal soft-threshold step, and Nesterov momentum with adaptive restart speeds up batch gradient descent."
))

# [cls 103]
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

# [cls 104]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> All three penalties reach almost the same validation AUC (0.9888 to 0.9898). L1 sets 71% of the weights to exactly zero, which gives piecewise-constant shapes, the elastic net with 5% L1 sets 27% to zero, and L2 keeps every weight and gives smooth shapes. In repeated CV a large L1 share loses (0.98672 for an elastic net with half L1 against 0.98719 for L2 on 20 thermometer bins), but a 5% L1 share on the round 4 features matches L2 (0.99056 against 0.99053) with a smaller train-validation gap, so the first submission uses it and the second keeps L2."
))

# [cls 105]
cells.append(md(
    "### Course Version and Comparison with scikit-learn (L-01 to L-03)\n"
    "\n"
    "`LogisticRegressionScratch` in `src/models/logistic_regression.py` implements the lecture version [15], [16] (Stochastic Gradient Ascent over rows shuffled with a fixed seed, predicting class 1 when $p \\ge 0.5$) alongside L1 (Tibshirani 1996, via ISTA proximal soft-thresholding, Beck & Teboulle 2009), L2 (le Cessie & van Houwelingen 1992), and Elastic Net (Zou & Hastie 2005) regularization, with the bias term never penalized.\n"
    "\n"
    "Because the data loss is the mean log-loss, setting scikit-learn's `C = 1 / (n * alpha)` aligns the exact objective with `LogisticRegression`. Below we compare all four penalty settings (including the lecture SGA baseline) on the same `(Ltr, Lva)` split, verify that the `nesterov` mode reproduces the Kaggle `LogisticRegressionGD` probabilities, and check that `save()` / `load()` returns identical predictions."
))

# [cls 106]
cells.append(code(
    "from src.models.logistic_regression import LogisticRegressionScratch\n"
    "\n"
    "n_lr = len(y_tr)\n"
    "lr_pairs = {\n"
    "    'SGA lecture (no penalty)': (\n"
    "        LogisticRegressionScratch(penalty=None, optimizer='sga', n_iter=40, random_state=CFG.SEED),\n"
    "        LogisticRegression(penalty=None, max_iter=5000, random_state=CFG.SEED),\n"
    "    ),\n"
    "    'L2 (alpha 3e-3)': (\n"
    "        LogisticRegressionScratch(penalty='l2', alpha=3e-3, optimizer='nesterov', n_iter=20000, random_state=CFG.SEED),\n"
    "        LogisticRegression(penalty='l2', C=1.0 / (n_lr * 3e-3), max_iter=5000, random_state=CFG.SEED),\n"
    "    ),\n"
    "    'L1 (alpha 3e-4)': (\n"
    "        LogisticRegressionScratch(penalty='l1', alpha=3e-4, optimizer='nesterov', n_iter=20000, random_state=CFG.SEED),\n"
    "        LogisticRegression(penalty='l1', C=1.0 / (n_lr * 3e-4), solver='saga', max_iter=5000, random_state=CFG.SEED),\n"
    "    ),\n"
    "    'Elastic Net (alpha 3e-3, 5% L1)': (\n"
    "        LogisticRegressionScratch(penalty='elasticnet', alpha=3e-3, l1_ratio=0.05, optimizer='nesterov',\n"
    "                                  n_iter=20000, random_state=CFG.SEED),\n"
    "        LogisticRegression(penalty='elasticnet', C=1.0 / (n_lr * 3e-3), l1_ratio=0.05, solver='saga',\n"
    "                           max_iter=5000, random_state=CFG.SEED),\n"
    "    ),\n"
    "}\n"
    "\n"
    "lr_rows = []\n"
    "for name, (ours, sk_m) in lr_pairs.items():\n"
    "    ours.fit(Ltr, y_tr)\n"
    "    sk_m.fit(Ltr, y_tr)\n"
    "    record(f'LR course, {name}', ours.predict_proba(Lva)[:, 1])\n"
    "    agree = (ours.predict(Lva) == sk_m.predict(Lva)).mean()\n"
    "    for impl, m, zeros in [\n"
    "        ('from scratch', ours, int((ours.coef_ == 0).sum())),\n"
    "        ('scikit-learn', sk_m, int((sk_m.coef_.ravel() == 0).sum())),\n"
    "    ]:\n"
    "        p = m.predict_proba(Lva)[:, 1]\n"
    "        lr_rows.append(dict(\n"
    "            model=name,\n"
    "            implementation=impl,\n"
    "            auc=roc_auc_score(y_va, p),\n"
    "            acc=accuracy_score(y_va, p >= 0.5),\n"
    "            f1=f1_score(y_va, p >= 0.5),\n"
    "            zero_weights=zeros,\n"
    "            agreement=agree,\n"
    "        ))\n"
    "\n"
    "print('same probabilities as Kaggle LR L2 (alpha 3e-3):',\n"
    "      np.allclose(results['LR course, L2 (alpha 3e-3)']['proba'], results['LR L2 (alpha 3e-3)']['proba']))\n"
    "\n"
    "lr_cmp = pd.DataFrame(lr_rows)\n"
    "lr_cmp.to_csv(CFG.FIG_DIR / 'logreg_sklearn_comparison.csv', index=False)\n"
    "display(lr_cmp.round(4))\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='#FFFFFF')\n"
    "names = list(lr_pairs)\n"
    "short_labels = ['SGA\\n(None)', 'L2\\n(3e-3)', 'L1\\n(3e-4)', 'Elastic Net\\n(3e-3, 5%)']\n"
    "x = np.arange(len(names))\n"
    "for ax, col, ylabel, title_txt in [\n"
    "    (axes[0], 'auc', 'Validation AUC', 'Logistic Regression: validation AUC'),\n"
    "    (axes[1], 'f1', 'Validation F1', 'Logistic Regression: validation F1'),\n"
    "]:\n"
    "    ax.set_facecolor('#FFFFFF')\n"
    "    ax.spines['top'].set_visible(False)\n"
    "    ax.spines['right'].set_visible(False)\n"
    "    ax.grid(axis='y', color='#E2E8F0', linewidth=0.7)\n"
    "    for off, impl, color in [(-0.2, 'from scratch', CFG.SCRATCH), (0.2, 'scikit-learn', CFG.SKLEARN)]:\n"
    "        vals = lr_cmp[lr_cmp.implementation == impl].set_index('model').loc[names, col]\n"
    "        bars = ax.bar(x + off, vals, width=0.38, color=color, label=impl, zorder=3)\n"
    "        ax.bar_label(bars, fmt='%.4f', fontsize=8.5, padding=2)\n"
    "    ax.set_xticks(x, short_labels)\n"
    "    ax.set_ylabel(ylabel)\n"
    "    ax.set_ylim(max(0.5, lr_cmp[col].min() - 0.03), 1.005)\n"
    "    ax.set_title(title_txt)\n"
    "axes[0].legend(frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0')\n"
    "fig.tight_layout()\n"
    "fig.savefig(CFG.FIG_DIR / 'logreg_sklearn_comparison.png', dpi=150)\n"
    "plt.show()\n"
    "\n"
    "lr_course = lr_pairs['Elastic Net (alpha 3e-3, 5% L1)'][0]\n"
    "lr_path = CFG.MODEL_DIR / 'classification_logreg_course.pkl'\n"
    "lr_course.save(lr_path)\n"
    "same_lr = np.array_equal(LogisticRegressionScratch.load(lr_path).predict_proba(Lva), lr_course.predict_proba(Lva))\n"
    "print(f'logreg_course -> {lr_path.name}  identical predictions: {same_lr}')"
))

# [cls 107]
cells.append(md(
    "### Bonus: Log-Loss Contour and Trajectory Video\n"
    "\n"
    "> **Owner:** Irghi (L-04). Code in `src/viz/logloss_video.py`; save the video to `output/classification/`.\n"
    "\n"
    "`make_loss_video(model, X, y, path)` renders the exact 2D log-loss contour surface over $(\\theta_0, \\theta_1)$ alongside the parameter trajectory during training and a synchronized training-objective curve. To make the contour surface exact and interpretable, we fit a 1-feature `LogisticRegressionScratch` on the single most discriminative standardized feature in `Ltr` (largest absolute correlation with `y_tr`), starting from a clear off-minimum point so the full descent path toward the minimum is visible."
))

# [cls 108]
cells.append(code(
    "from IPython.display import HTML, Image\n"
    "from src.viz.logloss_video import _resolve_ffmpeg, make_loss_video\n"
    "\n"
    "# Select the single most informative feature in Ltr for an exact 2D (theta_0, theta_1) contour\n"
    "lr_prep, _ = prepare('lr', X_tr, y_tr)\n"
    "corrs = np.abs(np.corrcoef(Ltr.T, y_tr)[:-1, -1])\n"
    "top_feat_idx = int(np.nanargmax(corrs))\n"
    "top_feat_name = lr_prep.names_[top_feat_idx] if hasattr(lr_prep, 'names_') and top_feat_idx < len(lr_prep.names_) else f'x{top_feat_idx}'\n"
    "X_1d = Ltr[:, [top_feat_idx]]\n"
    "\n"
    "lr_1d = LogisticRegressionScratch(\n"
    "    penalty='l2', alpha=3e-3, optimizer='adam', lr=0.08, n_iter=150, tol=0.0, record_params=True, random_state=CFG.SEED\n"
    ").fit(X_1d, y_tr, init_params=[-2.0, -1.8])\n"
    "\n"
    "vid_ext = 'mp4' if _resolve_ffmpeg() else 'gif'\n"
    "vid_path = CFG.FIG_DIR / f'logreg_loss_contour.{vid_ext}'\n"
    "vid_info = make_loss_video(\n"
    "    lr_1d, X_1d, y_tr, vid_path,\n"
    "    feature_name=top_feat_name,\n"
    "    fps=20, max_frames=90, dpi=150,\n"
    "    title=f'Logistic Regression (Adam) log-loss contour on {top_feat_name}',\n"
    ")\n"
    "print('Video saved:', vid_info)\n"
    "if vid_ext == 'mp4':\n"
    "    display(HTML(f'<video controls width=\"840\" src=\"{vid_path.as_posix()}\"></video>'))\n"
    "else:\n"
    "    display(Image(filename=str(vid_path)))"
))

# [cls 109]
cells.append(md(
    "### Bonus: Optimization Algorithm for Logistic Regression\n"
    "\n"
    "> **Owner:** Irghi (L-05). Explain the method and cite its reference; methods taught in class earn nothing.\n"
    "\n"
    "**Adam (Adaptive Moment Estimation)** — D. P. Kingma & J. Ba, *\"Adam: A Method for Stochastic Optimization\"*, ICLR 2015 (arXiv:1412.6980), with diagonal proximal soft-thresholding for L1/Elastic Net (N. Parikh & S. Boyd, *\"Proximal Algorithms\"*, Foundations and Trends in Optimization 1(3), 2014). Adam is not in the lecture list (`docs/CONSTRAINT.md` section 6, Q-02).\n"
    "\n"
    "Unlike plain gradient descent or lecture Stochastic Gradient Ascent [16], which apply one global learning rate to every parameter, Adam tracks bias-corrected exponential moving averages of the gradient ($m_t$) and squared gradient ($v_t$) per coordinate, scaling each parameter step by $\\eta / (\\sqrt{\\hat{v}_t} + \\epsilon)$. This adapts to features with different curvatures and converges much faster within the same iteration budget. Below we compare **SGA (lecture [16])**, **Plain Batch GD**, **Adam (L-05)**, and **Nesterov / FISTA** on the same `(Ltr, Lva)` split and L2 objective (`alpha = 3e-3`)."
))

# [cls 110]
cells.append(code(
    "opt_budget = 250\n"
    "opt_configs = {\n"
    "    'SGA (lecture [16])': LogisticRegressionScratch(penalty='l2', alpha=3e-3, optimizer='sga', n_iter=opt_budget, tol=0.0, random_state=CFG.SEED),\n"
    "    'Plain Batch GD': LogisticRegressionScratch(penalty='l2', alpha=3e-3, optimizer='gd', n_iter=opt_budget, tol=0.0, random_state=CFG.SEED),\n"
    "    'Adam (Kingma & Ba 2015)': LogisticRegressionScratch(penalty='l2', alpha=3e-3, optimizer='adam', lr=0.05, n_iter=opt_budget, tol=0.0, random_state=CFG.SEED),\n"
    "    'Nesterov / FISTA (ref)': LogisticRegressionScratch(penalty='l2', alpha=3e-3, optimizer='nesterov', n_iter=opt_budget, tol=0.0, random_state=CFG.SEED),\n"
    "}\n"
    "\n"
    "opt_rows = []\n"
    "for name, m in opt_configs.items():\n"
    "    m.fit(Ltr, y_tr)\n"
    "    p = m.predict_proba(Lva)[:, 1]\n"
    "    opt_rows.append(dict(\n"
    "        optimizer=name,\n"
    "        iterations=m.n_iter_,\n"
    "        start_loss=m.history_[0],\n"
    "        final_loss=m.history_[-1],\n"
    "        val_auc=roc_auc_score(y_va, p),\n"
    "        val_acc=accuracy_score(y_va, p >= 0.5),\n"
    "    ))\n"
    "\n"
    "opt_df = pd.DataFrame(opt_rows)\n"
    "display(opt_df.round(5))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 5), facecolor='#FFFFFF')\n"
    "ax.set_facecolor('#FFFFFF')\n"
    "ax.spines['top'].set_visible(False)\n"
    "ax.spines['right'].set_visible(False)\n"
    "ax.grid(axis='y', color='#E2E8F0', linewidth=0.7)\n"
    "\n"
    "styles = {\n"
    "    'SGA (lecture [16])': dict(color='#94A3B8', linestyle=':', linewidth=1.6),\n"
    "    'Plain Batch GD': dict(color='#64748B', linestyle='--', linewidth=1.8),\n"
    "    'Adam (Kingma & Ba 2015)': dict(color=CFG.SCRATCH, linestyle='-', linewidth=2.4),\n"
    "    'Nesterov / FISTA (ref)': dict(color=CFG.SKLEARN, linestyle='-.', linewidth=1.7),\n"
    "}\n"
    "for name, m in opt_configs.items():\n"
    "    ax.plot(np.arange(1, len(m.history_) + 1), m.history_, label=name, **styles[name])\n"
    "\n"
    "ax.set_yscale('log')\n"
    "ax.set_xlabel('Iteration / epoch')\n"
    "ax.set_ylabel('Penalized log-loss (L2, alpha = 3e-3)')\n"
    "ax.set_title('Logistic Regression optimizer comparison (L-05)')\n"
    "ax.legend(frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0')\n"
    "fig.tight_layout()\n"
    "fig.savefig(CFG.FIG_DIR / 'logreg_optimizer_adam.png', dpi=150)\n"
    "plt.show()"
))

# [cls 111]
cells.append(md(
    "## Naive Bayes\n"
    "\n"
    "This part covers Naive Bayes (owner Levina, B-01 and B-02). `NaiveBayesScratch` in `src/models/naive_bayes.py` is the lecture version [5], where the class is the only parent of every feature:\n"
    "\n"
    "$$v_{NB} = \\arg\\max_{v} \\; P(v) \\prod_i P(a_i \\mid v), \\qquad P(v) = \\frac{n_v}{N}, \\qquad P(a \\mid v) = \\frac{n_{a,v} + \\alpha}{n_v + \\alpha\\,|V_i|}$$\n"
    "\n"
    "$\\alpha = 1$ is the Laplace smoothing of the lecture (+1 per count, $|V_i|$ the number of values of feature $i$), so no probability is zero. A numeric input gets a Gaussian likelihood $\\mathcal{N}(a; \\mu_v, \\sigma_v^2)$ instead, which is not in the slides (John and Langley, UAI 1995). The product is computed as a sum of logs, so it does not underflow, and a missing value drops out of the product (it is not counted at fit time either). Two inputs are tried: the 10 quantile-bin indices of every feature (categorical) and the log1p, standardized raw features (Gaussian)."
))

# [cls 112]
cells.append(code(
    "from src.models.naive_bayes import NaiveBayesScratch\n"
    "\n"
    "_, (Ntr, Nva) = prepare('nb', X_tr, y_tr, X_va)\n"
    "nb_cat = NaiveBayesScratch(categorical_features=list(range(Ntr.shape[1])), alpha=1.0).fit(Ntr, y_tr)\n"
    "record('NB categorical (10 bins)', nb_cat.predict_proba(Nva)[:, 1])\n"
    "gprep = ClsPrep(nan_ind=False, impute='none').fit(X_tr)\n"
    "nb_gauss = NaiveBayesScratch().fit(gprep.transform(X_tr), y_tr)\n"
    "record('NB Gaussian (log1p)', nb_gauss.predict_proba(gprep.transform(X_va))[:, 1])"
))

# [cls 113]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Discretized Naive Bayes beats the Gaussian version but stays far below the other two models. The URL-length features are strongly correlated, and Naive Bayes counts their shared evidence several times, which pushes probabilities to the extremes and blurs the ranking."
))

# [cls 114]
cells.append(md(
    "### Course Version: Lecture Example (B-01)\n"
    "\n"
    "The Play Tennis example of lecture [5] checks the counting. For the query (Sunny, Cool, High, Strong) the slide gives $P(\\text{yes}) \\prod_i P(a_i \\mid \\text{yes}) = 0.0053$ and $P(\\text{no}) \\prod_i P(a_i \\mid \\text{no}) = 0.0206$ without smoothing, so the answer is *no*. The same query is repeated with Laplace smoothing ($\\alpha = 1$), and with an outlook value that never appears in training."
))

# [cls 115]
cells.append(code(
    "play_tennis = pd.DataFrame([\n"
    "    ('Sunny', 'Hot', 'High', 'Weak', 'No'), ('Sunny', 'Hot', 'High', 'Strong', 'No'),\n"
    "    ('Overcast', 'Hot', 'High', 'Weak', 'Yes'), ('Rain', 'Mild', 'High', 'Weak', 'Yes'),\n"
    "    ('Rain', 'Cool', 'Normal', 'Weak', 'Yes'), ('Rain', 'Cool', 'Normal', 'Strong', 'No'),\n"
    "    ('Overcast', 'Cool', 'Normal', 'Strong', 'Yes'), ('Sunny', 'Mild', 'High', 'Weak', 'No'),\n"
    "    ('Sunny', 'Cool', 'Normal', 'Weak', 'Yes'), ('Rain', 'Mild', 'Normal', 'Weak', 'Yes'),\n"
    "    ('Sunny', 'Mild', 'Normal', 'Strong', 'Yes'), ('Overcast', 'Mild', 'High', 'Strong', 'Yes'),\n"
    "    ('Overcast', 'Hot', 'Normal', 'Weak', 'Yes'), ('Rain', 'Mild', 'High', 'Strong', 'No'),\n"
    "], columns=['outlook', 'temperature', 'humidity', 'wind', 'play'])\n"
    "X_pt, y_pt = play_tennis.drop(columns='play').to_numpy(dtype=object), play_tennis['play'].to_numpy()\n"
    "\n"
    "rows = []\n"
    "for alpha in (0, 1):\n"
    "    m = NaiveBayesScratch(categorical_features=[0, 1, 2, 3], alpha=alpha).fit(X_pt, y_pt)\n"
    "    for q in (['Sunny', 'Cool', 'High', 'Strong'], ['Snow', 'Cool', 'High', 'Strong']):\n"
    "        query = np.array([q], dtype=object)\n"
    "        joint = np.exp(m.joint_log_likelihood(query))[0]\n"
    "        rows.append({'alpha': alpha, 'query': ', '.join(q),\n"
    "                     **{f'P({c}) x prod P(a|{c})': round(v, 4) for c, v in zip(m.classes_, joint)},\n"
    "                     'P(Yes | query)': round(m.predict_proba(query)[0, 1], 4), 'prediction': m.predict(query)[0]})\n"
    "display(pd.DataFrame(rows))"
))

# [cls 116]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Without smoothing the joint values are exactly the slide's 0.0053 (yes) and 0.0206 (no), so the counts and the product are right. Laplace smoothing moves them to 0.0071 and 0.0182 but keeps the answer *no*. The unseen outlook *Snow* has count 0 in both classes: with $\\alpha = 1$ it gets $1 / (n_v + 3)$ instead of zero, and with $\\alpha = 0$ it is skipped, since it says nothing about the class."
))

# [cls 117]
cells.append(md(
    "### Comparison with scikit-learn and Save/Load (B-02)\n"
    "\n"
    "`CategoricalNB(alpha=1)` and `GaussianNB()` estimate the same quantities, but they do not accept missing values. Both implementations therefore get the same filled input here: a missing bin index becomes its own category, and a missing Gaussian input becomes 0, the training mean after standardization. Categories are coded $0 \\dots |V_i| - 1$ from the training values of each column, because `CategoricalNB` takes $|V_i|$ from the largest code. *agreement* is the share of validation rows with the same predicted label, and *max |Δp|* the largest probability difference. The section above keeps the native handling of our model (a missing value drops out of the product). The fitted `nb_cat` is saved and loaded in *Saving and Loading Models*."
))

# [cls 118]
cells.append(code(
    "def nb_codes(A_fit, *others):\n"
    "    # missing -> its own category; each column's training values become 0 .. |V| - 1\n"
    "    A_fit, others = np.nan_to_num(A_fit, nan=-1.0), [np.nan_to_num(o, nan=-1.0) for o in others]\n"
    "    out = [np.empty(A_fit.shape, int)] + [np.empty(o.shape, int) for o in others]\n"
    "    unseen = 0\n"
    "    for j in range(A_fit.shape[1]):\n"
    "        vals = np.unique(A_fit[:, j])\n"
    "        for A, B in zip([A_fit] + others, out):\n"
    "            pos = np.clip(np.searchsorted(vals, A[:, j]), 0, len(vals) - 1)\n"
    "            unseen += int(np.sum(vals[pos] != A[:, j]))\n"
    "            B[:, j] = pos\n"
    "    return out, unseen\n"
    "\n"
    "(Ctr, Cva), n_unseen = nb_codes(Ntr, Nva)\n"
    "print('validation bin values not seen in training:', n_unseen)\n"
    "Gtr, Gva = (np.nan_to_num(gprep.transform(A), nan=0.0) for A in (X_tr, X_va))\n"
    "nb_pairs = {\n"
    "    'NB categorical (10 bins)': (NaiveBayesScratch(categorical_features=list(range(Ctr.shape[1])), alpha=1.0),\n"
    "                                 CategoricalNB(alpha=1.0), Ctr, Cva),\n"
    "    'NB Gaussian (log1p)': (NaiveBayesScratch(), GaussianNB(), Gtr, Gva),\n"
    "}\n"
    "rows = []\n"
    "for name, (ours, sk_m, A_tr, A_va) in nb_pairs.items():\n"
    "    p_ours, p_sk = ours.fit(A_tr, y_tr).predict_proba(A_va)[:, 1], sk_m.fit(A_tr, y_tr).predict_proba(A_va)[:, 1]\n"
    "    agree, gap = np.mean((p_ours >= 0.5) == (p_sk >= 0.5)), np.max(np.abs(p_ours - p_sk))\n"
    "    for impl, p in (('from scratch', p_ours), ('scikit-learn', p_sk)):\n"
    "        rows.append(dict(model=name, implementation=impl, auc=roc_auc_score(y_va, p), acc=accuracy_score(y_va, p >= 0.5),\n"
    "                         f1=f1_score(y_va, p >= 0.5), agreement=agree, max_abs_dp=gap))\n"
    "nb_cmp = pd.DataFrame(rows)\n"
    "nb_cmp.to_csv(CFG.FIG_DIR / 'nb_sklearn_comparison.csv', index=False)\n"
    "display(nb_cmp.round(4))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "names = list(nb_pairs)\n"
    "x = np.arange(len(names))\n"
    "for off, impl, color in [(-0.2, 'from scratch', CFG.SCRATCH), (0.2, 'scikit-learn', CFG.SKLEARN)]:\n"
    "    vals = nb_cmp[nb_cmp.implementation == impl].set_index('model').loc[names, 'auc']\n"
    "    bars = ax.bar(x + off, vals, width=0.4, color=color, label=impl)\n"
    "    ax.bar_label(bars, fmt='%.4f', fontsize=9)\n"
    "ax.set_xticks(x, names)\n"
    "ax.set_ylim(0.75, 1.0); ax.set_ylabel('validation AUC'); ax.set_title('Naive Bayes: from scratch vs scikit-learn')\n"
    "ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'nb_sklearn_comparison.png'); plt.show()"
))

# [cls 119]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> On the same filled input the two implementations give the same probabilities up to rounding, so the counts, the Laplace smoothing, and the Gaussian estimates match scikit-learn. The only difference in the main results comes from missing values: ours drops a missing feature from the product, while scikit-learn needs a filled value."
))

# [B-03 116]
cells.append(md(
    "### Bonus: Feature-Class Graph\n"
    "\n"
    "> **Owner:** Levina (B-03). Code in `src/viz/nb_graph.py`; the image is saved to `output/classification/nb_graph.png`.\n"
    "\n"
    "Naive Bayes is the simplest Bayesian network [5]. The class is the only parent of every feature, and there are no edges between features, because they are assumed independent given the class. `plot_nb_graph(model, feature_names, path, top_n)` draws this structure for the fitted 10-bin model: the class node (ellipse) in the centre and an arrow to each feature node (rectangle).\n"
    "\n"
    "Each arrow's width is the mutual information $I(A_i; C)$ between the feature and the class under the fitted model, computed from the stored counts (Cover and Thomas, *Elements of Information Theory*, section 2.4). `top_n` keeps the most informative features, so the image stays readable. Dashed grey lines join drawn features whose within-class correlation is at least 0.8. These are dependencies the network does not have, and they are where Naive Bayes counts the same evidence twice."
))

# [B-03 117]
cells.append(code(
    "from IPython.display import Image\n"
    "from src.viz.nb_graph import plot_nb_graph\n"
    "\n"
    "nb_prep, _ = prepare('nb', X_tr, y_tr)\n"
    "nb_names = [n.removeprefix('bin_') for n in nb_prep.names_]\n"
    "assert len(nb_names) == Ntr.shape[1]\n"
    "graph = plot_nb_graph(nb_cat, nb_names, CFG.FIG_DIR / 'nb_graph.png', top_n=20, X=Ntr, y=y_tr,\n"
    "                      corr_threshold=0.8, class_name='target (1 = phishing)')\n"
    "display(pd.DataFrame({'feature': graph['features'], 'I(feature; class), bit': graph['mutual_information']}).round(4))\n"
    "print(f\"{len(graph['dependent_pairs'])} strongly dependent pairs among the drawn features:\")\n"
    "for a, b, r in sorted(graph['dependent_pairs'], key=lambda t: -abs(t[2]))[:10]:\n"
    "    print(f'    {a} - {b}: {r:+.2f}')\n"
    "display(Image(filename=str(CFG.FIG_DIR / 'nb_graph.png'), width=800))"
))

# [B-03 118]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The arrows show which features carry most of the class information on their own. The dashed lines show that several of them are strongly correlated with each other inside each class. Naive Bayes multiplies their likelihoods as if they were independent, so the shared evidence is counted more than once. That pushes the probabilities toward 0 and 1, which is why this model ranks below Logistic Regression and the SVM. The B-04 optimizer below targets exactly this by learning a weight per feature."
))

# [B-04 118]
cells.append(md(
    "### Bonus: Optimization Algorithm for Naive Bayes\n"
    "\n"
    "> **Owner:** Levina (B-04). Code in `src/models/weighted_naive_bayes.py`. The method is not on the taught list (`docs/CONSTRAINT.md` section 6, Q-02).\n"
    "\n"
    "**Problem.** Naive Bayes multiplies the likelihoods of all features as if they were independent given the class. Many URL features are strongly correlated (see the graph above), so the same evidence is counted several times. The probabilities are pushed toward 0 and 1, and the ranking suffers.\n"
    "\n"
    "**Model: attribute-weighted Naive Bayes, WANBIA-CLL** (N. A. Zaidi, J. Cerquides, M. J. Carman, G. I. Webb, \"Alleviating Naive Bayes Attribute Independence Assumption by Attribute Weighting\", *JMLR* 14, 2013). Each feature gets a weight $w_i > 0$:\n"
    "\n"
    "$$\\log P(c \\mid x) = \\log P(c) + \\sum_i w_i \\log P(x_i \\mid c) - \\log Z(x)$$\n"
    "\n"
    "$w_i = 1$ is ordinary Naive Bayes. $P(c)$ and $P(x_i \\mid c)$ are counted with Laplace smoothing exactly as before, and only the weights are optimized. They minimize the negative conditional log-likelihood of the training labels, $f(u) = -\\frac{1}{n}\\sum_r \\log P(y_r \\mid x_r) + \\frac{\\lambda}{2}\\lVert u \\rVert^2$ with $w = e^{u}$. The exponent keeps every weight positive, and the penalty ($\\lambda = 10^{-3}$) pulls the weights toward 1. A group of correlated features can then share its weight, so its evidence is counted about once.\n"
    "\n"
    "**Optimizer: L-BFGS** (D. C. Liu and J. Nocedal, \"On the Limited Memory BFGS Method for Large Scale Optimization\", *Mathematical Programming* 45, 1989; J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., 2006, algorithms 7.4 and 7.5). Gradient descent steps along $-\\nabla f$, which zig-zags when the features are correlated, because the objective is then a long, narrow valley. L-BFGS keeps the last $m = 10$ pairs $s_k = u_{k+1} - u_k$ and $y_k = \\nabla f_{k+1} - \\nabla f_k$ and uses them in the two-loop recursion to approximate the inverse Hessian. Its step $-H_k \\nabla f$ follows the curvature of the valley, at the cost of $O(m\\,d)$ memory instead of the $O(d^2)$ of full BFGS. Both optimizers use the same backtracking line search with the Armijo condition (Nocedal and Wright, algorithm 3.1), so only the search direction differs. The baseline is the same gradient descent, which is taught in class."
))

# [B-04 119]
cells.append(code(
    "from sklearn.metrics import log_loss\n"
    "from src.models.weighted_naive_bayes import WeightedNaiveBayes\n"
    "\n"
    "nb_prep_w, _ = prepare('nb', X_tr, y_tr)\n"
    "nb_feat = np.array([n.removeprefix('bin_') for n in nb_prep_w.names_])\n"
    "cat_idx = list(range(Ntr.shape[1]))\n"
    "nb_opt = {'L-BFGS (Liu and Nocedal 1989)': 'lbfgs', 'gradient descent (baseline)': 'gd'}\n"
    "opt_rows = [dict(model='Naive Bayes (w = 1)', iterations=0, function_evals=0, objective=np.nan,\n"
    "                 auc=roc_auc_score(y_va, nb_cat.predict_proba(Nva)[:, 1]),\n"
    "                 log_loss=log_loss(y_va, nb_cat.predict_proba(Nva)[:, 1]),\n"
    "                 acc=accuracy_score(y_va, nb_cat.predict(Nva)), seconds=np.nan)]\n"
    "for name, opt in nb_opt.items():\n"
    "    t0 = time.time()\n"
    "    m = WeightedNaiveBayes(categorical_features=cat_idx, lam=1e-3, optimizer=opt, max_iter=200).fit(Ntr, y_tr)\n"
    "    nb_opt[name] = m\n"
    "    p = m.predict_proba(Nva)[:, 1]\n"
    "    opt_rows.append(dict(model=f'weighted NB, {name}', iterations=m.n_iter_, function_evals=m.n_eval_,\n"
    "                         objective=m.history_[-1], auc=roc_auc_score(y_va, p), log_loss=log_loss(y_va, p),\n"
    "                         acc=accuracy_score(y_va, p >= 0.5), seconds=time.time() - t0))\n"
    "nb_opt_table = pd.DataFrame(opt_rows)\n"
    "nb_opt_table.to_csv(CFG.FIG_DIR / 'nb_optimizer_lbfgs.csv', index=False)\n"
    "display(nb_opt_table.round(5))\n"
    "wnb = nb_opt['L-BFGS (Liu and Nocedal 1989)']\n"
    "record('NB weighted (L-BFGS)', wnb.predict_proba(Nva)[:, 1])\n"
    "\n"
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))\n"
    "best = min(min(m.history_) for m in nb_opt.values())\n"
    "for (name, m), color in zip(nb_opt.items(), [CFG.SCRATCH, CFG.REFERENCE]):\n"
    "    ax1.plot(np.array(m.history_) - best + 1e-8, color=color, label=name)\n"
    "ax1.set_yscale('log'); ax1.set_xlabel('iteration'); ax1.set_ylabel('objective - best objective')\n"
    "ax1.set_title('Training objective: L-BFGS vs gradient descent'); ax1.legend()\n"
    "order = np.argsort(wnb.weights_)\n"
    "show = order if len(order) <= 16 else np.r_[order[:8], order[-8:]]\n"
    "ax2.barh(range(len(show)), wnb.weights_[show], color=CFG.SCRATCH)\n"
    "ax2.axvline(1, color=CFG.REFERENCE, ls='--', lw=1, label='w = 1 (plain Naive Bayes)')\n"
    "ax2.set_yticks(range(len(show)), nb_feat[show], fontsize=9)\n"
    "ax2.set_xlabel('learned weight $w_i$'); ax2.set_title('smallest and largest feature weights' if len(order) > 16 else 'feature weights'); ax2.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'nb_optimizer_lbfgs.png'); plt.show()"
))

# [B-04 120]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The learned weights are the correction for double counting. Features that repeat evidence already carried by others get weights well below 1, and a feature with evidence of its own keeps a weight near or above 1. Under the same line search, L-BFGS reaches a lower objective than gradient descent in far fewer iterations, because it follows the curvature of the objective instead of zig-zagging across the valley that correlated features create. The weighted model is still one Naive Bayes model, with one prior and one likelihood per feature in one formula, so it is not an ensemble. Its validation log-loss and AUC are compared with plain Naive Bayes in the table."
))

# [cls 124]
cells.append(md(
    "## Support Vector Machine\n"
    "\n"
    "This part covers the soft-margin SVM of lectures [17] to [19]: maximize the margin $2/\\lVert w\\rVert$ with slack variables and penalty $C$, solved in the dual with a kernel. NumPy has no quadratic programming solver, so the dual is solved with SMO (Platt 1998) using the second-order working-set selection and update rules of LIBSVM (Fan, Chen, and Lin, JMLR 2005). `predict_proba` maps the decision value through a Platt sigmoid fitted on the training rows, which leaves the ranking and the AUC unchanged.\n"
    "\n"
    "The round 5 kernel, named `SVM submitted kernel (+ RBF on the map)` below because round 5 submitted it, is one sum of four blocks, so the SVM stays one model with one kernel (as in multiple kernel learning). The final kernel of round 6 adds four more blocks to the same sum (Final Kernel below):\n"
    "\n"
    "$$K(x, x') = \\phi(x)^\\top \\phi(x') + w \\exp\\Big(-\\sum_d \\theta_d (z_d - z'_d)^2\\Big) + v \\exp\\big(-\\eta \\lVert \\phi(x) - \\phi(x') \\rVert^2\\big) + u \\exp\\Big(-\\sum_d \\sqrt{\\theta_d}\\, |z_d - z'_d|\\Big)$$\n"
    "\n"
    "$\\phi$ is the Logistic Regression feature map of section 5 (thermometer shapes, index copy, pairs, bit x feature products), and $z$ is the raw space (log1p, imputation, z-score). The linear block gives the SVM the same smooth per-feature shapes as Logistic Regression. The RBF block adds a local correction: rows that are close in the raw space share the label more often than the per-feature model predicts (section 11). The feature weights $\\theta_d$ are learned on the training rows with diagonal NCA, rescaled to mean $\\gamma = 0.05$ (0.06 for the isotropic hedge), and $w = 300$ (200 for the isotropic hedge), $C = 0.01$ come from repeated CV. The third block ($v = 100$, $\\eta = 0.004$, submission 1 only) measures closeness in the feature map itself, that is in quantile ranks of the thermometer code, which is robust to the heavy tails of the raw counts. The fourth block ($u = 300$, submission 1 only) is a weighted Laplacian kernel (Chapelle, Haffner, and Vapnik 1999) on the same NCA metric: an L1 distance is less dominated by one large difference than the squared distance, and the two together rank better than either."
))

# [cls 125]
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

# [cls 126]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The linear kernel on the Logistic Regression map gives the same ranking as Logistic Regression: hinge loss and log-loss lead to almost the same weights on these features. A plain RBF kernel on the raw space is clearly weaker, because it weighs every feature equally and cannot form the sharp per-feature shapes. The sum of the two kernels is better than either, and learning the feature weights of the RBF block adds more: NCA concentrates the distance on the columns that decide which neighbours share a label."
))

# [svm final]
cells.append(md(
    "### Final Kernel (Kaggle Submission)\n"
    "\n"
    "`SVM submitted kernel (+ RBF on the map)` above is the four-block kernel of the round 5 submissions. The final submission keeps those four blocks and adds four more, all fitted on the training rows only (`FinalSVM` in `src/kaggle/final_cls.py`):\n"
    "\n"
    "- a domain block $200 \\exp(-\\lVert u(x) - u(x')\\rVert^2 / 2)$ on the log domain age, registration length, and web traffic scaled by 0.035, 0.07, and 0.035, active when both rows have at least two of them,\n"
    "- a histogram block $150 \\exp(-4 \\sum_j v_j [b_j(x) \\ne b_j(x')])$ on 16 rank bins per feature, with weights $v_j$ from each bin's information about the class,\n"
    "- an interval block $150 \\exp(-4 (1 - \\sum_j v'_j [c_j(x) = c_j(x')]))$ on per-feature intervals that a dynamic program cuts from the training labels, paying a log-likelihood penalty of 6 per extra interval,\n"
    "- a group block $150\\,[g(x) = g(x')] \\exp(-\\sum_d \\theta^{g}_d (z_d - z'_d)^2)$ with $g$ = `indeks_google`, where $\\theta^{g}$ is learned by NCA on the training rows of group $g$ only (at most 3,000 rows per group), so each group gets its own metric.\n"
    "\n"
    "The NCA weights are raised to the power 1.5 before every NCA block, the Laplacian block weighs 450, and inside the linear block the `indeks_google = 1` copy of the thermometer code counts half (round 6). The sum of positive semi-definite kernels is again a kernel, and one SMO run learns one set of dual coefficients for it."
))

# [svm final]
cells.append(code(
    "t0 = time.time()\n"
    "with threadpool_limits(limits=CFG.BLAS_THREADS):\n"
    "    final_val = FinalSVM().fit(X_tr, y_tr)\n"
    "    p_final_val = final_val.predict_proba(X_va)[:, 1]\n"
    "FINAL_NAME = 'SVM final kernel (8 blocks, round 6)'\n"
    "record(FINAL_NAME, p_final_val)\n"
    "print(f'    support vectors {int((final_val.coef_ != 0).sum())}, SMO iterations {final_val.n_iter_}, {time.time() - t0:.0f} s')\n"
    "print(f'    largest dual coefficient {np.abs(final_val.coef_).max():.4f} (C = {final_val.C})')\n"
    "display(pd.Series(WEIGHTS, name='block weight').to_frame().T)"
))

# [svm final insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> On the validation split the eight-block kernel reaches AUC 0.9925, the best of all models here, against 0.9923 for the round 5 four-block kernel, with the same accuracy and F1 (0.9614 and 0.9613). One split cannot separate a difference this small, so the choice rests on the repeated cross-validation in Improvements. The fit keeps 2,050 support vectors. As for the round 5 kernel, no dual coefficient reaches $C$ (the largest is 0.0025 against $C = 0.01$): the kernel separates every training row, so the SVM behaves like a hard-margin machine and the value of $C$ does not change the solution (round 6 checked $C \\times 0.7$ and $\\times 1.4$ and got identical folds)."
))


# [cls 127]
cells.append(md(
    "### Course Version (V-01)\n"
    "\n"
    "`SVMScratch` in `src/models/svm.py` is the lecture version [17] to [19] with the three kernels of the specification: linear $\\langle a, b\\rangle$, polynomial $(\\gamma\\langle a, b\\rangle + c_0)^d$, and RBF $\\exp(-\\gamma\\lVert a - b\\rVert^2)$ with $\\gamma = 1 / (\\text{features} \\cdot \\operatorname{Var}(X))$ as in scikit-learn. The dual is solved by the same SMO with second-order pair selection (Platt 1998; Fan, Chen, and Lin 2005), written out on its own so every step can be read. All three run on the standardized raw features `Ztr` of the KNN section with $C = 1$."
))

# [cls 128]
cells.append(code(
    "from src.models.svm import SVMScratch\n"
    "\n"
    "svm_course = {\n"
    "    'SVM course, linear kernel, C=1': SVMScratch(C=1.0, kernel='linear'),\n"
    "    'SVM course, polynomial kernel (degree 3), C=1': SVMScratch(C=1.0, kernel='poly', degree=3, coef0=1.0),\n"
    "    'SVM course, RBF kernel, C=1': SVMScratch(C=1.0, kernel='rbf'),\n"
    "}\n"
    "for name, m in svm_course.items():\n"
    "    t0 = time.time()\n"
    "    m.fit(Ztr, y_tr)\n"
    "    record(name, m.predict_proba(Zva)[:, 1])\n"
    "    print(f'    support vectors {len(m.support_)}, SMO iterations {m.n_iter_}, {time.time() - t0:.1f} s')"
))

# [cls 129]
cells.append(md(
    "### Course Versions: Comparison with scikit-learn and Save/Load (V-02, KN-02)\n"
    "\n"
    "Each course model is compared with its scikit-learn counterpart with the same settings: `SVC` with the same kernel, $C$, $\\gamma$, degree, and $c_0$, and `KNeighborsClassifier` with the same $k$, distance, and voting (brute-force search, so the neighbours are exact). AUC uses the SVM decision value and the KNN vote share. *agreement* is the share of validation rows with the same predicted label. The table and the figure are saved to `output/classification/`, and each model is saved, loaded, and checked for identical predictions."
))

# [cls 130]
cells.append(code(
    "sk_course = {\n"
    "    'SVM course, linear kernel, C=1': SkSVC(C=1.0, kernel='linear'),\n"
    "    'SVM course, polynomial kernel (degree 3), C=1': SkSVC(C=1.0, kernel='poly', degree=3, coef0=1.0),\n"
    "    'SVM course, RBF kernel, C=1': SkSVC(C=1.0, kernel='rbf'),\n"
    "    KNN_COURSE: KNeighborsClassifier(n_neighbors=knn_course.k, p=knn_course._p(), weights=knn_course.weights,\n"
    "                                     algorithm='brute'),\n"
    "}\n"
    "ours_course = {**svm_course, KNN_COURSE: knn_course}\n"
    "\n"
    "def course_scores(m):\n"
    "    s = m.decision_function(Zva) if hasattr(m, 'decision_function') else m.predict_proba(Zva)[:, 1]\n"
    "    pred = m.predict(Zva)\n"
    "    return dict(auc=roc_auc_score(y_va, s), acc=accuracy_score(y_va, pred), f1=f1_score(y_va, pred)), pred\n"
    "\n"
    "rows = []\n"
    "for name, sk_m in sk_course.items():\n"
    "    s_ours, pred_ours = course_scores(ours_course[name])\n"
    "    s_sk, pred_sk = course_scores(sk_m.fit(Ztr, y_tr))\n"
    "    agree = (pred_ours == pred_sk).mean()\n"
    "    rows += [dict(model=name, implementation='from scratch', **s_ours, agreement=agree),\n"
    "             dict(model=name, implementation='scikit-learn', **s_sk, agreement=agree)]\n"
    "course_cmp = pd.DataFrame(rows)\n"
    "course_cmp.to_csv(CFG.FIG_DIR / 'svm-knn_sklearn_comparison.csv', index=False)\n"
    "display(course_cmp.round(4))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(12, 5))\n"
    "names = list(sk_course)\n"
    "x = np.arange(len(names))\n"
    "for off, impl, color in [(-0.2, 'from scratch', CFG.SCRATCH), (0.2, 'scikit-learn', CFG.SKLEARN)]:\n"
    "    vals = course_cmp[course_cmp.implementation == impl].set_index('model').loc[names, 'auc']\n"
    "    ax.bar(x + off, vals, width=0.4, color=color, label=impl)\n"
    "ax.set_xticks(x, [n.replace('SVM course, ', 'SVM ').replace(', C=1', '') for n in names])\n"
    "ax.set_ylim(0.9, 1.0); ax.set_ylabel('validation AUC'); ax.set_title('SVM and KNN: from scratch vs scikit-learn')\n"
    "ax.legend(); fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm-knn_sklearn_comparison.png'); plt.show()\n"
    "\n"
    "for tag, m in [('svm_rbf_course', svm_course['SVM course, RBF kernel, C=1']), ('knn_course', knn_course)]:\n"
    "    path = CFG.MODEL_DIR / f'classification_{tag}.pkl'\n"
    "    m.save(path)\n"
    "    same = np.array_equal(type(m).load(path).predict_proba(Zva), m.predict_proba(Zva))\n"
    "    print(f'{tag:15s} -> {path.name}  identical predictions: {same}')"
))

# [cls 131]
cells.append(md(
    "## Model Evaluation\n"
    "\n"
    "This part compares the validation results of all models on the same split."
))

# [cls 132]
cells.append(code(
    "table = pd.DataFrame({k: {m: v[m] for m in ('auc', 'acc', 'f1')} for k, v in results.items()}).T.sort_values('auc', ascending=False)\n"
    "display(table.round(4))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "for name in [FINAL_NAME, 'LR ElasticNet (alpha 3e-3, 5% L1)', 'KNN k=15, NCA feature weights',\n"
    "             'C4.5 cf=0.5 leaf=5', 'NB categorical (10 bins)']:\n"
    "    fpr, tpr, _ = roc_curve(y_va, results[name]['proba'])\n"
    "    ax.plot(fpr, tpr, label=f\"{name} (AUC {results[name]['auc']:.4f})\")\n"
    "ax.plot([0, 1], [0, 1], color=CFG.REFERENCE, ls='--')\n"
    "ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate'); ax.set_title('ROC on the validation split'); ax.legend(fontsize=9)\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'all_roc_validation.png'); plt.show()"
))

# [cls 133]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The kernel SVMs lead: the final kernel (0.9925) and the round 5 kernel (0.9923), then the NCA-weighted and isotropic two-block kernels (0.9920 and 0.9909), then Logistic Regression with per-feature shapes (0.9888 to 0.9898), whose course versions reproduce the Kaggle versions exactly. KNN rises from 0.9698 to 0.9812 with NCA feature weights, and the course KNN with Manhattan distance reaches 0.9827. C4.5 stays at 0.965 to 0.968, and Naive Bayes at 0.942 with 10 bins and 0.959 with the attribute weights of its optimizer bonus. Accuracy and F1 follow the same order except between close kernels, where the threshold of 0.5 on the Platt probabilities is arbitrary for a ranking metric."
))

# [cls 134]
cells.append(md(
    "## Improvements (Optional)\n"
    "\n"
    "This part covers the tuning that chose the submission. The final kernel is re-run here with repeated stratified 5-fold cross-validation (3 repeats, 15 folds): every fold fits the whole pipeline, NCA weights, bins, and intervals included, on its training rows only. The scores are reproduced live rather than copied, and the paired comparison uses the same 15 folds as every logged run."
))

# [cls 135]
cells.append(code(
    "def final_fold(dtr, ytr, dfs):\n"
    "    model = FinalSVM().fit(dtr, ytr)\n"
    "    # the training scores come from the fitted kernel, so the training rows are not scored twice\n"
    "    return [model.train_decision_ if d.index.equals(dtr.index) else model.decision_function(d) for d in dfs]\n"
    "\n"
    "X_all = train_df.drop(columns='target')\n"
    "t0 = time.time()\n"
    "cv_final = repeated_cv('cls', X_all, y_all, final_fold, n_jobs=CFG.N_JOBS, return_oof=True)\n"
    "print(f\"final kernel: CV AUC {cv_final['cv']:.6f} (std {cv_final['std']:.5f}, train {cv_final['train']:.5f}), {time.time() - t0:.0f} s\")\n"
    "for ref, label in [('r5_final_classification_1', 'round 5 submission (four blocks)'), ('r4_pb_en', 'round 4 Logistic Regression')]:\n"
    "    d, se = paired(dict(folds=LOG.loc[ref, 'folds']), cv_final)\n"
    "    print(f'    vs {label}: {d:+.5f} +/- {se:.5f} (2 SE), {sum(np.array(cv_final[\"folds\"]) > np.array(LOG.loc[ref, \"folds\"]))} of 15 folds better')"
))

# [cls 136]
cells.append(code(
    "steps = LOG[LOG.index.str.startswith('r6_')][['cv', 'gain', 'two_se', 'wins', 'passes']]\n"
    "print(f'{len(steps)} round 6 runs, each paired with the reference of its time')\n"
    "display(steps.round(6))"
))

# [cls 137]
cells.append(code(
    "order = LOG.reset_index()\n"
    "fig, ax = plt.subplots(figsize=(12, 5))\n"
    "ax.plot(order.index, order['cv'], 'o', color=CFG.REFERENCE, ms=3, label='experiment')\n"
    "ax.plot(order.index, order['cv'].cummax(), color=CFG.SCRATCH, label='best so far')\n"
    "ax.axhline(cv_final['cv'], color=CFG.POSITIVE, ls=':', lw=1, label=f\"final kernel, live CV {cv_final['cv']:.5f}\")\n"
    "ax.set_ylim(0.97, 0.995); ax.set_xlabel('experiment (chronological)'); ax.set_ylabel('repeated 5-fold CV AUC')\n"
    "ax.set_title('Classification search trajectory'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'kaggle_search_trajectory.png'); plt.show()"
))

# [cls 138]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The live 15-fold run reproduces the logged cross-validation of the final kernel (AUC 0.993321 against 0.993322 on the cached folds of the search; the final class rounds the learned NCA weights to four decimals). It beats the round 5 submission on all 15 folds (+0.00047 ± 0.00005) and the round 4 Logistic Regression by +0.00276 ± 0.00035. Training AUC is 1.0 because the local blocks can separate every training row, so the gap of 0.0067 is the whole generalization gap, close to the 0.0062 of round 4.\n\n> Round 6 logged 74 runs (table above). Four passed two paired standard errors, and three of them make the final kernel: the NCA-Laplacian weight 450 (+0.000022), the group block (+0.000051, 14 of 15 folds), and the `indeks_google` copy counted half in the linear block (+0.000021). The fourth, the copy at 0.25, passed against the kernel without the group block and failed on top of it. The search first stopped after 22 runs in a row without such a gain, among them self-training on pseudo-labelled test rows (worse), a domain block restricted to or signed by the Google index (inside the noise), and a real soft margin (worse: the exception rows carry signal for their neighbours). It resumed with new directions from the error analysis, which found the group block, and stopped again after ten runs in a row without a gain against the final kernel (group blocks on other flags, a group Laplacian block, L1-NCA weights, other group powers and block weights)."
))

# [cls 139]
cells.append(md(
    "## Cost-Sensitive Classification (Bonus)\n"
    "\n"
    "> **Owner:** Levina (C-01). A False Negative (a phishing site that gets through) costs twice a False Positive (a false alarm), because the user's credentials can be stolen.\n"
    "\n"
    "The cost matrix is $C(\\text{FP}) = 1$, $C(\\text{FN}) = 2$, and 0 for a correct answer, so the total cost of a set of decisions is $\\text{FP} + 2\\,\\text{FN}$. For a row with phishing probability $p$, answering *legitimate* has expected cost $2p$ and answering *phishing* has expected cost $1 - p$. The cheaper answer is *phishing* when\n"
    "\n"
    "$$2p > 1 - p \\iff p > \\frac{C(\\text{FP})}{C(\\text{FP}) + C(\\text{FN})} = \\frac{1}{3}$$\n"
    "\n"
    "(C. Elkan, \"The Foundations of Cost-Sensitive Learning\", IJCAI 2001, section 2). Three ways to apply this are compared with the cost-insensitive rule $p \\ge 0.5$:\n"
    "\n"
    "1. **Bayes threshold** $p \\ge 1/3$. It is optimal only if the probabilities are calibrated.\n"
    "2. **Threshold tuned on the training split.** The threshold with the lowest total cost on 5-fold out-of-fold predictions of the training split, so the validation split stays untouched. This also corrects badly calibrated probabilities.\n"
    "3. **Class weight in training.** Every phishing row counts twice in the training loss, and the model keeps $p \\ge 0.5$. Elkan's theorem 1 shows that weighting a class by the cost ratio moves the 0.5 threshold to $1/3$. For Logistic Regression the weight changes the fitted weights, not only the threshold. Each phishing row is repeated twice, and $\\alpha$ is scaled by $n / n'$ so that the penalty keeps the same strength against the weighted loss. For Naive Bayes the class weight only multiplies the prior $P(\\text{phishing})$ by 2. The posterior odds double, which is exactly the threshold $1/3$.\n"
    "\n"
    "Three models are used: the submitted SVM (the Kaggle model), the course Logistic Regression (L2, $\\alpha = 3 \\times 10^{-3}$), and Naive Bayes on 10 bins. The SVM gets only the Bayes threshold. Its probabilities come from Platt scaling, and refitting the combined kernel five times for out-of-fold predictions is too slow. AUC does not depend on the threshold, so the Kaggle submissions, which are probabilities scored by AUC, do not change. Cost sensitivity is a decision layer on top of the same scores."
))

# [cls 140]
cells.append(code(
    "from sklearn.model_selection import StratifiedKFold\n"
    "\n"
    "C_FP, C_FN = 1, 2\n"
    "T_BAYES = C_FP / (C_FP + C_FN)                 # 1/3, Elkan (2001), section 2\n"
    "GRID = np.round(np.arange(0.01, 1.0, 0.005), 3)\n"
    "\n"
    "def total_cost(y, p, t):\n"
    "    pred = p >= t\n"
    "    return C_FP * np.sum(pred & (y == 0)) + C_FN * np.sum(~pred & (y == 1))\n"
    "\n"
    "def tuned_threshold(y, p):\n"
    "    costs = np.array([total_cost(y, p, t) for t in GRID])\n"
    "    return float(GRID[np.argmin(costs)])         # the lowest threshold among ties\n"
    "\n"
    "def oof_proba(fit_predict, n_splits=5):\n"
    "    # out-of-fold probabilities on the training split; the validation split is never used to choose anything\n"
    "    oof = np.zeros(len(y_tr))\n"
    "    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=CFG.SEED).split(X_tr, y_tr):\n"
    "        oof[b] = fit_predict(X_tr.iloc[a], y_tr[a], X_tr.iloc[b])\n"
    "    return oof\n"
    "\n"
    "LR_CS = dict(penalty='l2', alpha=3e-3, optimizer='nesterov', n_iter=20000, random_state=CFG.SEED)\n"
    "\n"
    "def lr_fit_predict(Xa, ya, Xb, class_weight=1):\n"
    "    _, (A, B) = prepare('lr', Xa, ya, Xb)\n"
    "    alpha = LR_CS['alpha']\n"
    "    if class_weight > 1:\n"
    "        # weight w on phishing rows = each phishing row repeated w times; alpha * n / n' keeps the penalty\n"
    "        # at the same strength against the weighted loss (the data loss is a mean over n' rows)\n"
    "        extra = [A[ya == 1]] * (class_weight - 1)\n"
    "        n = len(ya)\n"
    "        A, ya = np.vstack([A, *extra]), np.concatenate([ya, *[ya[ya == 1]] * (class_weight - 1)])\n"
    "        alpha = alpha * n / len(ya)\n"
    "    return LogisticRegressionScratch(**dict(LR_CS, alpha=alpha)).fit(A, ya).predict_proba(B)[:, 1]\n"
    "\n"
    "def nb_fit_predict(Xa, ya, Xb):\n"
    "    _, (A, B) = prepare('nb', Xa, ya, Xb)\n"
    "    return type(nb_cat)(categorical_features=list(range(A.shape[1]))).fit(A, ya).predict_proba(B)[:, 1]\n"
    "\n"
    "def nb_prior_weight(p, w):\n"
    "    # class weight w on the prior P(phishing): the posterior odds p / (1 - p) are multiplied by w\n"
    "    return w * p / (w * p + 1 - p)"
))

# [cls 141]
cells.append(code(
    "CS_SVM, CS_LR, CS_NB = 'SVM (submitted kernel)', 'Logistic Regression L2', 'Naive Bayes (10 bins)'\n"
    "p_va = {CS_SVM: results['SVM submitted kernel (+ RBF on the map)']['proba'],\n"
    "        CS_LR: lr_fit_predict(X_tr, y_tr, X_va),\n"
    "        CS_NB: results['NB categorical (10 bins)']['proba']}\n"
    "p_oof = {CS_LR: oof_proba(lr_fit_predict), CS_NB: oof_proba(nb_fit_predict)}\n"
    "t_tuned = {name: tuned_threshold(y_tr, p) for name, p in p_oof.items()}\n"
    "print('threshold tuned on the training out-of-fold predictions:', t_tuned)\n"
    "\n"
    "w = C_FN // C_FP\n"
    "cases = []   # (model, approach, validation probabilities, threshold)\n"
    "for name, p in p_va.items():\n"
    "    cases += [(name, 'cost-insensitive, p >= 0.5', p, 0.5), (name, 'Bayes threshold, p >= 1/3', p, T_BAYES)]\n"
    "    if name in t_tuned:\n"
    "        cases.append((name, 'threshold tuned on training OOF', p, t_tuned[name]))\n"
    "cases.append((CS_LR, 'class weight 2 in training, p >= 0.5', lr_fit_predict(X_tr, y_tr, X_va, class_weight=w), 0.5))\n"
    "cases.append((CS_NB, 'class weight 2 on the prior, p >= 0.5', nb_prior_weight(p_va[CS_NB], w), 0.5))\n"
    "\n"
    "rows = []\n"
    "for name, approach, p, t in cases:\n"
    "    pred = (p >= t).astype(int)\n"
    "    tn, fp, fn, tp = confusion_matrix(y_va, pred, labels=[0, 1]).ravel()\n"
    "    rows.append(dict(model=name, approach=approach, threshold=round(t, 4), FP=fp, FN=fn,\n"
    "                     total_cost=C_FP * fp + C_FN * fn, cost_per_1000=1000 * (C_FP * fp + C_FN * fn) / len(y_va),\n"
    "                     accuracy=(tp + tn) / len(y_va), precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),\n"
    "                     f1=f1_score(y_va, pred), auc=roc_auc_score(y_va, p)))\n"
    "cs_table = pd.DataFrame(rows)\n"
    "base = cs_table[cs_table.approach == 'cost-insensitive, p >= 0.5'].set_index('model')['total_cost']\n"
    "cs_table['cost_change_vs_0.5'] = cs_table['total_cost'] - cs_table['model'].map(base)\n"
    "cs_table.to_csv(CFG.FIG_DIR / 'svm-logreg-nb_cost_sensitive.csv', index=False)\n"
    "display(cs_table.round(4))\n"
    "same = np.array_equal(nb_prior_weight(p_va[CS_NB], w) >= 0.5, p_va[CS_NB] >= T_BAYES)\n"
    "print('Naive Bayes: prior weight 2 with p >= 0.5 gives the same decisions as p >= 1/3:', same)"
))

# [cls 142]
cells.append(code(
    "styles = {CS_SVM: '-', CS_LR: '--', CS_NB: ':'}\n"
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))\n"
    "for name, p in p_va.items():\n"
    "    curve = [total_cost(y_va, p, t) for t in GRID]\n"
    "    ax1.plot(GRID, curve, ls=styles[name], color=CFG.SCRATCH, label=name)\n"
    "    if name in t_tuned:\n"
    "        ax1.plot(t_tuned[name], total_cost(y_va, p, t_tuned[name]), 'o', color=CFG.SCRATCH)\n"
    "ax1.axvline(0.5, color=CFG.REFERENCE, ls='--', lw=1, label='p = 0.5')\n"
    "ax1.axvline(T_BAYES, color=CFG.REFERENCE, ls=':', lw=1, label='p = 1/3')\n"
    "ax1.set_ylim(0, min(ax1.get_ylim()[1], 4 * cs_table['total_cost'].max()))\n"
    "ax1.set_xlabel('decision threshold on P(phishing)'); ax1.set_ylabel('total cost on validation (FP + 2 FN)')\n"
    "ax1.set_title('Cost against threshold (dot: threshold tuned on training OOF)'); ax1.legend(fontsize=9)\n"
    "\n"
    "approaches = list(dict.fromkeys(cs_table['approach']))\n"
    "shade = dict(zip(approaches, ['#1E3A8A', '#2563EB', '#60A5FA', '#BFDBFE', '#BFDBFE']))\n"
    "names, width, shown = list(p_va), 0.18, set()\n"
    "for j, name in enumerate(names):\n"
    "    sub = cs_table[cs_table.model == name].reset_index(drop=True)\n"
    "    for k, r in sub.iterrows():   # the bars of one model are centred on its tick\n"
    "        bar = ax2.bar(j + (k - (len(sub) - 1) / 2) * width, r['total_cost'], width=width, color=shade[r['approach']],\n"
    "                      edgecolor=CFG.SCRATCH, hatch='//' if 'class weight' in r['approach'] else None,\n"
    "                      label=None if r['approach'] in shown else r['approach'])\n"
    "        shown.add(r['approach'])\n"
    "        ax2.bar_label(bar, fontsize=8)\n"
    "ax2.set_xticks(range(len(names)), names); ax2.set_ylabel('total cost on validation (FP + 2 FN)')\n"
    "ax2.set_ylim(0, 1.4 * cs_table['total_cost'].max())\n"
    "ax2.set_title('Total cost per approach'); ax2.legend(fontsize=8)\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm-logreg-nb_cost_sensitive.png'); plt.show()\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "for ax, (t, label) in zip(axes, [(0.5, 'p >= 0.5 (cost-insensitive)'), (T_BAYES, 'p >= 1/3 (cost-sensitive)')]):\n"
    "    cm = confusion_matrix(y_va, (p_va[CS_SVM] >= t).astype(int), labels=[0, 1])\n"
    "    ax.imshow(cm, cmap='Blues')\n"
    "    for (r, c), v in np.ndenumerate(cm):\n"
    "        ax.text(c, r, v, ha='center', va='center', color='white' if v > cm.max() / 2 else CFG.REFERENCE, fontsize=12)\n"
    "    ax.set_xticks([0, 1], ['legitimate', 'phishing']); ax.set_yticks([0, 1], ['legitimate', 'phishing'])\n"
    "    ax.set_xlabel('predicted'); ax.set_ylabel('actual')\n"
    "    ax.set_title(f'{CS_SVM}, {label}\\ncost {C_FP * cm[0, 1] + C_FN * cm[1, 0]} (FP {cm[0, 1]}, FN {cm[1, 0]})')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm_cost_sensitive_confusion.png'); plt.show()"
))

# [cls 143]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Moving the threshold leaves AUC unchanged, because the ranking is the same. It moves errors from FN to FP: recall rises and precision falls. Every FN removed saves 2 and every FP added costs 1, so the total cost drops as long as each threshold step removes more than half an FN per FP it adds. The cost curve on the left is flat near its minimum, so thresholds a little away from the best one cost almost the same.\n"
    "\n"
    "> The Bayes threshold $1/3$ assumes calibrated probabilities. The SVM is calibrated by Platt scaling and Logistic Regression by the log-loss. Naive Bayes counts correlated URL features several times, which pushes its probabilities toward 0 and 1, so fewer rows lie between $1/3$ and $0.5$ and moving the threshold changes fewer decisions. The threshold tuned on out-of-fold predictions does not assume calibration, but it is estimated from noisy training folds, so it does not always beat $1/3$ on the validation split. Weighting the Naive Bayes prior by 2 gives exactly the same decisions as $p \\ge 1/3$, as Elkan's theorem predicts (checked above).\n"
    "\n"
    "> For Logistic Regression, weighting the phishing rows in training changes the fitted weights, not only the cut-off. The table shows whether retraining gains anything over moving the threshold of the unweighted model.\n"
    "\n"
    "> For GOATBANGET™ the recommendation is to keep the submitted SVM scores and flag a URL as phishing when $P(\\text{phishing}) \\ge 1/3$. If the cost ratio changes later, only the threshold $C_{FP} / (C_{FP} + C_{FN})$ needs to change, with no retraining."
))

# [cls 144]
cells.append(md(
    "---\n"
    "\n"
    "# Comparison with scikit-learn <a name=\"8\"></a>\n"
    "\n"
    "---"
))

# [cls 145]
cells.append(md(
    "This section compares each from-scratch model with its `scikit-learn` counterpart on the same split and the same input matrix. The tree comparison uses `DecisionTreeClassifier(criterion='entropy', ccp_alpha=...)` as the specification asks. scikit-learn's `C` equals $1 / (\\alpha n)$ for our penalty scaling."
))

# [cls 146]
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
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'all_sklearn_comparison_auc.png'); plt.show()"
))

# [cls 147]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The Logistic Regression pairs agree to the fourth decimal because both minimize the same convex objective, which also confirms that our gradient descent converges. The Naive Bayes pairs differ only through missing values: ours drops a missing feature from the product, while scikit-learn needs them filled in.\n"
    "\n"
    "> The SVM pairs agree closely: scikit-learn's `SVC` solves the same dual with the same kernel matrix and $C$ (LIBSVM's SMO), so the remaining differences come from the stopping tolerance and, for our model, the Platt sigmoid, which does not change the ranking. The KNN pairs give the same neighbours and votes, so the same scores.\n"
    "\n"
    "> The two trees end close in AUC, but they get there differently. scikit-learn grows a CART-style tree with information gain and prunes by cost complexity, while ours uses gain ratio, the MDL threshold correction, fractional cases for missing values, and error-based pruning. On this split, our Laplace leaves give the better accuracy at 0.5 and the scikit-learn tree the slightly better AUC."
))

# [cls 148]
cells.append(md(
    "---\n"
    "\n"
    "# Saving and Loading Models <a name=\"9\"></a>\n"
    "\n"
    "---"
))

# [cls 149]
cells.append(md(
    "This section stores the trained models with `save()` and restores them with `load()`, then checks that the restored models predict exactly the same probabilities."
))

# [cls 150]
cells.append(code(
    "to_save = {'c45': (tree, Tva), 'logreg_l2': (lr_models['LR L2 (alpha 3e-3)'], Lva), 'naive_bayes': (nb_cat, Nva),\n"
    "           'svm_nca': (svm_models['SVM submitted kernel (+ RBF on the map)'], Sva), 'knn_nca': (knn_models['KNN k=15, NCA feature weights'], Zva),\n"
    "           'svm_final': (final_val, X_va)}\n"
    "for name, (model, Xcheck) in to_save.items():\n"
    "    path = CFG.MODEL_DIR / f'classification_{name}.pkl'\n"
    "    model.save(path)\n"
    "    restored = type(model).load(path)\n"
    "    same = np.array_equal(restored.predict_proba(Xcheck), model.predict_proba(Xcheck))\n"
    "    print(f'{name:12s} -> {path.name}  identical predictions: {same}')"
))

# [cls 151]
cells.append(md(
    "---\n"
    "\n"
    "# Kaggle Submission <a name=\"10\"></a>\n"
    "\n"
    "---"
))

# [cls 152]
cells.append(md(
    "The final pipeline and model are fitted on the original training set, and the test set is only transformed. The submission comes from one from-scratch SVM with the eight-block kernel of Modeling and Validation, fitted with `BLAS_THREADS` math threads, the same setting as `python -m src.kaggle.submit_final cls`. The SHA-256 of the written file is compared with the hash of the file that was uploaded to Kaggle (`output/submissions/submitted.json`), so this run proves that it reproduces the submission byte for byte."
))

# [cls 153]
cells.append(code(
    "X_full, y_full = train_df.drop(columns='target'), train_df['target'].values\n"
    "t0 = time.time()\n"
    "with threadpool_limits(limits=CFG.BLAS_THREADS):\n"
    "    final_model = FinalSVM().fit(X_full, y_full)\n"
    "    proba_test = final_model.predict_proba(test_df)[:, 1]\n"
    "path, digest = write('classification_final', 'cls', proba_test, test_df, sample_df)\n"
    "uploaded = json.loads((CFG.SUB_DIR / 'submitted.json').read_text(encoding='utf-8'))[path.name]\n"
    "print(f'{path.name}: {len(proba_test)} rows, mean {proba_test.mean():.4f}, fitted in {time.time() - t0:.0f} s')\n"
    "print(f'sha256 {digest}')\n"
    "print(f\"uploaded {uploaded['date']}: public AUC {uploaded['public']}, sha256 {uploaded['sha256']}\")\n"
    "assert digest == uploaded['sha256'], 'the notebook does not reproduce the uploaded file'\n"
    "print('identical to the uploaded file')\n"
    "pd.read_csv(path, dtype={'id': str}).head()"
))

# [cls 154]
cells.append(md(
    "---\n"
    "\n"
    "# Error Analysis <a name=\"11\"></a>\n"
    "\n"
    "---"
))

# [cls 155]
cells.append(md(
    "The analysis supports each step taken in this notebook. It uses the out-of-fold decision values of the final kernel from the 15-fold run in Improvements, so every training row is scored by a model that never saw it, three times (one per repeat). It looks at where the errors sit, which segments are harder, how the learned shapes look, and whether the test predictions behave like the validation ones."
))

# [cls 156]
cells.append(code(
    "oof = cv_final['oof']\n"
    "dec = oof.mean(1)\n"
    "cm = confusion_matrix(y_all, (oof[:, 0] >= 0).astype(int))\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "axes[0].imshow(cm, cmap='Blues')\n"
    "for (i, j), v in np.ndenumerate(cm):\n"
    "    axes[0].text(j, i, str(v), ha='center', va='center', fontsize=12, color='white' if v > cm.max() / 2 else CFG.REFERENCE)\n"
    "axes[0].set_xticks([0, 1], ['legitimate', 'phishing']); axes[0].set_yticks([0, 1], ['legitimate', 'phishing'])\n"
    "axes[0].set_xlabel('predicted (decision >= 0)'); axes[0].set_ylabel('actual'); axes[0].set_title('Out-of-fold confusion matrix, repeat 1')\n"
    "axes[1].hist(dec[y_all == 0], bins=60, alpha=.6, color=CFG.NEGATIVE, label='legitimate')\n"
    "axes[1].hist(dec[y_all == 1], bins=60, alpha=.6, color=CFG.POSITIVE, label='phishing')\n"
    "axes[1].set_yscale('log'); axes[1].set_xlabel('out-of-fold SVM decision value (mean of 3 repeats)'); axes[1].set_title('Score distribution by class'); axes[1].legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm_error_analysis.png'); plt.show()\n"
    "print(f'out-of-fold accuracy at decision 0 (repeat 1): {np.trace(cm) / cm.sum():.4f}')"
))

# [cls 157]
cells.append(code(
    "# rank loss of a row: the share of opposite-class rows ranked on its wrong side, summed over the three repeats\n"
    "loss = np.zeros(len(y_all))\n"
    "for s in range(3):\n"
    "    d = oof[:, s]\n"
    "    pos, neg = np.where(y_all == 1)[0], np.where(y_all == 0)[0]\n"
    "    loss[pos] += (len(neg) - np.searchsorted(np.sort(d[neg]), d[pos], side='left')) / len(neg)\n"
    "    loss[neg] += np.searchsorted(np.sort(d[pos]), d[neg], side='right') / len(pos)\n"
    "order_loss = np.argsort(-loss)\n"
    "share = np.cumsum(loss[order_loss]) / loss.sum()\n"
    "print('share of all misordered pairs carried by the hardest rows:', {k: round(float(share[k - 1]), 3) for k in (25, 100, 400)})\n"
    "dom_all, ok_all = domain_profile(train_df)\n"
    "close = (cdist(dom_all, dom_all, 'sqeuclidean') < 1) & ok_all[:, None] & ok_all[None, :]\n"
    "np.fill_diagonal(close, False)\n"
    "n_dom = close.sum(1)\n"
    "dom_rate = np.where(n_dom > 0, (close * y_all).sum(1) / np.maximum(n_dom, 1), np.nan)\n"
    "hard = order_loss[:100]\n"
    "with_dom = hard[n_dom[hard] > 0]\n"
    "print(f'hardest 100 rows: {len(with_dom)} have domain-record neighbours, and for '\n"
    "      f'{np.mean((dom_rate[with_dom] > 0.5) != (y_all[with_dom] == 1)):.2f} of those the neighbours mostly carry the other label')\n"
    "seg = pd.DataFrame({'y': y_all, 'd': dec, 'indexed': train_df['indeks_google'].values,\n"
    "                    'has_nan': train_df[FEATURES].isna().any(axis=1).values, 'age_missing': (train_df['usia_domain'] == -1).values,\n"
    "                    'no_links': (train_df['jumlah_hyperlink'] == 0).values, 'known_domain': n_dom > 0})\n"
    "rows = []\n"
    "for col in ('indexed', 'has_nan', 'age_missing', 'no_links', 'known_domain'):\n"
    "    for v, g in seg.groupby(col):\n"
    "        rows.append({'segment': f'{col}={v}', 'n': len(g), 'phishing rate': g.y.mean(),\n"
    "                     'AUC': roc_auc_score(g.y, g.d) if g.y.nunique() > 1 else np.nan,\n"
    "                     'share of rank loss': loss[g.index].sum() / loss.sum()})\n"
    "pd.DataFrame(rows).round(4)"
))

# [cls 158]
cells.append(code(
    "prep_pb = final_model.pb_\n"
    "coef_lin = pd.Series(final_model.ref_[0].T.astype(float) @ final_model.coef_, index=prep_pb.names_)\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "for ax, feat in zip(axes, ['jumlah_hyperlink', 'usia_domain']):\n"
    "    thr = coef_lin[[n for n in prep_pb.names_ if n.startswith(f'thr_{feat}_')]].values\n"
    "    thr_ix = coef_lin[[n for n in prep_pb.names_ if n.startswith(f'indeks_google*thr_{feat}_')]].values\n"
    "    edges = prep_pb.edges_[feat]\n"
    "    ax.step(edges, np.cumsum(thr), where='post', color=CFG.SCRATCH, label='indeks_google = 0')\n"
    "    ax.step(edges, np.cumsum(thr + thr_ix), where='post', color=CFG.REFERENCE, label='indeks_google = 1')\n"
    "    ax.legend()\n"
    "    ax.set_title(f'Learned shape of {feat} (linear block)'); ax.set_xlabel(f'{feat} (log1p scale)' if feat in prep_pb.log_cols_ else feat)\n"
    "    ax.set_ylabel('contribution to the decision value')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'svm_learned_shapes.png'); plt.show()"
))

# [cls 158b] learned metrics of the group block
cells.append(code(
    "# feature weights of the group block (NCA inside each indeks_google group) against the pooled NCA metric\n"
    "z_names = np.asarray(final_model.z_.names_)[np.asarray(final_model.z_.kinds_) == 'raw']\n"
    "group_w = pd.DataFrame({f'indeks_google = {g}': th / th.sum() for g, th in final_model.seg_theta_.items()}, index=z_names)\n"
    "pooled_w = final_model.theta_ ** final_model.power\n"
    "group_w['pooled'] = pooled_w / pooled_w.sum()\n"
    "for col in group_w.columns[:2]:\n"
    "    print(f'{col}: largest weights', group_w[col].nlargest(5).round(3).to_dict())\n"
    "print('pooled: largest weights', group_w['pooled'].nlargest(5).round(3).to_dict())\n"
    "log_w = np.log(group_w.clip(lower=1e-6))  # weights rounded to zero would give log 0\n"
    "print(f\"log-weight correlation: group 0 vs group 1 {log_w.iloc[:, 0].corr(log_w.iloc[:, 1]):.2f}, \"\n"
    "      f\"group 0 vs pooled {log_w.iloc[:, 0].corr(log_w['pooled']):.2f}, group 1 vs pooled {log_w.iloc[:, 1].corr(log_w['pooled']):.2f}\")"
))

# [cls 159]
cells.append(code(
    "print('largest train/test KS shifts:', quality['ks_train_vs_test'].sort_values(ascending=False).head(5).round(4).to_dict())\n"
    "print(f'mean predicted probability: validation split {p_final_val.mean():.4f}, test {proba_test.mean():.4f}, train prior {y_all.mean():.4f}')\n"
    "print(f'share of confident predictions (p < 0.05 or p > 0.95): test {np.mean((proba_test < 0.05) | (proba_test > 0.95)):.3f}, '\n"
    "      f'validation {np.mean((p_final_val < 0.05) | (p_final_val > 0.95)):.3f}')\n"
    "print(f\"indeks_google = 1 rate: train {train_df['indeks_google'].mean():.3f}, test {test_df['indeks_google'].mean():.3f}\")"
))

# [cls 160]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Errors concentrate on few rows: the 100 hardest training rows carry 39% of all misordered pairs and the 400 hardest 66%. Most of them are genuine exceptions. Of the 100 hardest rows, 38 share a domain record with other training rows, and for half of those the other URLs of the domain mostly carry the opposite label, which no domain-level feature can explain. Unindexed URLs stay the hardest segment (AUC 0.9787 against 0.9880 for indexed ones, half of the rank loss for 46% of the rows), followed by pages without links (0.9810). Rows with missing values or a missing domain age rank as well as the rest (0.9935 and 0.9922), which supports imputing them instead of building separate models, and URLs on a domain the training set already knows rank best (0.9956), the gain the domain block was built for.\n\n> The group block learns other feature weights in the two `indeks_google` groups: without an index the largest go to `favicon_eksternal`, `jumlah_tanda_hubung`, `domain_di_merek`, and `kata_terpendek_mentah` (0.050 to 0.053 of the total), with an index to `panjang_hostname`, `domain_dengan_copyright`, `jumlah_tanda_hubung`, and `lalu_lintas_web` (0.038 to 0.044), while the pooled metric leads with `durasi_registrasi_domain`. The log weights of the two groups correlate at 0.68 (0.77 and 0.82 with the pooled metric), so the pooled metric is a compromise between two notions of closeness, and the group block adds the one of each group.\n\n> The learned shapes of the linear block follow the nonlinear per-feature curves of the EDA. Test predictions behave like the validation ones: mean predicted probability 0.4925 against 0.4977 and about the same share of confident predictions (0.930 against 0.920). The slightly lower phishing prediction on test follows its lower `indeks_google` rate (0.524 against 0.536)."
))

# ---------------------------------------------------------------------------
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13.0"},
    },
    "cells": cells,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(cells)} cells -> {OUT}")
