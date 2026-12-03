"""Builder of notebook_regression.ipynb: python src/build_notebook_regression.py

Generated once from the notebook on main (owner sections copied verbatim), then edited by hand.
Every cell is a string literal below; run this script to regenerate the notebook.
"""
import json
import sys
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = Path(__file__).parent / "notebook_regression.ipynb"
HR = "---"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "id": uuid4().hex[:8], "metadata": {}, "source": source}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "id": uuid4().hex[:8], "metadata": {}, "outputs": [],
            "source": source}


def section(title: str, anchor: str) -> dict:
    return md(f"{HR}\n\n# {title} <a name=\"{anchor}\"></a>\n\n{HR}")


cells = []

# [reg 0]
cells.append(md(
    "---\n"
    "\n"
    "# Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial: Football Player Rating Regression\n"
    "\n"
    "*Kaggle regression track (t2-if3070-r-2026-2027). The submitted model is a from-scratch Linear Regression trained with gradient descent.*"
))

# [reg 1]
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

# [reg 2]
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

# [reg 3]
cells.append(md(
    "---\n"
    "\n"
    "# Introduction <a name=\"1\"></a>\n"
    "\n"
    "---"
))

# [reg 4]
cells.append(md(
    "This section frames the problem, the metric, the data, and the approach."
))

# [reg 5]
cells.append(md(
    "## Overview\n"
    "\n"
    "A player's overall rating summarizes many technical, physical, and mental attributes into one number used for scouting and data-driven football education. The competition asks for predictions that hold for players from other positions and league levels, so the model has to capture how the rating is built rather than memorize players."
))

# [reg 6]
cells.append(md(
    "## Aim\n"
    "\n"
    "Build a from-scratch Linear Regression, trained with gradient descent on standardized features with L1 or L2 regularization (bias not regularized), compare it with scikit-learn, and turn it into the Kaggle predictor: the regression gives a latent rating, and the integer rating is then chosen with the help of the market value and the release clause, which the game derives from the rating. Every setting is chosen with local cross-validation, and section 10 reproduces the uploaded submission byte for byte."
))

# [reg 7]
cells.append(md(
    "## Metric\n"
    "\n"
    "**Root Mean Squared Error (RMSE)** is the typical size of a prediction error, in rating points. Squaring punishes large misses more than small ones.\n"
    "\n"
    "$$\\text{RMSE} = \\sqrt{\\frac{1}{n}\\sum_{i=1}^{n}(y_i - \\hat{y}_i)^2}$$\n"
    "\n"
    "Predicting the training mean gives the competition baseline of 6.9676. The leaderboard bonus uses $\\text{RMSE}_{norm} = \\text{clip}(1 - \\text{RMSE} / 6.9676, 0, 1)$ with weight 30%. MAE and $R^2$ are reported next to RMSE in the comparisons."
))

# [reg 8]
cells.append(md(
    "## Dataset\n"
    "\n"
    "Data comes from the Kaggle competition *Tugas Besar 2 IF3070: Prediksi Bola* at https://www.kaggle.com/competitions/t2-if3070-r-2026-2027.\n"
    "\n"
    "The training set has 12,883 players and the test set 5,522. There are 45 numeric and 3 categorical features.\n"
    "\n"
    "**Attributes**\n"
    "\n"
    "1. Profile: `potensi`, `usia`, `tinggi_cm`, `berat_kg`, `level_liga`, `kaki_lemah`, `gerakan_skill`, `reputasi_internasional`\n"
    "2. Money: `nilai_pasar`, `gaji`, `klausul_pelepasan` (euro)\n"
    "3. 29 technical and physical attributes, for example `reaksi`, `ketenangan`, `umpan_pendek`, `kontrol_bola`\n"
    "4. 5 goalkeeper attributes `kiper_*`, present for every player\n"
    "5. Categorical: `posisi_utama` (12 positions), `kaki_dominan`, `tipe_badan` (build and height band)\n"
    "\n"
    "**Target**\n"
    "\n"
    "`target`: overall rating, an integer from 47 to 91"
))

# [reg 9]
cells.append(md(
    "## Approach\n"
    "\n"
    "The rating behaves like a position-specific weighted sum of attributes. A goalkeeper is rated on the `kiper_*` attributes, a centre back on defending, and a striker on finishing. One linear model represents this by giving every position group its own slope on every skill attribute. This Linear Regression is the latent model $f(x)$.\n"
    "\n"
    "The target is an integer, and the price columns are almost a function of the integer rating, the age, the potential, and the position. The final prediction therefore scores the seven integers $r$ around $f(x)$ with one formula and returns their posterior mean:\n"
    "\n"
    "$$P(r \\mid x) \\propto \\underbrace{P(f(x) \\text{ rounds to } r)}_{\\text{latent prior}} \\cdot \\underbrace{L_{\\text{clause}}(r)^{c}}_{\\text{release clause}} \\cdot \\underbrace{L_{\\text{value}}(r)^{1.5}}_{\\text{market value}}, \\qquad \\hat{y} = \\sum_r r\\, P(r \\mid x)$$\n"
    "\n"
    "```\n"
    "raw features (48)\n"
    "    |\n"
    "    +-- clean: round level_liga, zero money -> NaN, log1p money, split tipe_badan\n"
    "    +-- impute: least squares per missingness pattern, separate for goalkeepers; position by a from-scratch softmax\n"
    "    +-- construct: position group x skill attributes, money and age terms, thermometer codes, varying coefficients\n"
    "    +-- standardize with training statistics\n"
    "         |\n"
    "    Linear Regression (gradient descent, L1) -> latent rating f(x)\n"
    "         |\n"
    "    seven integers around f(x), Gaussian rounding prior with a spread per segment\n"
    "    (outfield 0.235, goalkeeper 0.32, position missing 0.36, x 1.25 without a market value),\n"
    "    support cut by potensi (rating <= potensi + 1, and >= potensi - 1 from age 29)\n"
    "         |\n"
    "    x release-clause likelihood (100 nearest training players, power 0.15, or 0.3 without a market value)\n"
    "    x market-value likelihood (log-price regression on rating, age, potential gap, position; age and potential\n"
    "      each uncertain by one step; mixed over position groups by P(group | attributes) when the position is missing)\n"
    "         |\n"
    "    posterior mean -> clip to [47, 91]\n"
    "```\n"
    "\n"
    "The prior and the two likelihoods are multiplied inside one formula, so this is one model, not an ensemble (`docs/CONSTRAINT.md`, Q-11). Every statistic comes from the training rows only, and inside each training fold during cross-validation. Settings come from repeated 5-fold cross-validation (3 repeats, 15 folds), and a change is kept only when its paired gain over the same 15 folds is larger than two standard errors. The full log is in `output/experiments/regression_log.md`."
))

# [reg 10]
cells.append(md(
    "---\n"
    "\n"
    "# Initialization <a name=\"2\"></a>\n"
    "\n"
    "---"
))

# [reg 11]
cells.append(md(
    "This section prepares the environment, the settings, and the data files."
))

# [reg 12]
cells.append(md(
    "## Environment Setup\n"
    "\n"
    "The notebook runs locally on CPU. A full run takes about one hour on a 22-core machine, most of it in the cross-validation of the final model, whose feature pipeline selects terms by score tests in every fold. The install line is commented by default, and `requirements.txt` at the repository root lists the same libraries."
))

# [reg 13]
cells.append(code(
    "# %pip install -q numpy pandas scipy matplotlib scikit-learn threadpoolctl"
))

# [reg 14]
cells.append(md(
    "## Import Libraries\n"
    "\n"
    "Every library import of the notebook is kept in this cell. The from-scratch code is imported from the repository: `src/kaggle/` holds the Kaggle pipeline (preprocessing, validation, and the from-scratch models it uses), and the course version of Linear Regression lives in `src/models/`, imported in its owner's subsection. The repository root is put on the path first, so the notebook runs from `src/` or from the root."
))

# [reg 15]
cells.append(code(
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
    "warnings.filterwarnings('ignore', category=FutureWarning)\n"
    "\n"
    "import matplotlib.pyplot as plt\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "from scipy.cluster.hierarchy import fcluster, leaves_list, linkage\n"
    "from scipy.spatial.distance import cdist, squareform\n"
    "from sklearn.decomposition import PCA\n"
    "from sklearn.linear_model import Lasso, LinearRegression, Ridge\n"
    "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score\n"
    "from sklearn.model_selection import train_test_split\n"
    "\n"
    "from src.kaggle.cv import make_splits, paired, repeated_cv\n"
    "from src.kaggle.eda import ks_stat\n"
    "from src.kaggle.final_reg import BEST_SIGMA, FinalRegressor, groups_of\n"
    "from src.kaggle.knn import KNN, RegressionTree\n"
    "from src.kaggle.models import LinearRegressionGD, LogisticRegressionGD, rounded_mean\n"
    "from src.kaggle.prep import MONEY, POS_GROUP, RegPrep\n"
    "from src.kaggle.submit import FINAL, Y_MAX, Y_MIN, sigma_rows, support_rows, write"
))

# [reg 24]
cells.append(md(
    "## Settings\n"
    "\n"
    "Paths and shared constants are kept in this class. The data comes from `data/<slug>/` and the submission goes to `output/submissions/`, both under the repository root. `N_JOBS` sets how many cross-validation folds run at the same time. The final model fixes its own math threads to one, so the submission file is identical on every run."
))

# [reg 25]
cells.append(code(
    "class Settings:\n"
    "    SEED       = 42\n"
    "    SLUG       = 't2-if3070-r-2026-2027'\n"
    "    ROOT       = REPO_ROOT\n"
    "    DATA_DIR   = ROOT / 'data' / SLUG\n"
    "    OUTPUT_DIR = ROOT / 'output'\n"
    "    SUB_DIR    = OUTPUT_DIR / 'submissions'\n"
    "    FIG_DIR    = OUTPUT_DIR / 'regression'\n"
    "    MODEL_DIR  = OUTPUT_DIR / 'models'\n"
    "    LOG_FILE   = OUTPUT_DIR / 'experiments' / 'regression_results.jsonl'\n"
    "    N_JOBS     = min(8, os.cpu_count())\n"
    "    BASELINE   = 6.9676\n"
    "    SCRATCH    = '#2563EB'\n"
    "    SKLEARN    = '#F97316'\n"
    "    REFERENCE  = '#64748B'\n"
    "    POSITIVE   = '#DC2626'\n"
    "    NEGATIVE   = '#16A34A'\n"
    "\n"
    "CFG = Settings()\n"
    "for d in (CFG.OUTPUT_DIR, CFG.FIG_DIR, CFG.MODEL_DIR, CFG.SUB_DIR):\n"
    "    d.mkdir(parents=True, exist_ok=True)\n"
    "plt.rcParams.update({'figure.dpi': 100, 'savefig.dpi': 150, 'axes.titlesize': 14, 'axes.labelsize': 11})\n"
    "print('data:', CFG.DATA_DIR)"
))

# [reg 26]
cells.append(md(
    "## Seed Everything\n"
    "\n"
    "A fixed seed keeps the results reproducible."
))

# [reg 27]
cells.append(code(
    "def seed_everything(seed: int):\n"
    "    random.seed(seed)\n"
    "    os.environ['PYTHONHASHSEED'] = str(seed)\n"
    "    np.random.seed(seed)\n"
    "\n"
    "seed_everything(CFG.SEED)"
))

# [reg 28]
cells.append(md(
    "## Load Dataset\n"
    "\n"
    "The competition files are read here. The `id` column stays as text because some values resemble numbers."
))

# [reg 29]
cells.append(code(
    "train_df = pd.read_csv(CFG.DATA_DIR / 'train.csv', dtype={'id': str})\n"
    "test_df  = pd.read_csv(CFG.DATA_DIR / 'test.csv', dtype={'id': str})\n"
    "sample_df = pd.read_csv(CFG.DATA_DIR / 'sample_submission.csv', dtype={'id': str})\n"
    "CATS = ['posisi_utama', 'kaki_dominan', 'tipe_badan']\n"
    "NUMS = [c for c in train_df.columns if c not in CATS + ['id', 'target']]\n"
    "\n"
    "print(f'Train: {train_df.shape}  Test: {test_df.shape}  numeric: {len(NUMS)}  categorical: {len(CATS)}')"
))

# [reg 30]
cells.append(md(
    "---\n"
    "\n"
    "# Data Understanding (Optional) <a name=\"3\"></a>\n"
    "\n"
    "---"
))

# [reg 31]
cells.append(md(
    "Data understanding builds the knowledge that later preparation decisions rest on."
))

# [reg 32]
cells.append(md(
    "## Describe Data\n"
    "\n"
    "This part covers the size, the attribute types, and the value ranges of the target and the main features."
))

# [reg 33]
cells.append(code(
    "y_all = train_df['target'].values.astype(float)\n"
    "print(f'target mean {y_all.mean():.2f}, std {y_all.std():.2f}, range {y_all.min():.0f} to {y_all.max():.0f}')\n"
    "print({c: train_df[c].nunique() for c in CATS})\n"
    "train_df[['potensi', 'reaksi', 'usia', 'level_liga'] + MONEY].describe().T[['mean', 'std', 'min', '50%', 'max']].round(2)"
))

# [reg 34]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The target has standard deviation 6.99, so the 6.97 baseline is the cost of ignoring every feature. Money columns span several orders of magnitude (market value up to about 175 million euro), so they need a log transform before a linear model can use them."
))

# [reg 35]
cells.append(md(
    "## Explore Data\n"
    "\n"
    "This part covers how the target relates to the strongest features, and how that relation changes between goalkeepers and outfield players."
))

# [reg 36]
cells.append(code(
    "gk = train_df['posisi_utama'].eq('Kiper').values\n"
    "corr = pd.DataFrame({\n"
    "    'all': train_df[NUMS].corrwith(train_df['target']),\n"
    "    'outfield': train_df.loc[~gk, NUMS].corrwith(train_df.loc[~gk, 'target']),\n"
    "    'goalkeeper': train_df.loc[gk, NUMS].corrwith(train_df.loc[gk, 'target']),\n"
    "})\n"
    "display(corr.loc[corr['all'].abs().sort_values(ascending=False).index[:8].tolist() + ['kiper_refleks', 'kiper_menyelam', 'umpan_pendek']].round(3))\n"
    "\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))\n"
    "axes[0].scatter(train_df['reaksi'], y_all, s=2, alpha=.3, c=np.where(gk, CFG.SKLEARN, CFG.SCRATCH))\n"
    "axes[0].set_xlabel('reaksi'); axes[0].set_ylabel('target'); axes[0].set_title('Rating vs reaksi (orange: goalkeepers)')\n"
    "axes[1].scatter(np.log1p(train_df['gaji']), y_all, s=2, alpha=.3, color=CFG.SCRATCH)\n"
    "axes[1].set_xlabel('log1p(gaji)'); axes[1].set_title('Rating vs log wage')\n"
    "gap = train_df.groupby('usia').apply(lambda g: (g['potensi'] - g['target']).mean())\n"
    "axes[2].plot(gap.index, gap.values, 'o-', color=CFG.SCRATCH); axes[2].axhline(0, color=CFG.REFERENCE, ls='--')\n"
    "axes[2].set_xlabel('usia'); axes[2].set_ylabel('mean potensi - target'); axes[2].set_title('Potential gap by age')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_relations.png'); plt.show()"
))

# [reg 37]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> `reaksi` correlates 0.88 with the rating, but the correlations change completely by position. For goalkeepers the `kiper_*` attributes reach about 0.95, while for outfield players they are irrelevant and passing and ball control matter instead. A single global slope per attribute cannot fit both, which motivates position x attribute interactions.\n"
    "\n"
    "> The gap between potential and rating shrinks steadily with age and is about zero from 29 on, so `potensi` means different things at different ages. Log wage is close to linear in the rating."
))

# [reg eda shape]
cells.append(md(
    "### Mean Rating per Bin\n"
    "\n"
    "Each of six key features is cut into up to 20 quantile bins of the training rows, and the mean rating is drawn per bin with a band of one standard deviation. Money columns are shown on the log scale."
))

# [reg eda shape]
cells.append(code(
    "def mean_per_bin(x, y, bins=20):\n"
    "    x = np.asarray(x, float)\n"
    "    ok = np.isfinite(x)\n"
    "    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)[1:-1]))\n"
    "    code = np.searchsorted(edges, x[ok], side='right')\n"
    "    return pd.DataFrame({'bin': code, 'x': x[ok], 'y': y[ok]}).groupby('bin').agg(x=('x', 'median'), mean=('y', 'mean'), sd=('y', 'std'), n=('y', 'size'))\n"
    "\n"
    "shape_cols = {'reaksi': train_df['reaksi'], 'potensi': train_df['potensi'], 'log nilai_pasar': np.log(train_df['nilai_pasar'].where(train_df['nilai_pasar'] > 0)),\n"
    "              'log gaji': np.log(train_df['gaji'].where(train_df['gaji'] > 0)), 'usia': train_df['usia'], 'ketenangan': train_df['ketenangan']}\n"
    "fig, axes = plt.subplots(2, 3, figsize=(12, 7))\n"
    "for ax, (name, col) in zip(axes.ravel(), shape_cols.items()):\n"
    "    frame = mean_per_bin(col.values, y_all)\n"
    "    ax.fill_between(frame['x'], frame['mean'] - frame['sd'], frame['mean'] + frame['sd'], color=CFG.SCRATCH, alpha=.15)\n"
    "    ax.plot(frame['x'], frame['mean'], 'o-', color=CFG.SCRATCH, ms=4)\n"
    "    ax.set_title(name, fontsize=11); ax.set_ylabel('mean rating')\n"
    "fig.suptitle('Mean rating per quantile bin (band: one standard deviation)', fontsize=14, fontweight='bold')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_rating_per_bin.png'); plt.show()\n"
    "sd_value = mean_per_bin(shape_cols['log nilai_pasar'].values, y_all)['sd']\n"
    "print(f'within-bin rating sd: log market value {sd_value.median():.2f}, reaksi {mean_per_bin(train_df[\"reaksi\"].values, y_all)[\"sd\"].median():.2f}, '\n"
    "      f'usia {mean_per_bin(train_df[\"usia\"].values, y_all)[\"sd\"].median():.2f}')"
))

# [reg eda shape insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Most relations are smooth but not straight. The mean rating rises almost linearly with `reaksi` and with the log market value, while age bends: the rating climbs by about 11 points from 17 to 29 and then stays flat. `ketenangan` is flat below about 45 and steep above it, and `potensi` flattens in the middle, where young high-potential players and older players with the same potential meet. The spread inside a bin is still large (a typical within-bin standard deviation of 2.8 points for the log market value and 3.0 for `reaksi`, 6.0 for age), so no single feature is enough. This is why the latent model uses thermometer codes on the key columns, money x age terms, and one slope per position group, and why the price columns are used again later through their own likelihood."
))

# [reg eda eta]
cells.append(md(
    "### Nonlinear Information about the Rating\n"
    "\n"
    "The correlation ratio $\\eta^2 = 1 - \\frac{\\sum_b \\sum_{i \\in b} (y_i - \\bar{y}_b)^2}{\\sum_i (y_i - \\bar{y})^2}$ is the share of the rating variance that the bin means of one feature explain, so it also captures nonlinear relations. It is compared with the squared Pearson correlation $r^2$, the share a straight line explains. Missing values form their own bin."
))

# [reg eda eta]
cells.append(code(
    "def eta_squared(x, y, bins=20):\n"
    "    x = np.asarray(x, float)\n"
    "    code = np.full(len(x), bins)\n"
    "    ok = np.isfinite(x)\n"
    "    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)[1:-1]))\n"
    "    code[ok] = np.searchsorted(edges, x[ok], side='right')\n"
    "    means = pd.Series(y).groupby(code).transform('mean').values\n"
    "    return 1 - np.sum((y - means) ** 2) / np.sum((y - y.mean()) ** 2)\n"
    "\n"
    "info = pd.DataFrame({'feature': NUMS})\n"
    "info['eta2'] = [eta_squared(train_df[c].values, y_all) for c in NUMS]\n"
    "info['r2_linear'] = [np.corrcoef(train_df[c].fillna(train_df[c].median()), y_all)[0, 1] ** 2 for c in NUMS]\n"
    "for c in CATS:\n"
    "    means = train_df.groupby(train_df[c].fillna('missing'))['target'].transform('mean').values\n"
    "    info.loc[len(info)] = [c, 1 - np.sum((y_all - means) ** 2) / np.sum((y_all - y_all.mean()) ** 2), np.nan]\n"
    "info = info.sort_values('eta2', ascending=False).reset_index(drop=True)\n"
    "fig, ax = plt.subplots(figsize=(10, 6))\n"
    "top = info.head(20)[::-1]\n"
    "ax.barh(top['feature'], top['eta2'], color=CFG.SCRATCH, label='$\\\\eta^2$ (bin means)')\n"
    "ax.barh(top['feature'], top['r2_linear'].fillna(0), color=CFG.REFERENCE, height=0.4, label='$r^2$ (straight line)')\n"
    "ax.set_xlabel('share of the rating variance explained by one feature'); ax.set_title('Top 20 features by correlation ratio'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_correlation_ratio.png'); plt.show()\n"
    "display(info.head(10).round(3))\n"
    "gk = train_df['posisi_utama'].eq('Kiper').values\n"
    "eta_gk = {c: eta_squared(train_df.loc[gk, c].values, y_all[gk]) for c in ['kiper_refleks', 'reaksi', 'umpan_pendek']}\n"
    "eta_out = {c: eta_squared(train_df.loc[~gk, c].values, y_all[~gk]) for c in ['kiper_refleks', 'reaksi', 'umpan_pendek']}\n"
    "print('eta2 within goalkeepers:', {k: round(v, 3) for k, v in eta_gk.items()})\n"
    "print('eta2 within outfield players:', {k: round(v, 3) for k, v in eta_out.items()})"
))

# [reg eda eta insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> `reaksi` alone explains 78% of the rating variance, with the same share for a straight line and for bin means, so its effect is linear. The money columns tell a different story: bin means of the release clause, the wage, and the market value explain 65% to 70% of the variance, but a straight line only 26% to 38%, because their relation is on the log scale. Position decides which attributes count. Within goalkeepers `kiper_refleks` explains 90% and `umpan_pendek` 23%; within outfield players `kiper_refleks` explains 0.3% and `umpan_pendek` 65%. Money columns are therefore log-transformed, and every skill attribute gets a separate slope per position group."
))

# [reg eda corr]
cells.append(md(
    "### Correlation Clusters\n"
    "\n"
    "The Spearman rank correlation of every pair of numeric features is clustered with average linkage on the distance $1 - |\\rho|$. Features that end in one cluster at $|\\rho| \\ge 0.8$ carry almost the same information."
))

# [reg eda corr]
cells.append(code(
    "ranked = train_df[NUMS].rank()\n"
    "ranked = ranked.fillna(ranked.median())\n"
    "rho = np.nan_to_num(np.corrcoef(ranked.values.T))\n"
    "dist = 1 - np.abs(rho)\n"
    "np.fill_diagonal(dist, 0)\n"
    "tree_link = linkage(squareform(dist, checks=False), method='average')\n"
    "order = leaves_list(tree_link)\n"
    "groups_corr = fcluster(tree_link, t=0.2, criterion='distance')\n"
    "clusters = [np.array(NUMS)[groups_corr == g].tolist() for g in np.unique(groups_corr) if (groups_corr == g).sum() > 1]\n"
    "fig, ax = plt.subplots(figsize=(10, 9))\n"
    "im = ax.imshow(np.abs(rho)[np.ix_(order, order)], cmap='Blues', vmin=0, vmax=1)\n"
    "ax.set_xticks(range(len(order)), np.array(NUMS)[order], rotation=90, fontsize=7)\n"
    "ax.set_yticks(range(len(order)), np.array(NUMS)[order], fontsize=7)\n"
    "ax.set_title('|Spearman correlation|, features ordered by cluster')\n"
    "fig.colorbar(im, ax=ax, shrink=0.7)\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_correlation_clusters.png'); plt.show()\n"
    "print(f'{len(clusters)} clusters with |rho| >= 0.8 cover {sum(map(len, clusters))} of {len(NUMS)} numeric features:')\n"
    "for c in sorted(clusters, key=len, reverse=True):\n"
    "    print('   ', c)"
))

# [reg eda corr insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Eight clusters reach |rho| >= 0.8 and cover 21 of the 45 numeric features: the shooting family (finishing, volleys, long shots, positioning, penalties), the defending family (interceptions, marking, standing and sliding tackles), pace (acceleration, sprint speed), passing, dribbling and ball control, set pieces, heading and jumping, and market value with release clause. Inside a cluster the columns are almost interchangeable, so their individual weights are poorly determined. L1 and L2 penalties keep those weights stable, and the market value and the release clause, although strongly correlated, are kept apart because they differ exactly in the club factor that the release-clause likelihood exploits."
))

# [reg eda pca]
cells.append(md(
    "### PCA Projection\n"
    "\n"
    "The numeric features are filled with the training median (money on the log scale), standardized, and projected on the first two principal components of the training rows, coloured by the rating. Goalkeepers are drawn with a different marker."
))

# [reg eda pca]
cells.append(code(
    "views = []\n"
    "for frame in (train_df[NUMS].copy(), test_df[NUMS].copy()):\n"
    "    for m in MONEY:\n"
    "        frame[m] = np.log(frame[m].where(frame[m] > 0))\n"
    "    views.append(frame)\n"
    "med = views[0].median()\n"
    "mu, sd = views[0].fillna(med).mean(), views[0].fillna(med).std().replace(0, 1)\n"
    "Z_eda = [((v.fillna(med) - mu) / sd).values for v in views]\n"
    "pca_eda = PCA(n_components=2, random_state=CFG.SEED).fit(Z_eda[0])\n"
    "P_tr, P_te = pca_eda.transform(Z_eda[0]), pca_eda.transform(Z_eda[1])\n"
    "gk_te = test_df['posisi_utama'].eq('Kiper').values\n"
    "fig, ax = plt.subplots(figsize=(8, 6))\n"
    "ax.scatter(P_te[:, 0], P_te[:, 1], s=3, color='#CBD5E1', label='test')\n"
    "sc = ax.scatter(P_tr[~gk, 0], P_tr[~gk, 1], c=y_all[~gk], s=3, cmap='viridis', label='train, outfield')\n"
    "ax.scatter(P_tr[gk, 0], P_tr[gk, 1], c=y_all[gk], s=6, marker='^', cmap='viridis', label='train, goalkeeper')\n"
    "ev = pca_eda.explained_variance_ratio_\n"
    "ax.set_xlabel(f'PC1 ({ev[0]:.1%} of the variance)'); ax.set_ylabel(f'PC2 ({ev[1]:.1%})')\n"
    "ax.set_title('First two principal components, coloured by rating'); ax.legend(markerscale=3)\n"
    "fig.colorbar(sc, ax=ax, label='rating')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_pca_by_rating.png'); plt.show()\n"
    "print(f'variance explained by PC1 + PC2: {ev.sum():.3f}; corr(PC1, rating) {np.corrcoef(P_tr[:, 0], y_all)[0, 1]:+.3f}, '\n"
    "      f'corr(PC2, rating) {np.corrcoef(P_tr[:, 1], y_all)[0, 1]:+.3f}')"
))

# [reg eda pca insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Two components hold 58.5% of the variance, much more than in the classification data, because the attributes move together in families. Goalkeepers form their own region, and the rating changes smoothly across the cloud (correlation 0.49 with each of the first two components), but rows of very different rating overlap. The test players cover the same region. Compressing to a few components would mix position groups that the rating formula treats differently, so PCA is not used (Dimensionality Reduction below confirms it with cross-validation)."
))

# [reg 38]
cells.append(md(
    "## Verify Data Quality\n"
    "\n"
    "This part covers missing values, noisy values, and the difference between the train and test distributions. The test features are only inspected here, and nothing is fitted on them."
))

# [reg 39]
cells.append(code(
    "quality = pd.DataFrame({'nan_train': train_df.isna().sum(), 'nan_test': test_df.isna().sum()})\n"
    "quality = quality[quality.nan_train > 0]\n"
    "quality['ks_shift'] = [ks_stat(train_df[c].values.astype(float), test_df[c].values.astype(float)) if c in NUMS else np.nan for c in quality.index]\n"
    "display(quality.round(4))\n"
    "lv = train_df['level_liga']\n"
    "print(f'level_liga whole numbers: {(lv == lv.round()).mean():.2%}, max distance to an integer: {(lv - lv.round()).abs().max():.3f}')\n"
    "print('zeros: nilai_pasar', int((train_df.nilai_pasar == 0).sum()), '| gaji', int((train_df.gaji == 0).sum()))\n"
    "print('duplicate feature rows:', int(train_df.drop(columns=['id', 'target']).duplicated().sum()))\n"
    "print('max KS shift over numeric features:', round(max(ks_stat(train_df[c].values.astype(float), test_df[c].values.astype(float)) for c in NUMS), 4))"
))

# [reg 40]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Ten columns have missing values, including the categorical `posisi_utama` (566 rows) and `tipe_badan` (1,427 rows), and the goalkeeper attributes `kiper_posisi` and `kiper_refleks`. `level_liga` is jittered around the integers 1 to 4. There are no duplicates, and the train/test shift is small (maximum KS 0.025), so the test players come from the same positions and leagues as the training players."
))

# [reg eda missing]
cells.append(md(
    "### Missingness and the Rating\n"
    "\n"
    "For every column with NaN the mean rating of the rows where it is missing is compared with the rows where it is present, with a two-sample z statistic. A zero market value or wage marks a player without a club and is counted separately."
))

# [reg eda missing]
cells.append(code(
    "rows = []\n"
    "for c in [c for c in train_df.columns if train_df[c].isna().any()] + ['nilai_pasar (0)', 'gaji (0)']:\n"
    "    miss = (train_df[c.split(' ')[0]] == 0).values if c.endswith('(0)') else train_df[c].isna().values\n"
    "    a, b = y_all[miss], y_all[~miss]\n"
    "    rows.append(dict(column=c, missing_rows=int(miss.sum()), mean_missing=a.mean(), mean_present=b.mean(),\n"
    "                     z=(a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))))\n"
    "miss_table = pd.DataFrame(rows).sort_values('z', key=np.abs, ascending=False)\n"
    "fig, ax = plt.subplots(figsize=(10, 5))\n"
    "x = np.arange(len(miss_table))\n"
    "ax.bar(x, miss_table['mean_missing'] - miss_table['mean_present'], color=CFG.SCRATCH)\n"
    "ax.axhline(0, color=CFG.REFERENCE, lw=1)\n"
    "ax.set_xticks(x, miss_table['column'], rotation=30, ha='right', fontsize=9)\n"
    "ax.set_ylabel('mean rating, missing - present'); ax.set_title('Rating shift where a value is missing')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_missing_vs_target.png'); plt.show()\n"
    "miss_table.round(3)"
))

# [reg eda missing insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Most NaN values look random: the mean rating with and without the value differs by less than 0.4 points for height, weight, acceleration, the goalkeeper attributes, body type, and position. Three patterns are real. The 61 players without a league level are the same as the 61 without a wage and are free agents, rated 5.3 points higher on average (z = 8.1). A zero market value (66 players) behaves the same way (z = 6.7). A missing release clause (992 players) goes with a rating 1.0 point higher (z = 5.1), consistent with leagues where clubs have no release clauses. Zero money therefore becomes NaN with its own indicator instead of a real price, and a missing price removes its likelihood from the final formula instead of being guessed."
))

# [reg eda noise]
cells.append(md(
    "### Noise in the Integer Columns\n"
    "\n"
    "In the source game the potential of a player at the end of his growth equals his rating. The distribution of `potensi - target` per age shows how far the observed potential moves away from that, and whether the rating itself is an integer."
))

# [reg eda noise]
cells.append(code(
    "gap = train_df['potensi'] - train_df['target']\n"
    "gap_by_age = pd.crosstab(train_df['usia'].clip(upper=36), gap.clip(-3, 3), normalize='index')\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "for g, color in [(-1, CFG.SKLEARN), (0, CFG.SCRATCH), (1, CFG.REFERENCE)]:\n"
    "    axes[0].plot(gap_by_age.index, gap_by_age[g], 'o-', color=color, label=f'potensi - target = {g:+d}')\n"
    "axes[0].plot(gap_by_age.index, gap_by_age.loc[:, [c for c in gap_by_age.columns if abs(c) > 1]].sum(1), 'o--', color='#94A3B8', label='|gap| >= 2')\n"
    "axes[0].set_xlabel('usia (36 = 36 and older)'); axes[0].set_ylabel('share of players'); axes[0].set_title('Potential gap by age'); axes[0].legend(fontsize=9)\n"
    "axes[1].hist(gap[train_df['usia'] >= 31], bins=np.arange(-3.5, 4.5), color=CFG.SCRATCH, rwidth=.85)\n"
    "axes[1].set_xlabel('potensi - target'); axes[1].set_ylabel('players'); axes[1].set_title('Players aged 31 and older')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_potential_noise.png'); plt.show()\n"
    "old = train_df['usia'] >= 31\n"
    "print('age >= 31, share of potensi - target in {-1, 0, +1}:', gap[old].value_counts(normalize=True).sort_index().round(3).to_dict())\n"
    "print(f'rating above potensi + 1: {np.mean(gap < -1):.4f} of all players; integer target: {bool(np.all(y_all == np.round(y_all)))}')"
))

# [reg eda noise insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> From age 31 the observed `potensi` sits one point below, at, or one point above the rating with almost equal shares (31.0%, 37.2%, 31.3%), and almost never further away. In the source game the potential of an older player equals his rating, so the competition added a uniform jitter of one step. Two rules follow and are used by the final prior: the rating is at most `potensi + 1` (violated by 0.09% of the players), and from age 29 it is within one point of `potensi`. The target is an integer, so the prediction is the mean of an integer distribution instead of a continuous value."
))

# [reg eda price]
cells.append(md(
    "### Market Value as a Function of the Rating\n"
    "\n"
    "The market value of a player in the source game follows from the rating, the age, the potential, and the position. If that holds here, the observed price points back to the integer rating. The left plot shows the log market value against the rating for outfield players of three ages with a potential gap of zero to two. The right plot shows how much the log value still varies among players who share age, potential, and rating."
))

# [reg eda price]
cells.append(code(
    "price = train_df['nilai_pasar'].where(train_df['nilai_pasar'] > 0)\n"
    "lv = np.log(price)\n"
    "frame = train_df.assign(lv=lv, gap=train_df['potensi'] - train_df['target'])\n"
    "outfield = ~frame['posisi_utama'].isin(['Kiper']) & frame['posisi_utama'].notna() & frame['lv'].notna()\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "for age, color in [(21, CFG.SCRATCH), (26, CFG.SKLEARN), (31, CFG.REFERENCE)]:\n"
    "    sel = frame[outfield & (frame['usia'] == age) & frame['gap'].between(0, 2)]\n"
    "    axes[0].scatter(sel['target'], sel['lv'], s=6, alpha=.5, color=color, label=f'usia {age}')\n"
    "axes[0].set_xlabel('rating'); axes[0].set_ylabel('log market value'); axes[0].set_title('Price against rating (potential gap 0 to 2)'); axes[0].legend()\n"
    "grp = frame[frame['lv'].notna()].groupby(['usia', 'potensi', 'target'])['lv']\n"
    "spread = grp.std()[grp.size() >= 5]\n"
    "axes[1].hist(spread, bins=40, color=CFG.SCRATCH)\n"
    "axes[1].set_xlabel('sd of log market value within (age, potential, rating)'); axes[1].set_ylabel('groups'); axes[1].set_title('Price noise at a fixed profile')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_price_vs_rating.png'); plt.show()\n"
    "step = frame[outfield & frame['gap'].between(0, 2)].groupby('target')['lv'].median().diff()\n"
    "ratio = np.log(train_df['klausul_pelepasan'] / price)\n"
    "print(f'median log-price step per rating point: {step.median():.3f}; median within-profile sd of log value: {spread.median():.3f} '\n"
    "      f'over {len(spread)} groups')\n"
    "print(f'log(release clause / market value): median {ratio.median():.3f}, sd {ratio.std():.3f}')"
))

# [reg eda price insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> At a fixed age and potential gap the log market value climbs in clear steps with the rating, about 0.18 per rating point, and the steps of different ages run parallel. Players who share age, potential, and rating differ by only 0.076 in log value (median), about 8%, which is less than half a rating step. The market value therefore points back to the integer rating much more sharply than the attributes do, after allowing one step of jitter in age and potential. The release clause behaves like the market value times a factor that differs between players (log ratio median 0.57, standard deviation 0.18), most plausibly set per club; the data has no club column. It is a weaker copy of the price unless players with the same factor can be found, which is why the final model searches its release-clause neighbours by league and wage level as well."
))

# [reg eda overlap]
cells.append(md(
    "### Duplicates, Train-Test Overlap, and Adversarial Validation\n"
    "\n"
    "Exact copies are searched on the full feature vector, and near copies by the distance to the nearest training row in the standardized space of the PCA above (leave-one-out inside the training set, and from each test row). A classifier is then asked to tell training rows from test rows: the from-scratch Logistic Regression of `src/kaggle/models.py` on the same space, scored with 5-fold cross-validation. An AUC near 0.5 means the two files come from the same distribution."
))

# [reg eda overlap]
cells.append(code(
    "key_tr = pd.util.hash_pandas_object(train_df.drop(columns=['id', 'target']).round(6), index=False)\n"
    "key_te = pd.util.hash_pandas_object(test_df.drop(columns=['id']).round(6), index=False)\n"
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
    "print('nearest-train distance quantiles', q, '| train (leave-one-out):', np.percentile(nn_tr, q).round(2),\n"
    "      '| test:', np.percentile(nn_te, q).round(2))\n"
    "X_adv = np.vstack(Z_eda)\n"
    "y_adv = np.r_[np.zeros(len(Z_eda[0]), int), np.ones(len(Z_eda[1]), int)]\n"
    "adv_oof = np.zeros(len(y_adv))\n"
    "for a, b in make_splits('cls', pd.DataFrame(X_adv), y_adv, seeds=(CFG.SEED,)):\n"
    "    adv_oof[b] = LogisticRegressionGD(penalty='l2', alpha=1e-3, n_iter=3000).fit(X_adv[a], y_adv[a]).predict_proba(X_adv[b])[:, 1]\n"
    "print(f'adversarial AUC (train vs test, 5-fold): {roc_auc_score(y_adv, adv_oof):.4f}')\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "bins_nn = np.linspace(0, np.percentile(np.r_[nn_tr, nn_te], 99), 50)\n"
    "ax.hist(nn_tr, bins=bins_nn, density=True, alpha=.6, color=CFG.SCRATCH, label='train to train (leave-one-out)')\n"
    "ax.hist(nn_te, bins=bins_nn, density=True, alpha=.6, color=CFG.REFERENCE, label='test to train')\n"
    "ax.set_xlabel('distance to the nearest training row'); ax.set_title('Near copies'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_duplicates_overlap.png'); plt.show()"
))

# [reg eda overlap insights]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> There are no exact duplicates within or across the files, and the nearest training player is as far from a test player as from another training player (median distance 2.75 and 2.76). The adversarial classifier reaches AUC 0.498, chance level. Train and test come from the same distribution, so repeated 5-fold cross-validation is a fair estimate of the test error."
))

# [reg 41]
cells.append(md(
    "---\n"
    "\n"
    "# Training and Validation Split <a name=\"4\"></a>\n"
    "\n"
    "---"
))

# [reg 42]
cells.append(md(
    "The split comes before data preparation so that validation data stays unseen. Only `train.csv` is split, and `test.csv` serves the Kaggle submission alone. An 80/20 split is used for the walkthrough and the library comparison. Model selection uses repeated 5-fold cross-validation (section 7)."
))

# [reg 43]
cells.append(code(
    "train_set, val_set = train_test_split(train_df, test_size=0.2, random_state=CFG.SEED)\n"
    "X_tr, y_tr = train_set.drop(columns='target'), train_set['target'].values.astype(float)\n"
    "X_va, y_va = val_set.drop(columns='target'), val_set['target'].values.astype(float)\n"
    "print(f'train {X_tr.shape} mean {y_tr.mean():.2f} | val {X_va.shape} mean {y_va.mean():.2f}')"
))

# [reg 44]
cells.append(md(
    "---\n"
    "\n"
    "# Data Preparation <a name=\"5\"></a>\n"
    "\n"
    "---"
))

# [reg 45]
cells.append(md(
    "Each process below applies where the data calls for it, and the Insights block under it records the reason for the decision. The cross-validation numbers quoted come from the experiment log, loaded below."
))

# [reg 46]
cells.append(md(
    "Preparation steps may use `sklearn`, but the submitted pipeline does not need it: the position classifier is the from-scratch `SoftmaxRegressionGD` (`src/kaggle/models.py`). Every statistic comes from the training split only, then transforms the other sets. The steps are implemented in `RegPrep` (`src/kaggle/prep.py`)."
))

# [reg 47]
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

# [reg 48]
cells.append(code(
    "def rmse(y, p):\n"
    "    return float(np.sqrt(mean_squared_error(y, p)))\n"
    "\n"
    "BEST = FINAL['regression_1']"
))

# [reg 49]
cells.append(md(
    "## Select Data\n"
    "\n"
    "Selection decides which records and attributes stay. The `id` is dropped, since it has no relation to the target. All players are kept. Dropping the money columns was tested, because money is a consequence of the rating rather than a cause."
))

# [reg 50]
cells.append(code(
    "print('corr(id as number, target):', round(np.corrcoef(train_df['id'].apply(lambda s: int(s, 16)), y_all)[0, 1], 4))\n"
    "cv_table(['grp_fs_linimp_soft', 'soft_drop_money'])"
))

# [reg 51]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Money stays. Without it, RMSE gets worse by 0.012, because market value and wage carry information about the rating that the listed attributes do not fully explain."
))

# [reg 52]
cells.append(md(
    "## Clean Data\n"
    "\n"
    "Cleaning raises data quality to the level the chosen models need."
))

# [reg 53]
cells.append(md(
    "### Missing Values\n"
    "\n"
    "A median is a poor guess for a goalkeeper's missing `kiper_refleks`, because the median player is an outfield player. Each numeric column with NaN is therefore predicted by least squares, with one regression per missingness pattern: the predictors are the columns complete in training plus every other column observed in that pattern (the pattern submodel of Mercaldo and Blume, Biostatistics 2020). A missing market value is then predicted from the release clause when it is known (log values correlate at 0.99), and a missing league level from the money columns. Goalkeepers get their own regressions, since their GK attributes live on another scale. Patterns with fewer than 200 complete training rows fall back to the complete columns only. A missing position is predicted by a from-scratch softmax regression on every standardized numeric column (attributes, money, league level), their squares, and left-foot and build indicators, and its one-hot vector is replaced by the predicted probabilities (soft imputation). An imputed money value is only a guess from the other columns, so every term built from a money column gets a second copy multiplied by that column's missing indicator: imputed money gets its own slopes. A zero market value or wage (77 training rows, players without a club, most of them without a league level) is not a price, so it is set to NaN before the log and imputed like any other missing value."
))

# [reg 54]
cells.append(code(
    "imp = RegPrep(**BEST['prep']).fit(X_tr, y_tr)\n"
    "print('imputed columns:', sorted({k for k, _ in imp.imp_}), '| pattern models:', len(imp.imp_pat_))\n"
    "# recovery check: hide observed market values in the validation split and impute them back\n"
    "rows = X_va[X_va['nilai_pasar'].notna() & X_va['klausul_pelepasan'].notna()]\n"
    "hidden = rows.copy(); hidden['nilai_pasar'] = np.nan\n"
    "truth = np.log1p(rows['nilai_pasar'].values)\n"
    "base_imp = RegPrep(**dict(BEST['prep'], impute_chain=False, impute_gk=False)).fit(X_tr, y_tr)\n"
    "for label, pr in (('complete columns only', base_imp), ('per pattern', imp)):\n"
    "    est = pr._numeric_frame(pr._base(hidden))['nilai_pasar'].values\n"
    "    print(f'log market value imputed from {label:22s} RMSE {np.sqrt(np.mean((est - truth) ** 2)):.3f}')\n"
    "miss, proba = imp._pos_proba(imp._base(X_va), imp._numeric_frame(imp._base(X_va)))\n"
    "print(f'validation rows with missing position: {miss.sum()}, mean top class probability {proba.max(1).mean():.3f}')\n"
    "print('position classifier:', type(imp.pos_clf_).__name__, '| iterations', imp.pos_clf_.n_iter_)\n"
    "cv_table(['grp_fs_a1e-4', 'grp_fs_centroid', 'grp_fs_linimp', 'grp_fs_linimp_clf', 'grp_fs_linimp_soft',\n"
    "          'b6_money_cross', 'r2_sm_C1', 'r2_pf_attrs_cat', 'r2_money_nanx', 'r2_t16_nanx_pf',\n"
    "          'r3_chain', 'r3_impgk', 'r3_chain_gk', 'r3_pattern', 'r3_pattern_gk', 'r3_pat_sq', 'r3_pat_nonanx',\n"
    "          'r3_pgsta', 'r3_pf_all_sq', 'r3_pt', 'r4_zero'])"
))

# [reg 55]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Model-based imputation is the second largest gain of the study. Least squares imputation lowers RMSE from 0.572 to 0.492, mostly by fixing goalkeepers with missing goalkeeper attributes. Soft position imputation then reaches 0.423, against 0.428 for the hard label and 0.523 for the nearest centroid, because a player whose position is uncertain gets a blend of the position formulas instead of one possibly wrong formula.\n"
    "\n"
    "> Replacing scikit-learn's `LogisticRegression` with the from-scratch softmax gives the same CV (0.40939 against 0.40937, inside the paired noise), and adding the foot and build indicators to the classifier gains 0.0003. Taking the larger of the nine position predictions instead of the blend was much worse (0.76 against 0.60 RMSE on the missing-position rows), so the listed position is not simply the best-rated one. Separate slopes for imputed money lower RMSE by 0.0013: an imputed value should not get the weight of an observed one.\n"
    "\n"
    "> Round 3 found that the imputer ignored the strongest predictor of a missing money value: the other money column, which was not a predictor because it also has NaN. Predicting each missing money column from the other one when it is observed lowers CV RMSE by 0.0083, the largest single gain since round 1, and one regression per missingness pattern lowers it by a further 0.0041. Most of the gain shows on rows without any missing money: the money thermometer is shared between observed and imputed values, so badly imputed values had been bending the shared shape. Separate goalkeeper regressions add 0.0003 to 0.0006 and squares in the position classifier 0.0011, and giving the classifier the money and level columns as well (with squares) another 0.0005. The imputed-money slopes are still needed: without them RMSE rises by 0.006.\n"
    "\n"
    "> Round 4 found that a zero market value or wage was used as a real value. log1p(0) sits 11 to 17 units below every real money value, so these 77 rows were extreme leverage points, and since all of them miss the release clause, the clause imputed from a zero market value was extrapolated far outside the data. Treating the zero as missing lowers CV RMSE by 0.0063, every one of the 15 folds improves, and two thirds of the gain is on other rows (rows missing only the release clause go from 0.380 to 0.350), whose imputed-money slopes had been bent by the zero rows."
))

# [reg 56]
cells.append(md(
    "### Duplicates\n"
    "\n"
    "This part checks repeated records."
))

# [reg 57]
cells.append(code(
    "print('duplicate rows (features):', int(train_df.drop(columns=['id', 'target']).duplicated().sum()))\n"
    "print('duplicate ids:', int(train_df['id'].duplicated().sum()))"
))

# [reg 58]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> There are no duplicate players, so no rows are removed."
))

# [reg 59]
cells.append(md(
    "### Outliers\n"
    "\n"
    "Money columns are heavily right-skewed and contain a few zeros. `log1p` handles both. The target itself lies in the documented range, and predictions are clipped to [47, 91]."
))

# [reg 60]
cells.append(code(
    "print('skew before/after log1p:', {c: (round(train_df[c].skew(), 2), round(np.log1p(train_df[c]).skew(), 2)) for c in MONEY})\n"
    "cv_table(['lin_minimal', 'lin_log_money', 'soft_a1e-5', 'soft_noclip'])"
))

# [reg 61]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> `log1p` on money lowers RMSE from 1.70 to 1.41 in the plain linear model, since the relation between the rating and log money is close to linear. Clipping never changes a cross-validation prediction here and is kept only as a safety bound for the test set."
))

# [reg 62]
cells.append(md(
    "### Data Errors\n"
    "\n"
    "`level_liga` should be an integer league level but carries small jitter. It is rounded to the nearest integer. `tipe_badan` combines a build and a height band in one string, so it is split into two attributes."
))

# [reg 63]
cells.append(code(
    "print('rounded level counts:', train_df['level_liga'].round().value_counts().sort_index().to_dict())\n"
    "print('body type split example:', imp._cat_frame(imp._base(X_va.head(3)), imp._numeric_frame(imp._base(X_va.head(3))))['build'].tolist(),\n"
    "      imp._cat_frame(imp._base(X_va.head(3)), imp._numeric_frame(imp._base(X_va.head(3))))['band'].tolist())\n"
    "cv_table(['lin_minimal', 'lin_round_level', 'lin_body_split', 'lin_all_clean'])"
))

# [reg 64]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Rounding recovers four clean league levels (9,421 / 2,045 / 894 / 462 rows). Each cleaning step alone is within noise, but all of them together with log money bring the plain linear model from 1.70 to 1.33."
))

# [reg 65]
cells.append(md(
    "## Construct Data\n"
    "\n"
    "Construction derives attributes and transforms values for modeling."
))

# [reg 66]
cells.append(md(
    "### Attribute Construction\n"
    "\n"
    "The main construction is position group x skill attribute: every one of the nine position groups (GK, CB, FB, DM, CM, AM, WM, W, ST) gets its own slope on every skill attribute. Smaller additions are squares of the strongest attributes, age one-hot terms, and log money multiplied by age, league level, potential, and itself, since the market value of a given rating depends on those factors. Finally a thermometer code $[x \\ge q_i]$ over 16 training quantiles plus the 97th and 99th percentiles is added for `reaksi`, `potensi`, `ketenangan`, `usia`, and the three money columns, so the model can bend at the top of the rating scale, where the round 1 model underpredicted by about 0.4. The age one-hot runs from 17 to 38, so players over 33 get their own age terms.\n"
    "\n"
    "Round 4 adds varying-coefficient terms (Hastie and Tibshirani, JRSS-B 1993): for a pair (a, b), the thermometer bits of a multiply the standardized column b, so the slope of b changes in steps with the level of a. Eight pairs are fixed: the age slope varies with `potensi`, `reaksi`, `nilai_pasar`, and `gaji`, the `potensi` and `reaksi` slopes vary with age, and `potensi` and `reaksi` vary with each other. Four more pairs are chosen inside the training data by a score test on the residuals of a ridge fit of the matrix above; on the full training set it picks the age bits times `akselerasi`, `posisi_mental`, `tendangan_voli`, and `penyelesaian`."
))

# [reg 67]
cells.append(code(
    "Xt = imp.transform(X_tr)\n"
    "names = pd.Series(imp.names_)\n"
    "print('total columns:', len(names), '| position interactions:', names.str.contains(r'^[A-Z]{1,2}\\*').sum(),\n"
    "      '| products:', len(BEST['prep']['poly']), '| age one-hot:', names.str.startswith('age=').sum(),\n"
    "      '| thermometer:', (names.str.startswith('thr_') & ~names.str.contains('*', regex=False)).sum(),\n"
    "      '| varying coefficients:', (names.str.startswith('thr_') & names.str.contains('*', regex=False)).sum(),\n"
    "      '| imputed-money slopes:', names.str.startswith('nan_').sum() - len(imp.nan_cols_))\n"
    "print('score-test pairs:', imp.thermo_x_[len(BEST['prep']['thermo_x']):])\n"
    "cv_table(['lin_all_clean', 'lin_inter_gk', 'lin_inter_pos', 'lin_inter_group', 'soft_inter_attrs', 'attrs_age_oh', 'combo_money_all', 'm_pot',\n"
    "          'r2_thermo_key16', 'r2_t16_nanx', 'r2_t16_nanx_pf', 'r2_t32_nanx', 'r2_t16all_nanx', 'r2_gk_full',\n"
    "          'r3_pattern', 'r3_pat_top', 'r3_pat_age38', 'r3_pgs', 'r3_pgsta', 'r3_pgsta_top3', 'r3_pgsta_age40',\n"
    "          'r3_thr_s0.5', 'r3_pt', 'r3_pa_thr0.35', 'r4_zero', 'r4_z_bot', 'r4_z_tx', 'r4_tx_rev', 'r4_tx_pr',\n"
    "          'r4_tx_rep', 'r4_tx_money', 'r4_txall', 'r4_txk4', 'r4_txk8'])"
))

# [reg 68]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Position interactions are the decisive step: RMSE falls from 1.33 to 0.58, which shows the rating really is a different weighted sum for each position. Nine groups beat the twelve raw positions because left and right variants share a formula and fewer parameters are estimated. Restricting interactions to skill attributes, the age one-hot, and the money interactions each add a smaller, significant gain. The thermometer on the key columns is the largest round 2 gain (0.0028), and with the imputed-money slopes and the better position classifier the CV reaches 0.4047. A thermometer on every column overfits (0.414), 32 bins are worse than 16, and a separate goalkeeper copy of the age and money terms adds nothing, because the goalkeeper x attribute interactions already carry the keeper formula. In round 3 the two extra top edges (0.0010) and the age one-hot up to 38 (0.0011) each help on the pattern-imputation base, and together with the classifier squares they bring CV to 0.3888 (0.3881 with the classifier and thermometer changes below). More top edges (95/98/99.5) and ages up to 40 add nothing more.\n"
    "\n"
    "> Twice the L1 on the thermometer block (its columns are multiplied by 0.5 after standardization) adds a small but consistent 0.00014: the shape weights need more shrinkage than the linear terms.\n"
    "\n"
    "> The varying-coefficient terms are the second large gain of round 4. Among rows predicted above 78 the residual correlated with age, reactions, and potential, so older strong players were under-predicted. Letting the age slope vary with potential and reactions lowers CV RMSE by 0.0018, the three extensions (age-varying potential and reactions slopes, potential x reactions, money-varying age slope) by 0.0021 together, and the four score-test pairs by a further 0.0008. Eight score-test pairs are worse than four, and a reputation slope that varies with the level is worse too, since the reputation one-hot already carries the bonus."
))

# [reg 69]
cells.append(md(
    "### Feature Scaling\n"
    "\n"
    "Every column of the final matrix, including one-hot and interaction columns, is standardized with the training mean and standard deviation. This is required for gradient descent and makes one penalty fair across columns. The thermometer columns are then multiplied by 0.5, so with L1 their weights get twice the penalty."
))

# [reg 70]
cells.append(code(
    "print('train column means (max |.|):', np.abs(Xt.mean(0)).max().round(8), '| std min/max:', Xt.std(0).min().round(3), Xt.std(0).max().round(3))\n"
    "cv_table(['lin_inter_group', 'grp_fs_a1e-4'])"
))

# [reg 71]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Standardizing the interaction columns lowers RMSE from 0.580 to 0.572 and halves the training time, because the gradient descent problem becomes better conditioned."
))

# [reg 72]
cells.append(md(
    "### Encoding\n"
    "\n"
    "Categorical attributes are one-hot encoded with the first level as reference: position group, dominant foot, build, and height band. A level never seen in training becomes an all-zero row, and a missing position uses the soft probabilities described above."
))

# [reg 73]
cells.append(code(
    "print({k: v for k, v in imp.levels_.items()})"
))

# [reg 74]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> `Unik` builds have a mean rating of 80 against about 66 for the others, so the build indicator carries real signal. Splitting the build from the height band lets each part get its own weight."
))

# [reg 75]
cells.append(md(
    "### Dimensionality Reduction\n"
    "\n"
    "PCA is fitted on the training split, on the final matrix and on the plain matrix without interactions."
))

# [reg 76]
cells.append(code(
    "cv_table(['m_pot', 'b6_pca0.99', 'b6_pca100', 'plain_pca20'])"
))

# [reg 77]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> PCA makes every variant worse. The position-specific formulas live in sparse interaction columns, and mixing them into principal components destroys exactly the structure that makes the model accurate. PCA is not used."
))

# [reg 78]
cells.append(md(
    "## Class Balance\n"
    "\n"
    "This part normally covers class proportions. The task is regression, so the target distribution is checked instead."
))

# [reg 79]
cells.append(code(
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "ax.hist(y_tr, bins=np.arange(46.5, 92.5), color=CFG.SCRATCH)\n"
    "ax.set_xlabel('overall rating'); ax.set_ylabel('players'); ax.set_title('Target distribution (training split)')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'eda_target_distribution.png'); plt.show()\n"
    "print('integer target:', bool(np.all(y_all == np.round(y_all))))\n"
    "cv_table(['r2_sm_C1', 'r2_round'])"
))

# [reg 80]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The rating is unimodal and roughly symmetric around 66, with thin tails towards 47 and 91. No resampling is needed, and the squared loss of linear regression matches the RMSE metric directly. Every rating is an integer, but rounding the predictions raises CV RMSE from 0.409 to 0.472: the residual (about 0.4) is too large for rounding to land on the right integer often enough, so predictions stay continuous."
))

# [reg 81]
cells.append(md(
    "## Format Data\n"
    "\n"
    "Formatting produces the structure the model reads: a dense, standardized float64 matrix with no NaN."
))

# [reg 82]
cells.append(code(
    "Xv = imp.transform(X_va)\n"
    "print('matrix:', Xt.shape, Xt.dtype, '| NaN:', int(np.isnan(Xt).sum()), '| val:', Xv.shape)"
))

# [reg 83]
cells.append(md(
    "---\n"
    "\n"
    "# Preparation Pipeline <a name=\"6\"></a>\n"
    "\n"
    "---"
))

# [reg 84]
cells.append(md(
    "The pipeline combines the preparation steps so they run in one consistent order. `RegPrep.fit` learns every statistic, imputation model, and the position classifier from the rows it receives, and `transform` only applies them."
))

# [reg 85]
cells.append(code(
    "def prepare(cfg, X_fit, y_fit, *others):\n"
    "    prep = RegPrep(**cfg['prep']).fit(X_fit, y_fit)\n"
    "    return prep, [prep.transform(X_fit)] + [prep.transform(o) for o in others]\n"
    "\n"
    "for name in ('regression_1', 'regression_2'):\n"
    "    p, (a, b) = prepare(FINAL[name], X_tr, y_tr, X_va)\n"
    "    print(f'{name}: train {a.shape}  val {b.shape}')\n"
    "    print('    config:', FINAL[name]['prep'])"
))

# [reg 86]
cells.append(md(
    "---\n"
    "\n"
    "# Modeling and Validation <a name=\"7\"></a>\n"
    "\n"
    "---"
))

# [reg 87]
cells.append(md(
    "The Linear Regression subsection belongs to Tiara (G-01 to G-05, `docs/TEAM.md`): replace the Kaggle model with the ported one from `src/models/linear_regression.py` and fill the optimizer slot. The other subsections are kept from the template and say why each algorithm is not used for this target."
))

# [reg 88]
cells.append(md(
    "The target is `target`, the overall rating. The model is the course version `LinearRegressionScratch`, implemented from scratch with NumPy in `src/models/linear_regression.py` (G-01 to G-04). The Kaggle Submission section keeps the frozen `LinearRegressionGD` above, the same algorithm, so the submission files stay reproducible. The classification models of the template are listed below for completeness."
))

# [reg 89]
cells.append(md(
    "## K-Nearest Neighbors\n"
    "\n"
    "This part covers the nearest neighbor classifier and its validation."
))

# [reg 90]
cells.append(md(
    "Not used in this notebook. KNN regression was tried in round 5 and scored a CV RMSE of about 1.20, far worse than Linear Regression (`output/experiments/regression_log.md`). KNN classification is in `notebook_classification.ipynb`."
))

# [reg 91]
cells.append(md(
    "## Decision Tree Learning\n"
    "\n"
    "This part covers one chosen variant, which is ID3, C4.5, or CART, and its validation."
))

# [reg 92]
cells.append(md(
    "Not used in this notebook. C4.5 is a classifier and the regression target is continuous. C4.5 is built and evaluated in `notebook_classification.ipynb`."
))

# [reg 93]
cells.append(md(
    "## Logistic Regression\n"
    "\n"
    "This part covers the model with L1, L2, and Elastic Net regularization."
))

# [reg 94]
cells.append(md(
    "Not used in this notebook for the same reason. Logistic Regression is evaluated in `notebook_classification.ipynb`."
))

# [reg 95]
cells.append(md(
    "## Naive Bayes\n"
    "\n"
    "This part covers the Naive Bayes classifier and its validation."
))

# [reg 96]
cells.append(md(
    "Not used in this notebook for the same reason. Naive Bayes is evaluated in `notebook_classification.ipynb`."
))

# [reg 97]
cells.append(md(
    "## Linear Regression\n"
    "\n"
    "This part covers the from-scratch Linear Regression, `LinearRegressionScratch` in `src/models/linear_regression.py`. The loss is $\\frac{1}{2n}\\lVert Xw + b - y\\rVert^2$ plus $\\frac{\\alpha}{2}\\lVert w\\rVert_2^2$ (L2) or $\\alpha\\lVert w\\rVert_1$ (L1), and the bias $b$ is never penalized. Training is gradient descent: batch (`batch_size=None`, step size $1/L$, where $L$ comes from the spectral norm of the data) or mini-batch (`batch_size=m`, rows shuffled with a fixed seed every epoch). L1 uses the proximal soft-threshold step, which sets small weights to exactly zero. On the large interaction matrix the models use Nesterov momentum with adaptive restart (`optimizer='nesterov'`, the G-05 candidate), because plain gradient descent converges too slowly there. The normal equation is fitted as a comparator only."
))

# [reg 98]
cells.append(code(
    "from src.models.linear_regression import LinearRegressionScratch\n"
    "\n"
    "results = {}\n"
    "\n"
    "def record(name, pred):\n"
    "    pred = np.clip(pred, Y_MIN, Y_MAX)\n"
    "    results[name] = dict(MAE=mean_absolute_error(y_va, pred), RMSE=rmse(y_va, pred), R2=r2_score(y_va, pred), pred=pred)\n"
    "    print(f\"{name:30s} MAE {results[name]['MAE']:.4f}  RMSE {results[name]['RMSE']:.4f}  R2 {results[name]['R2']:.5f}\")\n"
    "\n"
    "plain = RegPrep(final_scale=True, impute='linear', pos_impute='soft').fit(X_tr, y_tr)\n"
    "Ptr, Pva = plain.transform(X_tr), plain.transform(X_va)\n"
    "gd_plain = LinearRegressionScratch(optimizer='nesterov', n_iter=20000, tol=1e-7).fit(Ptr, y_tr)\n"
    "record('GD, no interactions', gd_plain.predict(Pva))\n"
    "\n"
    "a2 = 1e-5\n"
    "gd_models = {\n"
    "    'GD, no penalty': LinearRegressionScratch(optimizer='nesterov', n_iter=20000, tol=1e-7),\n"
    "    'GD + L2 (alpha 1e-5)': LinearRegressionScratch(penalty='l2', alpha=a2, optimizer='nesterov', n_iter=20000, tol=1e-7),\n"
    "    'GD + L1 (alpha 2e-4)': LinearRegressionScratch(penalty='l1', alpha=2e-4, optimizer='nesterov', n_iter=20000, tol=1e-7),\n"
    "    'Normal equation + L2 (alpha 1e-5)': LinearRegressionScratch(penalty='l2', alpha=a2, solver='normal'),\n"
    "}\n"
    "for name, m in gd_models.items():\n"
    "    m.fit(Xt, y_tr)\n"
    "    record(name, m.predict(Xv))\n"
    "    if m.solver == 'gd':\n"
    "        print(f'    iterations {m.n_iter_}, zero weights {(m.coef_ == 0).sum()} of {m.coef_.size}')\n"
    "# the target is an integer: predict the mean of round(f), f ~ N(Xw + b, sigma^2) (see Improvements below)\n"
    "sig_va = sigma_rows(FINAL['regression_1'], X_va)\n"
    "record('GD + L1 (alpha 2e-4), rounded mean', rounded_mean(gd_models['GD + L1 (alpha 2e-4)'].predict(Xv), sig_va))\n"
    "# the integer rating is at most potensi + 1, and within potensi +- 1 from age 29 (support of the rounded value)\n"
    "sup_va = support_rows(FINAL['regression_1'], X_va)\n"
    "record('GD + L1, rounded mean, potensi support', rounded_mean(gd_models['GD + L1 (alpha 2e-4)'].predict(Xv), sig_va, support=sup_va))\n"
    "record('GD + L2 (alpha 1e-5), rounded mean', rounded_mean(gd_models['GD + L2 (alpha 1e-5)'].predict(Xv), sig_va))\n"
    "\n"
    "# other from-scratch regressors of the references, on the plain numeric columns of the same matrix\n"
    "num = np.array([not any(t in n for t in ('=', '*', 'thr_', 'nan_', 'rep_')) for n in imp.names_])\n"
    "record('KNN regression k=10, correlation weights', KNN(k=10, learn='corr', task='reg').fit(Xt[:, num], y_tr).predict(Xv[:, num]))\n"
    "record('CART regression tree (depth 10, leaf 10)', RegressionTree(max_depth=10, min_samples_leaf=10).fit(Xt[:, num], y_tr).predict(Xv[:, num]))\n"
    "diff = np.abs(gd_models['GD + L2 (alpha 1e-5)'].coef_ - gd_models['Normal equation + L2 (alpha 1e-5)'].coef_).max()\n"
    "print(f'max |w_GD - w_normal| = {diff:.2e}')"
))

# [reg 99]
cells.append(code(
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "for name in ('GD, no penalty', 'GD + L2 (alpha 1e-5)', 'GD + L1 (alpha 2e-4)'):\n"
    "    h = np.array(gd_models[name].history_)\n"
    "    ax.plot(h - h.min() + 1e-9, label=name)\n"
    "ax.set_yscale('log'); ax.set_xlabel('iteration'); ax.set_ylabel('objective - final objective')\n"
    "ax.set_title('Gradient descent convergence'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'linreg_training_loss.png'); plt.show()"
))

# [reg 100]
cells.append(md(
    "### Batch and Mini-Batch Gradient Descent\n"
    "\n"
    "The spec asks for batch or mini-batch gradient descent. Both are fitted below on the plain matrix (no interaction terms) without momentum, next to the normal equation with the same small L2 penalty (alpha 1e-5, which keeps $X^\\top X$ invertible when one-hot columns are collinear)."
))

# [reg 101]
cells.append(code(
    "variants = {\n"
    "    'Batch GD, no interactions': LinearRegressionScratch(penalty='l2', alpha=a2, n_iter=20000, tol=1e-7),\n"
    "    'Mini-batch GD (256), no interactions': LinearRegressionScratch(penalty='l2', alpha=a2, batch_size=256, n_iter=300,\n"
    "                                                                    random_state=CFG.SEED),\n"
    "    'Normal equation, no interactions': LinearRegressionScratch(penalty='l2', alpha=a2, solver='normal'),\n"
    "}\n"
    "for name, m in variants.items():\n"
    "    m.fit(Ptr, y_tr)\n"
    "    record(name, m.predict(Pva))\n"
    "w_ne = variants['Normal equation, no interactions'].coef_\n"
    "for name in ('Batch GD, no interactions', 'Mini-batch GD (256), no interactions'):\n"
    "    m = variants[name]\n"
    "    print(f'{name}: {m.n_iter_} iterations or epochs, max |w - w_normal| = {np.abs(m.coef_ - w_ne).max():.2e}')\n"
    "\n"
    "# objective of the normal-equation solution, the minimum both gradient descent runs move toward\n"
    "ne = variants['Normal equation, no interactions']\n"
    "r = Ptr @ ne.coef_ + ne.intercept_ - y_tr\n"
    "j_min = 0.5 * np.mean(r * r) + 0.5 * a2 * ne.coef_ @ ne.coef_\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "for name, ls in (('Batch GD, no interactions', '-'), ('Mini-batch GD (256), no interactions', '--')):\n"
    "    h = np.array(variants[name].history_)\n"
    "    ax.plot(np.arange(1, len(h) + 1), np.maximum(h - j_min, 1e-12), color=CFG.SCRATCH, ls=ls, label=name.split(',')[0])\n"
    "ax.set_xscale('log'); ax.set_yscale('log')\n"
    "ax.set_xlabel('iteration (batch) or epoch (mini-batch)'); ax.set_ylabel('objective - normal-equation objective')\n"
    "ax.set_title('Batch vs mini-batch gradient descent'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'linreg_batch_vs_minibatch_loss.png'); plt.show()"
))

# [reg 102]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Batch gradient descent without momentum reaches the normal-equation solution on the plain matrix: after 13,849 iterations the weights differ by at most 1.71e-4, and the validation scores are the same (MAE 0.9257, RMSE 1.1932, R² 0.97082). Its objective only goes down, as the step 1/L guarantees, and ends about 1e-10 above the normal-equation objective. Mini-batch gradient descent (batch 256, 300 epochs) is still converging when it stops: its objective is still about 3e-2 above the minimum and falling, its weights differ from the normal equation by up to 0.96, and its validation RMSE is 1.2153 (R² 0.96974), 0.022 worse than batch. The reason is the step size. To stay safe for every batch, the mini-batch step uses the largest row norm instead of the curvature of the full data, so each step is much smaller. More epochs would likely close the gap.\n"
    "\n"
    "> Gradient descent reaches the normal equation solution: at this tolerance (1e-7) the L2 weights differ by at most 0.03 in standardized units (a few nearly collinear columns converge last) and the validation errors agree to four decimals. The submitted models run to tolerance 1e-9, where the test predictions agree within 7.1e-5. The interaction features cut RMSE to roughly a third of the plain linear model (1.19 to 0.38). L1 sets about 21% of the weights to exactly zero and gives the lowest error, but the differences between the penalties on one split are only in the fourth decimal."
))

# [reg 103]
cells.append(md(
    "### Bonus: Optimization Algorithm for Linear Regression\n"
    "\n"
    "> **Owner:** Tiara (G-05). Explain the method and cite its reference; methods taught in class earn nothing.\n"
    "\n"
    "**Method: Nesterov's accelerated gradient (FISTA for the L1 penalty) with adaptive restart**, `LinearRegressionScratch(optimizer='nesterov')`.\n"
    "\n"
    "Plain gradient descent takes every step from the current point $w_k$: $w_{k+1} = w_k - \\frac{1}{L}\\nabla J(w_k)$. When features are strongly correlated, the loss surface is a long narrow valley, so the steps zig-zag across the valley and move slowly along it. Nesterov's method first moves along the previous step (\"momentum\") and then takes the gradient step from that look-ahead point:\n"
    "\n"
    "$$v_k = w_k + \\beta_k (w_k - w_{k-1}), \\qquad w_{k+1} = v_k - \\tfrac{1}{L}\\nabla J(v_k), \\qquad t_{k+1} = \\tfrac{1 + \\sqrt{1 + 4t_k^2}}{2}, \\quad \\beta_k = \\tfrac{t_k - 1}{t_{k+1}}, \\quad t_1 = 1.$$\n"
    "\n"
    "With L1, the soft-threshold step is applied after the gradient step (FISTA). Each iteration still costs one gradient, like plain gradient descent, but the gap to the minimum shrinks as $O(1/k^2)$ instead of $O(1/k)$ for convex losses with a Lipschitz gradient, such as the squared loss with an L1 or L2 penalty [Beck and Teboulle 2009, Theorems 3.1 and 4.4]. Momentum can overshoot, so whenever the step points uphill ($(v_k - w_{k+1})^\\top (w_{k+1} - w_k) > 0$), $t$ is reset to 1 and the momentum starts again (adaptive restart, O'Donoghue and Candès 2015).\n"
    "\n"
    "**Why it counts as not taught.** The course teaches stochastic gradient ascent [16] and the spec names batch and mini-batch gradient descent. Momentum and acceleration appear in none of the lectures or references [1] to [26], and they are not on the taught list in `docs/CONSTRAINT.md` section 6 (Q-02). The comparison below uses the same loss, step size $1/L$, starting point, and stopping rule (largest change below `tol` = 1e-7) for both optimizers, so the only difference is the momentum.\n"
    "\n"
    "**References**\n"
    "\n"
    "- Y. Nesterov, \"A method for solving the convex programming problem with convergence rate $O(1/k^2)$,\" *Soviet Mathematics Doklady*, vol. 27, no. 2, pp. 372–376, 1983.\n"
    "- A. Beck and M. Teboulle, \"A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems,\" *SIAM Journal on Imaging Sciences*, vol. 2, no. 1, pp. 183–202, 2009.\n"
    "- B. O'Donoghue and E. Candès, \"Adaptive Restart for Accelerated Gradient Schemes,\" *Foundations of Computational Mathematics*, vol. 15, no. 3, pp. 715–732, 2015."
))

# [reg 104]
cells.append(code(
    "# same loss, step, start, and tol; only the optimizer differs. Plain matrix with L2 1e-5 (the normal equation gives\n"
    "# the exact minimum) and the interaction matrix with L1 2e-4 (the submission penalty, no closed form)\n"
    "opt_cases = {\n"
    "    'plain matrix, L2 1e-5': (Ptr, Pva, dict(penalty='l2', alpha=a2)),\n"
    "    'interaction matrix, L1 2e-4': (Xt, Xv, dict(penalty='l1', alpha=2e-4)),\n"
    "}\n"
    "opt_fits, opt_rows = {}, []\n"
    "for case, (A_tr, A_va, kw) in opt_cases.items():\n"
    "    for opt in ('gd', 'nesterov'):\n"
    "        m = LinearRegressionScratch(optimizer=opt, n_iter=20000, tol=1e-7, **kw).fit(A_tr, y_tr)\n"
    "        opt_fits[case, opt] = m\n"
    "    if kw['penalty'] == 'l2':\n"
    "        ne = LinearRegressionScratch(solver='normal', **kw).fit(A_tr, y_tr)\n"
    "        r = A_tr @ ne.coef_ + ne.intercept_ - y_tr\n"
    "        j_ref = 0.5 * np.mean(r * r) + 0.5 * a2 * ne.coef_ @ ne.coef_\n"
    "    else:\n"
    "        j_ref = min(opt_fits[case, o].history_[-1] for o in ('gd', 'nesterov'))  # best objective reached\n"
    "    for opt in ('gd', 'nesterov'):\n"
    "        m = opt_fits[case, opt]\n"
    "        pred = np.clip(m.predict(A_va), Y_MIN, Y_MAX)\n"
    "        opt_rows.append({'case': case, 'optimizer': opt, 'iterations': m.n_iter_, 'stopped by tol': m.n_iter_ < 20000,\n"
    "                         'objective - reference': m.history_[-1] - j_ref, 'zero weights': int((m.coef_ == 0).sum()),\n"
    "                         'MAE': mean_absolute_error(y_va, pred), 'RMSE': rmse(y_va, pred), 'R2': r2_score(y_va, pred)})\n"
    "    opt_fits[case, 'ref'] = j_ref\n"
    "opt_table = pd.DataFrame(opt_rows).set_index(['case', 'optimizer'])\n"
    "display(opt_table.style.format({'objective - reference': '{:.2e}', 'MAE': '{:.5f}', 'RMSE': '{:.5f}', 'R2': '{:.5f}'}))\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "for ax, case in zip(axes, opt_cases):\n"
    "    for opt, ls, label in (('gd', '--', 'gradient descent'), ('nesterov', '-', 'Nesterov + restart')):\n"
    "        h = np.array(opt_fits[case, opt].history_)\n"
    "        ax.plot(np.arange(1, len(h) + 1), np.maximum(h - opt_fits[case, 'ref'], 1e-12), color=CFG.SCRATCH, ls=ls, label=label)\n"
    "    ax.set_xscale('log'); ax.set_yscale('log')\n"
    "    ax.set_xlabel('iteration'); ax.set_ylabel('objective - reference objective')\n"
    "    ax.set_title(case); ax.legend()\n"
    "fig.suptitle('Gradient descent vs Nesterov acceleration', fontsize=14, fontweight='bold')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'linreg_optimizer_nesterov.png'); plt.show()"
))

# [reg 105]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> On the plain matrix (L2 1e-5) both optimizers reach the normal-equation minimum, but Nesterov stops after 538 iterations against 13,849 for plain gradient descent, about 26 times fewer, and ends closer to the minimum (objective gap 1.0e-11 against 3.2e-10). The validation scores are the same to five decimals (RMSE 1.19323, R² 0.97082), as expected for two optimizers of the same convex loss.\n"
    "\n"
    "> On the interaction matrix (724 strongly correlated columns, L1 2e-4) the difference decides the result. Nesterov meets the tolerance after 4,467 iterations. Plain gradient descent is still 1.48e-2 above Nesterov's objective when it hits the 20,000-iteration cap, so its weights are not yet the L1 solution: it has 79 zero weights instead of 153, and its validation RMSE is 0.42271 against 0.38085 (MAE 0.32327 against 0.30004). Both use the same step 1/L and one gradient per iteration, so the momentum alone makes this gap. The figure shows plain gradient descent slowing down on the correlated matrix, while Nesterov keeps falling."
))

# [reg 106]
cells.append(md(
    "## Model Evaluation\n"
    "\n"
    "This part compares the validation results of all models on the same split, including the final Kaggle model: the Linear Regression latent rating combined with the price likelihoods (`FinalRegressor`, `src/kaggle/final_reg.py`)."
))

# [reg 107]
cells.append(code(
    "t0 = time.time()\n"
    "final_val = FinalRegressor().fit(X_tr, y_tr)\n"
    "FINAL_NAME = 'final: GD + L1 latent x price likelihoods'\n"
    "record(FINAL_NAME, final_val.predict(X_va))\n"
    "print(f'    fitted and predicted in {time.time() - t0:.0f} s')\n"
    "table = pd.DataFrame({k: {m: v[m] for m in ('MAE', 'RMSE', 'R2')} for k, v in results.items()}).T.sort_values('RMSE')\n"
    "table['RMSE_norm'] = (1 - table['RMSE'] / CFG.BASELINE).clip(0, 1)\n"
    "table.round(5)"
))

# [reg 108]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The final model has the lowest error on the validation split: RMSE 0.260 and MAE 0.108, against 0.364 and 0.233 for the latent Linear Regression with the rounded mean and the `potensi` support alone, and 0.381 for the plain Linear Regression prediction. The small MAE shows that most players get their integer rating almost exactly, and the remaining error comes from a few players whose rating is chosen between two neighbouring integers. All gradient descent variants match the normal equation, the position interactions remove two thirds of the error of the plain model (1.19 to 0.38), and the reference regressors stay far behind (CART tree 1.02, KNN regression 1.18)."
))

# [reg 109]
cells.append(md(
    "## Improvements (Optional)\n"
    "\n"
    "This part covers the tuning that chose the submission. The final model is re-run here with repeated 5-fold cross-validation (3 repeats, 15 folds): every fold fits the feature pipeline, the latent Linear Regression, the position classifier, and the price models on its training rows only. The scores are reproduced live rather than copied, and the paired comparison uses the same 15 folds as every logged run."
))

# [reg 110]
cells.append(code(
    "def final_fold(dtr, ytr, dfs):\n"
    "    model = FinalRegressor().fit(dtr, ytr)\n"
    "    return [model.predict(d) for d in dfs]\n"
    "\n"
    "X_all = train_df.drop(columns='target')\n"
    "t0 = time.time()\n"
    "cv_final = repeated_cv('reg', X_all, y_all, final_fold, n_jobs=CFG.N_JOBS, return_oof=True)\n"
    "print(f\"final model: CV RMSE {cv_final['cv']:.5f} (std {cv_final['std']:.5f}), {time.time() - t0:.0f} s\")\n"
    "for ref, label in [('r5_final_regression_1', 'round 5 submission (rounded mean, potensi support)'),\n"
    "                   ('r4_k4_l1_2e-4', 'round 4 Linear Regression')]:\n"
    "    d, se = paired(dict(folds=LOG.loc[ref, 'folds']), cv_final)\n"
    "    print(f'    vs {label}: {d:+.5f} +/- {se:.5f} (2 SE), {sum(np.array(cv_final[\"folds\"]) < np.array(LOG.loc[ref, \"folds\"]))} of 15 folds better')"
))

# [reg 111]
cells.append(code(
    "# the ten adopted steps of round 6, each paired with the model of its time (the closest logged run where the final\n"
    "# setting differs: bandwidth 0.04 in step 4, wage weight 10 in step 5)\n"
    "ADOPTED = ['r6_sigma_rows_a0.3', 'r6_pos_mix_drop0.0', 'r6_sigma_base_s00.235_sgk0.32_sna0.36_a0.25',\n"
    "           'r6_clause_league_league4.0_bw0.045', 'r6_clause_wage_ws12.0', 'r6_powers_cn0.5', 'r6_tiers_kw_ridge0.2',\n"
    "           'r6_tiers_kw_ridge0.1', 'r6_tiers_kw_ridge0.05', 'r6_tiers_kw_fl0.007']\n"
    "print(f\"{int(LOG.index.str.startswith('r6_').sum())} round 6 runs; the adopted steps:\")\n"
    "display(LOG.loc[ADOPTED, ['cv', 'gain', 'two_se', 'wins']].round(5))\n"
    "order = LOG.reset_index()\n"
    "fig, ax = plt.subplots(figsize=(12, 5))\n"
    "ax.plot(order.index, order['cv'], 'o', color=CFG.REFERENCE, ms=3, label='experiment')\n"
    "ax.plot(order.index, order['cv'].cummin(), color=CFG.SCRATCH, label='best so far')\n"
    "ax.axhline(cv_final['cv'], color=CFG.POSITIVE, ls=':', lw=1, label=f\"final model, live CV {cv_final['cv']:.5f}\")\n"
    "ax.set_yscale('log'); ax.set_xlabel('experiment (chronological)'); ax.set_ylabel('repeated 5-fold CV RMSE')\n"
    "ax.set_title('Regression search trajectory'); ax.legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'kaggle_search_trajectory.png'); plt.show()"
))

# [reg 112]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The live 15-fold run reproduces the logged cross-validation of the final model exactly (RMSE 0.25945). It beats the round 5 submission (rounded mean with the `potensi` support) on all 15 folds by 0.098 ± 0.003, and the round 4 Linear Regression by 0.117 ± 0.003.\n\n> Round 6 adopted ten steps, each with a paired gain above two standard errors over the model of its time. The largest came from where the error analysis pointed: the price likelihood of players without a position is mixed over the position groups (-0.0050), the market-value model is far less regularized (ridge 0.45 to 0.05, about -0.006), the latent spread follows the information each row has (-0.0019 together), and release-clause neighbours are matched by league and wage, which favours players who likely share a club and therefore its clause / value ratio (the data has no club column, so this reading is an interpretation) (-0.0017 together). The search stopped after thirteen runs in a row without such a gain, the last three with a heavier-tailed latent prior, which was clearly worse."
))

# [reg 113]
cells.append(md(
    "---\n"
    "\n"
    "# Comparison with scikit-learn <a name=\"8\"></a>\n"
    "\n"
    "---"
))

# [reg 114]
cells.append(md(
    "This section compares the from-scratch models with `LinearRegression`, `Ridge`, and `Lasso` from `scikit-learn` on the same split and the same matrix. Our L2 loss is $\\frac{1}{2n}\\lVert r\\rVert^2 + \\frac{\\alpha}{2}\\lVert w\\rVert^2$, which matches `Ridge(alpha = n * alpha)`, and our L1 loss matches `Lasso(alpha)` directly."
))

# [reg 115]
cells.append(code(
    "n = len(y_tr)\n"
    "sk_models = {\n"
    "    'GD, no penalty': LinearRegression(),\n"
    "    'GD + L2 (alpha 1e-5)': Ridge(alpha=n * a2),\n"
    "    'GD + L1 (alpha 2e-4)': Lasso(alpha=2e-4, max_iter=200000, tol=1e-7, precompute=True),\n"
    "}\n"
    "rows = []\n"
    "for name, skm in sk_models.items():\n"
    "    p = np.clip(skm.fit(Xt, y_tr).predict(Xv), Y_MIN, Y_MAX)\n"
    "    rows.append({'model': name, 'library': type(skm).__name__, 'scratch MAE': results[name]['MAE'], 'sklearn MAE': mean_absolute_error(y_va, p),\n"
    "                 'scratch RMSE': results[name]['RMSE'], 'sklearn RMSE': rmse(y_va, p), 'scratch R2': results[name]['R2'], 'sklearn R2': r2_score(y_va, p),\n"
    "                 'max |coef diff|': np.abs(gd_models[name].coef_ - skm.coef_).max()})\n"
    "    results[name]['sk_pred'] = p\n"
    "comp = pd.DataFrame(rows).set_index('model')\n"
    "comp.round(5)"
))

# [reg 116]
cells.append(code(
    "best_name = 'GD + L1 (alpha 2e-4)'\n"
    "fig, axes = plt.subplots(2, 2, figsize=(12, 10))\n"
    "for col, (label, pred, color) in enumerate([('from scratch (GD + L1)', results[best_name]['pred'], CFG.SCRATCH),\n"
    "                                            ('scikit-learn Lasso', results[best_name]['sk_pred'], CFG.SKLEARN)]):\n"
    "    axes[0, col].scatter(y_va, pred, s=4, alpha=.4, color=color)\n"
    "    axes[0, col].plot([47, 91], [47, 91], color=CFG.REFERENCE, ls='--')\n"
    "    axes[0, col].set_xlabel('actual rating'); axes[0, col].set_ylabel('predicted rating'); axes[0, col].set_title(f'Predicted vs actual, {label}')\n"
    "    axes[1, col].scatter(pred, y_va - pred, s=4, alpha=.4, color=color)\n"
    "    axes[1, col].axhline(0, color=CFG.REFERENCE, ls='--')\n"
    "    axes[1, col].set_xlabel('predicted rating'); axes[1, col].set_ylabel('residual'); axes[1, col].set_title(f'Residuals, {label}')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'linreg_pred_vs_actual_residuals.png'); plt.show()\n"
    "\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))\n"
    "x = np.arange(len(comp))\n"
    "for ax, metric in zip(axes, ('MAE', 'RMSE', 'R2')):\n"
    "    ax.bar(x - 0.2, comp[f'scratch {metric}'], 0.4, color=CFG.SCRATCH, label='from scratch')\n"
    "    ax.bar(x + 0.2, comp[f'sklearn {metric}'], 0.4, color=CFG.SKLEARN, label='scikit-learn')\n"
    "    ax.set_xticks(x, ['none / LinearRegression', 'L2 / Ridge', 'L1 / Lasso'], rotation=10)\n"
    "    ax.set_title(metric)\n"
    "    if metric == 'R2':\n"
    "        ax.set_ylim(0.99, 1.0)\n"
    "axes[0].legend()\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'linreg_comparison_sklearn.png'); plt.show()"
))

# [reg 117]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> Each from-scratch model matches its scikit-learn counterpart in MAE, RMSE, and $R^2$, and the coefficients agree closely, since both solve the same convex problem. This validates the gradient descent implementation, the unpenalized bias, and the proximal L1 step. The residual plots show no trend against the prediction and a roughly constant spread, as expected from a well-specified linear model."
))

# [reg 118]
cells.append(md(
    "---\n"
    "\n"
    "# Saving and Loading Models <a name=\"9\"></a>\n"
    "\n"
    "---"
))

# [reg 119]
cells.append(md(
    "This section stores the trained models with `save()` and restores them with `load()`, then checks that the restored models predict exactly the same values."
))

# [reg 120]
cells.append(code(
    "for name, m in gd_models.items():\n"
    "    path = CFG.MODEL_DIR / f\"regression_{name.split(' (')[0].replace(' ', '_').replace(',', '').replace('+', 'plus').lower()}.pkl\"\n"
    "    m.save(path)\n"
    "    same = np.array_equal(LinearRegressionScratch.load(path).predict(Xv), m.predict(Xv))\n"
    "    print(f'{path.name:40s} identical predictions: {same}')"
))

# [reg 120b]
cells.append(code(
    "path = CFG.MODEL_DIR / 'regression_final.pkl'\n"
    "final_val.save(path)\n"
    "same = np.array_equal(FinalRegressor.load(path).predict(X_va), final_val.predict(X_va))\n"
    "print(f'final model -> {path.name}  identical predictions: {same}')"
))

# [reg 121]
cells.append(md(
    "---\n"
    "\n"
    "# Kaggle Submission <a name=\"10\"></a>\n"
    "\n"
    "---"
))

# [reg 122]
cells.append(md(
    "The final pipeline and model are fitted on the original training set, and the test set is only transformed. The submission comes from `FinalRegressor`, the same class as `python -m src.kaggle.submit_final reg`, which fixes its math threads to one. The SHA-256 of the written file is compared with the hash of the file that was uploaded to Kaggle (`output/submissions/submitted.json`), so this run proves that it reproduces the submission byte for byte."
))

# [reg 123]
cells.append(code(
    "X_full, y_full = train_df.drop(columns='target'), y_all\n"
    "t0 = time.time()\n"
    "final_model = FinalRegressor().fit(X_full, y_full)\n"
    "pred_test = final_model.predict(test_df)\n"
    "path, digest = write('regression_final', 'reg', pred_test, test_df, sample_df)\n"
    "uploaded = json.loads((CFG.SUB_DIR / 'submitted.json').read_text(encoding='utf-8'))[path.name]\n"
    "print(f'{path.name}: {len(pred_test)} rows, mean {pred_test.mean():.3f}, fitted in {time.time() - t0:.0f} s')\n"
    "print(f'sha256 {digest}')\n"
    "print(f\"uploaded {uploaded['date']}: public RMSE {uploaded['public']}, sha256 {uploaded['sha256']}\")\n"
    "assert digest == uploaded['sha256'], 'the notebook does not reproduce the uploaded file'\n"
    "print('identical to the uploaded file')\n"
    "pd.read_csv(path, dtype={'id': str}).head()"
))

# [reg 128]
cells.append(md(
    "---\n"
    "\n"
    "# Error Analysis <a name=\"11\"></a>\n"
    "\n"
    "---"
))

# [reg 129]
cells.append(md(
    "The analysis supports each step taken in this notebook. It uses the out-of-fold predictions of the final model from the 15-fold run in Improvements, so every training player is predicted by a model that never saw him, three times (one per repeat). It shows where the remaining error sits, how much each source of information removes, and whether the test players look like the training players."
))

# [reg 130]
cells.append(code(
    "pred_oof = cv_final['oof'].mean(1)\n"
    "res = y_all - pred_oof\n"
    "seg = pd.DataFrame({'res': res, 'pos': train_df['posisi_utama'].map(POS_GROUP).fillna('missing'),\n"
    "                    'value': np.where(train_df['nilai_pasar'] > 0, 'market value', np.where(train_df['klausul_pelepasan'] > 0, 'clause only', 'neither')),\n"
    "                    'age': pd.cut(train_df['usia'], [15, 20, 24, 28, 32, 45]).astype(str),\n"
    "                    'rating': pd.cut(y_all, [40, 55, 60, 65, 70, 75, 80, 95]).astype(str)})\n"
    "summary = lambda col: seg.groupby(col)['res'].agg(n='size', RMSE=lambda r: np.sqrt(np.mean(r ** 2)), bias='mean').round(3)\n"
    "for col in ('value', 'pos', 'age', 'rating'):\n"
    "    display(summary(col).T)\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))\n"
    "by_value = summary('value')\n"
    "axes[0].bar(by_value.index, by_value['RMSE'], color=CFG.SCRATCH)\n"
    "axes[0].set_ylabel('out-of-fold RMSE'); axes[0].set_title('Error by price information')\n"
    "for i, n in enumerate(by_value['n']):\n"
    "    axes[0].text(i, by_value['RMSE'].iloc[i], f'n={n}', ha='center', va='bottom', fontsize=9)\n"
    "by_pos = summary('pos').sort_values('RMSE')\n"
    "axes[1].barh(by_pos.index, by_pos['RMSE'], color=CFG.SCRATCH); axes[1].set_xlabel('out-of-fold RMSE'); axes[1].set_title('Error by position group')\n"
    "axes[2].hist(res, bins=np.arange(-3, 3.05, 0.1), color=CFG.SCRATCH)\n"
    "axes[2].set_yscale('log'); axes[2].set_xlabel('rating - prediction'); axes[2].set_title('Out-of-fold residuals')\n"
    "fig.tight_layout(); fig.savefig(CFG.FIG_DIR / 'kaggle_error_by_segment.png'); plt.show()\n"
    "print(f'share of players within 0.5 of the true rating: {np.mean(np.abs(res) < 0.5):.3f}; beyond 1.5: {np.mean(np.abs(res) > 1.5):.4f}')"
))

# [reg 131]
cells.append(code(
    "coef = pd.Series(final_model.latent_.coef_, index=final_model.prep_.names_)\n"
    "attrs = ['reaksi', 'ketenangan', 'umpan_pendek', 'penyelesaian', 'tekel_berdiri', 'kiper_refleks', 'kiper_menyelam']\n"
    "groups_shown = ['GK', 'CB', 'ST']\n"
    "slopes = pd.DataFrame({g: [coef.get(f'{g}*{a}', 0.0) for a in attrs] for g in groups_shown\n"
    "                       if any(n.startswith(f'{g}*') for n in final_model.prep_.names_)}, index=attrs)\n"
    "print('latent Linear Regression: position-specific slope offsets (standardized units, relative to the reference group):')\n"
    "display(slopes.round(3))\n"
    "print(f'test prediction mean {pred_test.mean():.3f} (train target mean {y_all.mean():.3f}), std {pred_test.std():.3f} (train {y_all.std():.3f})')\n"
    "print(f\"test players with a market value: {np.mean(test_df['nilai_pasar'] > 0):.3f} (train {np.mean(train_df['nilai_pasar'] > 0):.3f}); \"\n"
    "      f\"without a position: {test_df['posisi_utama'].isna().mean():.3f} (train {train_df['posisi_utama'].isna().mean():.3f})\")"
))

# [reg 132]
cells.append(md(
    "#### Insights\n"
    "\n"
    "> The error now follows the price information. Players with a market value are predicted within RMSE 0.212, players with only a release clause within 0.404, and the 194 players with neither within 0.62, where only the attributes speak. Goalkeepers remain the hardest position (0.318): their latent prediction is less precise to begin with, which is why their prior spread is 0.32 against 0.235 for outfield players. The extremes of the rating range are harder (0.33 below 60 and above 80), where fewer training players are available. 91.8% of the players are within half a point of their rating, and only 0.14% are more than 1.5 points away.\n\n> The latent Linear Regression reads like a rating formula: relative to the reference group, goalkeepers put large weights on reflexes and diving and a negative one on short passing, centre backs on standing tackles, and strikers on finishing. The test predictions have the same mean and spread as the training target (65.85 and 6.96 against 65.73 and 6.99), and the test set has the same share of players with a market value (0.848 against 0.850) and without a position (0.040 against 0.044), so the price information that drives the model is equally available on test."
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
