"""Preprocessing for both Kaggle tasks. Every statistic is learned in fit() on training rows only;
transform() only applies it. No test row is ever used in fit()."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from src.kaggle.models import SoftmaxRegressionGD

SENTINEL_COLS = ["usia_domain", "durasi_registrasi_domain"]


def _auc(y, s):
    """Rank-based ROC AUC (Mann-Whitney U), ties get average ranks."""
    r = pd.Series(s).rank().values
    n1 = int(np.sum(y == 1)); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


class ClsPrep:
    """Phishing features -> numeric matrix.

    cfg keys (defaults in DEFAULT):
      sentinel  'nan' maps -1 in SENTINEL_COLS to NaN, 'keep' leaves it
      nan_ind   add 0/1 missing indicators for columns with NaN in train
      log       log1p on non-negative columns with train skew > log_skew
      clip      winsorize every column to train quantiles [clip, 1 - clip] (after log), 0 = off
      scale     standardize (z-score) with train mean and std
      impute    'median' or 'none' (keep NaN, for C4.5 and Naive Bayes)
      bins      >0 appends one-hot quantile-bin indicators (train quantiles) for columns with more
                than bins distinct values; 'bins_mode' = 'onehot', 'thermo' (x > q_i), or 'ordinal' (bin index, for NB)
      bins_min_unique  columns with more distinct values than this get bins (None = bins). A low value also gives
                low-cardinality counts a shape (quantile edges collapse to their distinct values)
      pairs_score  >0: keep this many pairwise products ranked by a score test on the residuals of the model
                without pairs (L2 alpha pairs_alpha), instead of all pairs of the top-k univariate columns
      bins_edges 'quantile' (train quantiles) or 'uniform' (equal width between train min and max, after log)
      bins_only drop the raw numeric columns and keep only the bins
      drop      list of columns to drop
      keep      list of columns to keep (feature selection), None = all
      pca       None, int, or float in (0, 1): PCA on the final scaled matrix, fitted on train
    """

    DEFAULT = dict(sentinel="nan", nan_ind=True, log=True, log_skew=1.0, clip=0.0, scale=True, impute="median",
                   bins=0, bins_mode="onehot", bins_only=False, bins_min_unique=None, bins_edges="quantile", spline=0, spline_min_unique=10, drop=(), keep=None, pca=None, inter=(), pairs_topk=0, pairs_score=0, pairs_alpha=3e-3, split_by=None, split_what="raw", select_topk=0, seed=42)

    def __init__(self, **cfg):
        self.cfg = {**self.DEFAULT, **cfg}

    def _base(self, df):
        c = self.cfg
        X = df.drop(columns=[k for k in ("id", "target") if k in df.columns]).astype(float).copy()
        if c["sentinel"] == "nan":
            for col in SENTINEL_COLS:
                X.loc[X[col] == -1, col] = np.nan
        for a, b in c["inter"]:
            X[f"{a}*{b}"] = X[a] * X[b]
        if c["keep"] is not None:
            X = X[list(c["keep"])]
        if getattr(self, "selected_", None) is not None:
            X = X[self.selected_]
        return X.drop(columns=[k for k in c["drop"] if k in X.columns])

    def fit(self, df, y=None):
        c = self.cfg
        self.selected_ = None
        X = self._base(df)
        if c["select_topk"]:
            # univariate filter on the training fold: keep the k columns with the largest |AUC - 0.5|
            score = {k: abs(_auc(y, X[k].fillna(X[k].median()).values) - 0.5) for k in X.columns}
            self.selected_ = sorted(score, key=score.get, reverse=True)[:c["select_topk"]]
            X = X[self.selected_]
        self.cols_ = list(X.columns)
        self.nan_cols_ = [k for k in self.cols_ if X[k].isna().any()] if c["nan_ind"] else []
        mn = X.min()
        self.log_cols_ = [k for k in self.cols_ if c["log"] and mn[k] >= 0 and X[k].skew() > c["log_skew"]]
        X[self.log_cols_] = np.log1p(X[self.log_cols_])
        self.median_ = X.median()
        if c["clip"]:
            self.lo_, self.hi_ = X.quantile(c["clip"]), X.quantile(1 - c["clip"])
            X = X.clip(self.lo_, self.hi_, axis=1)
        if c["bins"]:
            self.edges_ = {}
            for k in self.cols_:
                if X[k].nunique() > (c["bins"] if c["bins_min_unique"] is None else c["bins_min_unique"]):
                    if c["bins_edges"] == "uniform":
                        e = np.unique(np.linspace(np.nanmin(X[k]), np.nanmax(X[k]), c["bins"] + 1)[1:-1])
                    else:
                        e = np.unique(np.nanquantile(X[k], np.linspace(0, 1, c["bins"] + 1)[1:-1]))
                    self.edges_[k] = e
        if c["impute"] == "median":
            X = X.fillna(self.median_)
        self.mean_, self.std_ = X.mean(), X.std().replace(0, 1.0)
        self.pairs_ = []
        if c["pairs_topk"]:
            # pairwise products of the k columns with the largest univariate |AUC| on the training fold
            Z = (X - self.mean_) / self.std_
            auc = {k: abs(_auc(y, Z[k].values) - 0.5) for k in self.cols_}
            top = sorted(auc, key=auc.get, reverse=True)[:c["pairs_topk"]]
            self.pairs_ = [(a, b) for i, a in enumerate(top) for b in top[i + 1:]]
        if c["pairs_score"]:
            self.pairs_ = self._score_pairs(df, y, X)
        if c["spline"]:
            # cubic B-spline basis with quantile knots, fitted on train only (GAM-style LR features)
            self.spl_cols_ = [k for k in self.cols_ if X[k].nunique() > c["spline_min_unique"]]
            self.spl_ = SplineTransformer(n_knots=c["spline"], degree=3, knots="quantile",
                                          extrapolation="constant").fit(X[self.spl_cols_].values)
        self.pca_ = None
        if c["pca"]:
            self.pca_ = PCA(n_components=c["pca"], random_state=c["seed"]).fit(self.transform(df))
        return self

    def _score_pairs(self, df, y, X):
        """Rank all pairwise products of the scaled raw columns by a score test on the residuals of the
        model without pairs, keep the top pairs_score. Fitted on the training fold only.
        FAST pair ranking, Lou, Caruana, Gehrke, Hooker, "Accurate Intelligible Models with Pairwise
        Interactions", KDD 2013; the statistic is Rao's score test for adding one column to a logistic model."""
        from src.kaggle.models import LogisticRegressionGD
        c = self.cfg
        self.pairs_, self.pca_ = [], None
        base = LogisticRegressionGD(penalty="l2", alpha=c["pairs_alpha"], n_iter=20000).fit(self.transform(df), y)
        p = base.predict_proba(self.transform(df))[:, 1]
        r, w = y - p, p * (1 - p)
        Z = ((X - self.mean_) / self.std_)[self.cols_].values
        best = []
        for i in range(len(self.cols_)):
            V = Z[:, i:i + 1] * Z[:, i + 1:]
            if V.shape[1] == 0:
                continue
            V = V - (w @ V) / w.sum()  # center with the model weights so the bias is not re-counted
            stat = (r @ V) ** 2 / np.maximum(w @ (V * V), 1e-12)
            best += [(stat[j], self.cols_[i], self.cols_[i + 1 + j]) for j in range(V.shape[1])]
        best.sort(key=lambda t: -t[0])
        return [(a, b) for _, a, b in best[:c["pairs_score"]]]

    def _finish(self, X):
        c = self.cfg
        parts, names = [], []
        if self.nan_cols_:
            parts.append(X[[f"__nan_{k}" for k in self.nan_cols_]].values)
            names += [f"nan_{k}" for k in self.nan_cols_]
        if c["bins"]:
            for k, e in self.edges_.items():
                b = np.searchsorted(e, X[k].values, side="right").astype(float)
                if c["bins_mode"] == "ordinal":
                    b[np.isnan(X[k].values)] = np.nan
                    parts.append(b[:, None]); names.append(f"bin_{k}")
                elif c["bins_mode"] == "thermo":
                    # thermometer code x > q_i: with L2 this penalizes jumps between adjacent bins (smooth shape)
                    # idea from Kurt-Mikhael/Task2_AI_13524065 ScratchNonlinearPreprocessor (github.com)
                    th = (b[:, None] >= np.arange(1, len(e) + 1)[None, :]).astype(float)
                    parts.append(th); names += [f"thr_{k}_{i}" for i in range(len(e))]
                else:
                    oh = (b[:, None] == np.arange(len(e) + 1)[None, :]).astype(float)
                    parts.append(oh); names += [f"bin_{k}_{i}" for i in range(len(e) + 1)]
        if self.pairs_:
            Z = (X[self.cols_] - self.mean_[self.cols_]) / self.std_[self.cols_]
            parts.append(np.column_stack([Z[a].values * Z[b].values for a, b in self.pairs_]))
            names += [f"{a}*{b}" for a, b in self.pairs_]
        flags = [c["split_by"]] if isinstance(c["split_by"], str) else list(c["split_by"] or [])
        if flags and c["split_what"] != "raw":
            M0, base = np.hstack(parts), list(names)
        for flag in flags:
            f = (X[flag].values > 0.5).astype(float)[:, None]
            if c["split_what"] == "raw":
                # flag x every scaled raw column: separate slopes for the two groups of the flag
                Z = (X[self.cols_] - self.mean_[self.cols_]) / self.std_[self.cols_]
                parts.append(Z.values * f); names += [f"{flag}*{k}" for k in self.cols_]
            else:
                # flag x the thermometer (or NaN-indicator) block: a separate shape per flag group
                pre = "thr_" if c["split_what"] == "thermo" else "nan_"
                idx = [i for i, nm in enumerate(base) if nm.startswith(pre)]
                parts.append(M0[:, idx] * f); names += [f"{flag}*{base[i]}" for i in idx]
        if c["spline"]:
            parts.append(self.spl_.transform(X[self.spl_cols_].values)); names += [f"spl_{i}" for i in range(parts[-1].shape[1])]
        if not c["bins_only"]:
            raw = X[self.cols_]
            if c["scale"]:
                raw = (raw - self.mean_[self.cols_]) / self.std_[self.cols_]
            parts.insert(0, raw.values); names = self.cols_ + names
        self.names_ = names
        return np.hstack(parts)

    def transform(self, df):
        c = self.cfg
        X = self._base(df)
        ind = {f"__nan_{k}": X[k].isna().astype(float) for k in self.nan_cols_}
        X[self.log_cols_] = np.log1p(X[self.log_cols_].clip(lower=0))
        if c["clip"]:
            X = X.clip(self.lo_, self.hi_, axis=1)
        if c["impute"] == "median":
            X = X.fillna(self.median_)
        X = pd.concat([X, pd.DataFrame(ind, index=X.index)], axis=1)
        out = self._finish(X)
        return self.pca_.transform(out) if self.pca_ is not None else out

    def fit_transform(self, df, y=None):
        return self.fit(df, y).transform(df)


REG_CATS = ["posisi_utama", "kaki_dominan", "tipe_badan"]
MONEY = ["nilai_pasar", "gaji", "klausul_pelepasan"]
GK_ATTR = ["kiper_menyelam", "kiper_menangkap", "kiper_menendang", "kiper_posisi", "kiper_refleks"]
POS_GROUP = {"Kiper": "GK", "Bek Tengah": "CB", "Bek Kanan": "FB", "Bek Kiri": "FB",
             "Gelandang Bertahan": "DM", "Gelandang Tengah": "CM", "Gelandang Serang": "AM",
             "Gelandang Kanan": "WM", "Gelandang Kiri": "WM", "Penyerang Sayap Kanan": "W",
             "Penyerang Sayap Kiri": "W", "Penyerang Tengah": "ST"}


class RegPrep:
    """Football player features -> standardized numeric matrix for linear regression.

    cfg keys (defaults in DEFAULT):
      round_level   round the jittered level_liga to 1..4; level_mode 'num' or 'onehot'
      log_money     log1p on the money columns
      nan_ind       0/1 missing indicators for numeric columns with NaN in train
      body_split    split tipe_badan into build (Normal/Kurus/Kekar/Unik) and height band
      pos_impute    'none' (NaN is its own level), 'gk' (NaN + GK attributes -> Kiper),
                    'centroid' (nearest train position centroid on standardized attributes),
                    'clf' (multinomial logistic regression on standardized attributes, fitted on train rows
                    with a known position, hard label), 'soft' (same classifier, the one-hot of a missing
                    position is replaced by the predicted probabilities)
      pos_mode      'pos' (12 positions) or 'group' (GK, CB, FB, DM, CM, AM, WM, W, ST)
      inter         'none', 'gk' (GK flag x every numeric column), 'pos' (position x every numeric column)
      inter_cols    None = all numeric columns, else list of columns used in interactions
      poly          list of (a, b) products of standardized columns, a == b gives a square
      drop          columns to drop
      impute        'median', or 'linear': each column with NaN is predicted by least squares from the
                    columns that are complete in train (fitted on train rows where it is observed)
      age_mode      'onehot' adds one-hot age (clipped to [age_lo, age_hi]); 'onehot_pot' also adds
                    potensi x age one-hot, an age-specific potential slope (the potential-rating gap
                    shrinks nonlinearly with age and vanishes near 29)
      pca           None, int, or float in (0, 1): PCA on the final matrix, fitted on train (needs final_scale)
      age_x         columns multiplied by the age one-hot (age-specific slopes), needs age_mode != 'none'
      rep_onehot    add one-hot indicators for reputasi_internasional 2..5 (nonlinear reputation bonus)
      pos_clf       'sklearn' (LogisticRegression) or 'scratch' (SoftmaxRegressionGD) for 'clf' / 'soft'
      pos_feats     classifier inputs: 'attrs' (numeric without money and level), 'all' (every numeric column),
                    with suffix '_cat' also left-foot and body-build indicators
      pos_C         inverse L2 strength of the position classifier (sklearn convention); pos_tol GD tolerance
      thermo        numeric columns that get a thermometer code on thermo_bins train quantiles (None = all)
      money_nan_x   add missing-indicator x every column built from a money column with NaN in train
      nan_x_thr     money_nan_x also covers the thermometer columns of that money column
      gk_x          name prefixes of columns (for example 'age=', 'nilai_pasar*') copied once more for goalkeepers
      final_scale   standardize every column of the final matrix (one-hots and interactions too) with
                    train mean and std, which also conditions gradient descent better
    Numeric NaN is imputed with the train median before scaling.
    """

    DEFAULT = dict(round_level=True, level_mode="num", log_money=True, nan_ind=True, body_split=True,
                   pos_impute="gk", pos_mode="pos", inter="none", inter_cols=None, poly=(), drop=(), gk_thr=40.0,
                   final_scale=False, impute="median", rep_onehot=False, age_mode="none", age_lo=17, age_hi=33,
                   age_x=(), pca=None, pos_clf="sklearn", pos_C=1.0, pos_tol=1e-6, pos_feats="attrs",
                   thermo=(), thermo_bins=16, money_nan_x=False, nan_x_thr=False, gk_x=())

    def __init__(self, **cfg):
        self.cfg = {**self.DEFAULT, **cfg}

    def _base(self, df):
        c = self.cfg
        X = df.drop(columns=[k for k in ("id", "target") if k in df.columns]).copy()
        if c["round_level"]:
            X["level_liga"] = X["level_liga"].round()
        if c["log_money"]:
            X[MONEY] = np.log1p(X[MONEY].clip(lower=0))
        gk = X[["kiper_menyelam", "kiper_menangkap", "kiper_refleks"]].mean(axis=1) > c["gk_thr"]
        pos = X["posisi_utama"].copy()
        if c["pos_impute"] in ("gk", "centroid", "clf", "soft"):
            pos[pos.isna() & gk] = "Kiper"
        X["posisi_utama"] = pos
        return X.drop(columns=[k for k in c["drop"] if k in X.columns])

    def fit(self, df, y=None):
        c = self.cfg
        X = self._base(df)
        self.num_ = [k for k in X.columns if k not in REG_CATS]
        self.median_ = X[self.num_].median()
        self.nan_cols_ = [k for k in self.num_ if X[k].isna().any()] if c["nan_ind"] else []
        self.imp_ = {}
        if c["impute"] == "linear":
            self.imp_pred_ = [k for k in self.num_ if not X[k].isna().any()]
            P = X[self.imp_pred_].values
            for k in self.num_:
                obs = X[k].notna().values
                if obs.all():
                    continue
                A = np.column_stack([np.ones(obs.sum()), P[obs]])
                self.imp_[k] = np.linalg.lstsq(A, X.loc[obs, k].values, rcond=None)[0]
        if c["pos_impute"] == "centroid":
            attrs = [k for k in self.num_ if k not in MONEY + ["level_liga"]]
            Z = X[attrs].fillna(self.median_[attrs])
            self.cent_attrs_, self.cent_mu_, self.cent_sd_ = attrs, Z.mean(), Z.std()
            Z = (Z - self.cent_mu_) / self.cent_sd_
            known = X["posisi_utama"].notna()
            self.centroids_ = Z[known].groupby(X.loc[known, "posisi_utama"]).mean()
        F = self._numeric_frame(X)
        self.mean_, self.std_ = F.mean(), F.std().replace(0, 1.0)
        # thermo=None means every numeric column with more distinct values than bins
        self.thermo_cols_ = list(c["thermo"]) if c["thermo"] is not None else [k for k in self.num_ if X[k].nunique() > c["thermo_bins"]]
        self.thermo_edges_ = {k: np.unique(np.quantile(F[k], np.linspace(0, 1, c["thermo_bins"] + 1)[1:-1]))
                              for k in self.thermo_cols_}
        # money_nan_x=True: money columns with NaN; 'all': every numeric column with NaN in train
        self.money_nan_ = [k for k in (self.num_ if c["money_nan_x"] == "all" else MONEY) if X[k].isna().any()]
        self.pos_clf_ = None
        if c["pos_impute"] in ("clf", "soft"):
            self.clf_attrs_ = [k for k in self.num_ if k not in MONEY + ["level_liga"]]
            if c["pos_feats"].startswith("all"):
                self.clf_attrs_ = list(self.num_)
            lab = self._pos_label(X["posisi_utama"])
            known = lab.notna().values
            Z = self._clf_matrix(X, F)
            if c["pos_clf"] == "sklearn":
                self.pos_clf_ = LogisticRegression(C=c["pos_C"], max_iter=3000).fit(Z[known], lab[known].values)
            else:
                # from-scratch softmax regression (NumPy only), alpha = 1 / (C n) matches sklearn's C
                self.pos_clf_ = SoftmaxRegressionGD(alpha=1.0 / (c["pos_C"] * known.sum()), n_iter=20000,
                                                    tol=c["pos_tol"]).fit(Z[known], lab[known].values)
        self.levels_ = {k: sorted(v.unique().tolist()) for k, v in self._cat_frame(X, F).items()}
        self.fmu_ = None
        if c["final_scale"]:
            M = self.transform(df)
            sd = M.std(0)
            self.fmu_, self.fsd_ = M.mean(0), np.where(sd > 0, sd, 1.0)
        self.pca_ = None
        if c["pca"]:
            self.pca_ = PCA(n_components=c["pca"], random_state=0).fit(self.transform(df))
        return self

    def _impute_pos(self, X):
        if self.cfg["pos_impute"] != "centroid" or not X["posisi_utama"].isna().any():
            return X
        miss = X["posisi_utama"].isna()
        Z = ((X.loc[miss, self.cent_attrs_].fillna(self.median_[self.cent_attrs_]) - self.cent_mu_) / self.cent_sd_).values
        d = ((Z[:, None, :] - self.centroids_.values[None]) ** 2).sum(-1)
        X.loc[miss, "posisi_utama"] = self.centroids_.index.values[d.argmin(1)]
        return X

    def _numeric_frame(self, X):
        c = self.cfg
        F = X[self.num_].copy()
        if self.imp_:
            P = F[self.imp_pred_].fillna(self.median_[self.imp_pred_]).values
            for k, beta in self.imp_.items():
                miss = F[k].isna().values
                if miss.any():
                    F.loc[miss, k] = beta[0] + P[miss] @ beta[1:]
        F = F.fillna(self.median_)
        for k in self.nan_cols_:
            F[f"nan_{k}"] = X[k].isna().astype(float)
        if c["level_mode"] == "onehot":
            for v in (2.0, 3.0, 4.0):
                F[f"level_{int(v)}"] = (F["level_liga"] == v).astype(float)
        if c["rep_onehot"]:
            for v in (2, 3, 4, 5):
                F[f"rep_{v}"] = (F["reputasi_internasional"] == v).astype(float)
        return F

    def _pos_label(self, pos):
        return pos.map(POS_GROUP) if self.cfg["pos_mode"] == "group" else pos

    def _clf_matrix(self, X, F):
        """Inputs of the position classifier: standardized numeric columns, plus left-foot and build
        indicators when pos_feats ends with '_cat' (left/right and body build differ by position)."""
        Z = ((F[self.clf_attrs_] - self.mean_[self.clf_attrs_]) / self.std_[self.clf_attrs_]).values
        if not self.cfg["pos_feats"].endswith("_cat"):
            return Z
        build = X["tipe_badan"].fillna("NaN").str.split(" ").str[0]
        extra = [(X["kaki_dominan"] == "Kiri").values] + [(build == b).values for b in ("Kekar", "Kurus", "Unik")]
        return np.column_stack([Z] + [e.astype(float) for e in extra])

    def _pos_proba(self, X, F):
        """Position probabilities for rows with a missing position (None when no classifier)."""
        miss = X["posisi_utama"].isna().values
        if self.pos_clf_ is None or not miss.any():
            return miss, None
        Z = self._clf_matrix(X, F)[miss]
        return miss, self.pos_clf_.predict_proba(Z)

    def _cat_frame(self, X, F=None):
        c = self.cfg
        pos = self._pos_label(X["posisi_utama"])
        if self.pos_clf_ is not None:
            miss, proba = self._pos_proba(X, F)
            if proba is not None:
                pos = pos.copy()
                pos[miss] = self.pos_clf_.classes_[proba.argmax(1)]
        pos = pos.fillna("NaN")
        out = {"pos": pos, "foot": X["kaki_dominan"].fillna("NaN")}
        body = X["tipe_badan"].fillna("NaN")
        if c["body_split"]:
            out["build"] = body.str.split(" ").str[0]
            out["band"] = body.str.extract(r"\((.*)\)")[0].fillna("none")
        else:
            out["body"] = body
        return out

    def transform(self, df):
        c = self.cfg
        X = self._impute_pos(self._base(df))
        F = self._numeric_frame(X)
        Z = (F - self.mean_) / self.std_
        cats = self._cat_frame(X, F)
        parts, names = [Z.values], list(Z.columns)
        # one-hot, dropping the first level as reference; unseen levels become all zeros
        onehots = {}
        for k, lv in self.levels_.items():
            oh = np.column_stack([(cats[k] == v).values.astype(float) for v in lv[1:]]) if len(lv) > 1 else np.zeros((len(X), 0))
            if k == "pos" and self.cfg["pos_impute"] == "soft":
                miss, proba = self._pos_proba(X, F)
                if proba is not None:
                    cls = list(self.pos_clf_.classes_)
                    oh[miss] = proba[:, [cls.index(v) for v in lv[1:]]]
            onehots[k] = (oh, lv[1:])
            parts.append(oh); names += [f"{k}={v}" for v in lv[1:]]
        icols = c["inter_cols"] or self.num_
        if icols in ("attrs", "attrs_money"):
            icols = [k for k in self.num_ if k not in MONEY + ["level_liga", "usia", "potensi", "tinggi_cm", "berat_kg",
                                                              "reputasi_internasional", "kaki_lemah", "gerakan_skill"]]
            if c["inter_cols"] == "attrs_money":
                icols = icols + MONEY
        if c["inter"] == "gk":
            g = (cats["pos"] == ("GK" if c["pos_mode"] == "group" else "Kiper")).values.astype(float)[:, None]
            parts.append(Z[icols].values * g); names += [f"gk*{k}" for k in icols]
        elif c["inter"] == "pos":
            oh, lv = onehots["pos"]
            for i, v in enumerate(lv):
                parts.append(Z[icols].values * oh[:, i:i + 1]); names += [f"{v}*{k}" for k in icols]
        for a, b in c["poly"]:
            parts.append((Z[a].values * Z[b].values)[:, None]); names.append(f"{a}*{b}")
        if c["age_mode"] != "none":
            ages = np.arange(c["age_lo"] + 1, c["age_hi"] + 1)
            age = X["usia"].clip(c["age_lo"], c["age_hi"]).values
            A = (age[:, None] == ages[None, :]).astype(float)
            parts.append(A); names += [f"age={a}" for a in ages]
            if c["age_mode"] == "onehot_pot":
                parts.append(A * Z["potensi"].values[:, None]); names += [f"pot*age={a}" for a in ages]
            for col in c["age_x"]:
                parts.append(A * Z[col].values[:, None]); names += [f"{col}*age={a}" for a in ages]
        if self.thermo_cols_:
            # thermometer code x >= q_i on train quantiles (flexible shape per column, L1/L2 smooth it)
            for col in self.thermo_cols_:
                e = self.thermo_edges_[col]
                parts.append((F[col].values[:, None] >= e[None, :]).astype(float)); names += [f"thr_{col}_{i}" for i in range(len(e))]
        if c["money_nan_x"]:
            # separate slopes for imputed money: missing-indicator x every column built from that money column
            M0, base = np.hstack(parts), list(names)
            for k in self.money_nan_:
                miss = X[k].isna().values.astype(float)[:, None]
                idx = [i for i, nm in enumerate(base) if nm == k or k in nm.split("*")
                       or (c["nan_x_thr"] and nm.startswith(f"thr_{k}_"))]
                parts.append(M0[:, idx] * miss); names += [f"nan_{k}x{base[i]}" for i in idx]
        if c["gk_x"]:
            # goalkeepers get their own copy of the listed non-interaction terms (a separate keeper formula)
            oh, lv = onehots["pos"]
            g = oh[:, lv.index("GK")][:, None]
            M0 = np.hstack(parts)
            idx = [i for i, nm in enumerate(names) if any(nm.startswith(pfx) for pfx in c["gk_x"])]
            parts.append(M0[:, idx] * g); names += [f"GK*{names[i]}" for i in idx]
        self.names_ = names
        M = np.hstack(parts)
        if getattr(self, "fmu_", None) is not None:
            M = (M - self.fmu_) / self.fsd_
        return self.pca_.transform(M) if getattr(self, "pca_", None) is not None else M

    def fit_transform(self, df, y=None):
        return self.fit(df, y).transform(df)
