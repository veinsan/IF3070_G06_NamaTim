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
      impute    'median', 'linear' (least squares from the complete columns), 'pattern' (one regression per
                missingness pattern), or 'none' (keep NaN, for C4.5 and Naive Bayes)
      bins      >0 appends one-hot quantile-bin indicators (train quantiles) for columns with more
                than bins distinct values; 'bins_mode' = 'onehot', 'thermo' (x > q_i), or 'ordinal' (bin index, for NB)
      bins_min_unique  columns with more distinct values than this get bins (None = bins). A low value also gives
                low-cardinality counts a shape (quantile edges collapse to their distinct values)
      pairs_score  >0: keep this many pairwise products ranked by a score test on the residuals of the model
                without pairs (L2 alpha pairs_alpha), instead of all pairs of the top-k univariate columns
      pairs_seg  flag name: score-test candidates are pair x (flag = 0) and pair x (flag = 1)
      pairs_stable  k > 0: rank the score-test pairs by selection frequency over k random halves of the rows
      bins_edges 'quantile' (train quantiles) or 'uniform' (equal width between train min and max, after log)
      bins_only drop the raw numeric columns and keep only the bins
      drop      list of columns to drop
      keep      list of columns to keep (feature selection), None = all
      pca       None, int, or float in (0, 1): PCA on the final scaled matrix, fitted on train
      rank_raw  raw part of non-binary columns is their training ECDF value (rank transform), standardized
      block_scale  dict {block: s} multiplying a block of columns by s ('raw', 'thr', 'split', 'pair', 'pair2', 'imp').
                With L2 this is a separate penalty alpha / s^2 for that block
      pairs2_pool, pairs2_k  second pair stage: keep pairs2_k products from the pool 'thr' (thermometer bit x column),
                'nan' (NaN indicator x column) or 'thr_nan', scored on the residuals of the model with the first pairs
      thr_imp   rows with an imputed value get their own copy of that column's thermometer (a separate shape correction)
    """

    DEFAULT = dict(sentinel="nan", nan_ind=True, log=True, log_skew=1.0, clip=0.0, scale=True, impute="median",
                   bins=0, bins_mode="onehot", bins_only=False, bins_min_unique=None, bins_edges="quantile", spline=0, spline_min_unique=10, drop=(), keep=None, pca=None, inter=(), pairs_topk=0, pairs_score=0, pairs_alpha=3e-3, split_by=None, split_what="raw", select_topk=0, block_scale=None, pairs_seg=None, pairs_stable=0, rank_raw=False, seed=42,
                   pairs2_pool=None, pairs2_k=0, thr_imp=False)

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
        self._fit_impute(X)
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
        if c["impute"] in ("median", "linear", "pattern"):
            X = self._fill(X)
        self.mean_, self.std_ = X.mean(), X.std().replace(0, 1.0)
        if c["rank_raw"]:
            # raw part of non-binary columns as the training ECDF (rank transform) instead of the log/z value
            self.rank_q_ = {k: np.quantile(X[k], np.linspace(0, 1, 101)) for k in self.cols_ if X[k].nunique() > 2}
            R = pd.DataFrame({k: np.interp(X[k], q, np.linspace(0, 1, 101)) for k, q in self.rank_q_.items()})
            self.rank_mu_, self.rank_sd_ = R.mean(), R.std().replace(0, 1.0)
        self.pairs_, self.pairs2_ = [], []
        if c["pairs_topk"]:
            # pairwise products of the k columns with the largest univariate |AUC| on the training fold
            Z = (X - self.mean_) / self.std_
            auc = {k: abs(_auc(y, Z[k].values) - 0.5) for k in self.cols_}
            top = sorted(auc, key=auc.get, reverse=True)[:c["pairs_topk"]]
            self.pairs_ = [(a, b) for i, a in enumerate(top) for b in top[i + 1:]]
        if c["pairs_score"]:
            self.pairs_ = self._score_pairs(df, y, X)
        if c["pairs2_k"]:
            self.pairs2_ = self._score_pairs2(df, y, X)
        if c["spline"]:
            # cubic B-spline basis with quantile knots, fitted on train only (GAM-style LR features)
            self.spl_cols_ = [k for k in self.cols_ if X[k].nunique() > c["spline_min_unique"]]
            self.spl_ = SplineTransformer(n_knots=c["spline"], degree=3, knots="quantile",
                                          extrapolation="constant").fit(X[self.spl_cols_].values)
        self.pca_ = None
        if c["pca"]:
            self.pca_ = PCA(n_components=c["pca"], random_state=c["seed"]).fit(self.transform(df))
        return self

    def _fit_impute(self, X):
        """impute='linear': each column with NaN is predicted by least squares from the columns complete in train
        (after log); 'pattern': one regression per missingness pattern, using every column observed in it
        (pattern submodel, Mercaldo and Blume, Biostatistics 2020). Fitted on training rows only."""
        c = self.cfg
        self.imp_, self.imp_pat_ = {}, {}
        if c["impute"] not in ("linear", "pattern"):
            return
        self.imp_full_ = [k for k in self.cols_ if X[k].notna().all()]
        self.imp_nanc_ = [k for k in self.cols_ if X[k].isna().any()]
        self.imp_lo_, self.imp_hi_ = X.min(), X.max()
        P = X[self.imp_full_].values
        for k in self.imp_nanc_:
            o = X[k].notna().values
            self.imp_[k] = np.linalg.lstsq(np.column_stack([np.ones(o.sum()), P[o]]), X.loc[o, k].values, rcond=None)[0]
        if c["impute"] == "pattern":
            Mi = X[self.imp_nanc_].isna().values
            for pat in {tuple(r) for r in Mi if r.any()}:
                extra = [j for j, m in zip(self.imp_nanc_, pat) if not m]
                ok = X[extra].notna().all(axis=1).values
                for k in [j for j, m in zip(self.imp_nanc_, pat) if m]:
                    rows = ok & X[k].notna().values
                    if rows.sum() >= 200:
                        A = np.column_stack([np.ones(rows.sum()), P[rows], X.loc[rows, extra].values])
                        self.imp_pat_[(pat, k)] = np.linalg.lstsq(A, X.loc[rows, k].values, rcond=None)[0]

    def _fill(self, X):
        if getattr(self, "imp_", None):
            X = X.copy()
            P = X[self.imp_full_].values
            Mi = X[self.imp_nanc_].isna().values
            new = {}
            for k, b in self.imp_.items():
                m = X[k].isna().values
                if m.any():
                    v = X[k].values.copy(); v[m] = b[0] + P[m] @ b[1:]; new[k] = v
            for (pat, k), b in self.imp_pat_.items():
                m = (Mi == np.array(pat)).all(axis=1)
                if m.any():
                    extra = [j for j, mm in zip(self.imp_nanc_, pat) if not mm]
                    new[k][m] = b[0] + np.column_stack([P[m], X.loc[m, extra].values]) @ b[1:]
            for k, v in new.items():
                # keep imputed values inside the observed training range
                X[k] = np.clip(v, self.imp_lo_[k], self.imp_hi_[k])
        return X.fillna(self.median_)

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
        # pairs_seg: every product also gets one candidate per group of a flag (a pair that only acts in one group)
        segs = [None] if not c["pairs_seg"] else [0, 1]
        f = (X[c["pairs_seg"]].values > 0.5) if c["pairs_seg"] else None
        rng = np.random.default_rng(c["seed"])
        # pairs_stable = k: rank by how often a pair is in the top pairs_score over k random halves of the rows
        # (stability selection, Meinshausen and Buehlmann, "Stability selection", JRSS-B 2010), ties by full statistic
        subs = [rng.random(len(r)) < 0.5 for _ in range(c["pairs_stable"])]
        cand, stats, freq = [], [], []
        for i in range(len(self.cols_)):
            V0 = Z[:, i:i + 1] * Z[:, i + 1:]
            if V0.shape[1] == 0:
                continue
            for sg in segs:
                V = V0 if sg is None else V0 * (f == sg)[:, None]
                Vc = V - (w @ V) / w.sum()  # center with the model weights so the bias is not re-counted
                stats.append((r @ Vc) ** 2 / np.maximum(w @ (Vc * Vc), 1e-12))
                freq.append([(r[m] @ Vc[m]) ** 2 / np.maximum(w[m] @ (Vc[m] * Vc[m]), 1e-12) for m in subs])
                cand += [(self.cols_[i], self.cols_[i + 1 + j]) + (() if sg is None else (sg,)) for j in range(V.shape[1])]
        stat = np.concatenate(stats)
        key = -stat
        if subs:
            sub = np.concatenate([np.array(fq) for fq in freq], axis=1)
            top = np.argsort(-sub, axis=1)[:, :c["pairs_score"]]
            cnt = np.bincount(top.ravel(), minlength=len(stat))
            key = -(cnt + stat / (stat.max() + 1.0))
        return [cand[i] for i in np.argsort(key, kind="stable")[:c["pairs_score"]]]

    def _score_pairs2(self, df, y, X):
        """Second pair stage on a wider pool, scored on the residuals of the model that already has the first-stage
        pairs (same score test as _score_pairs). pairs2_pool 'thr': a thermometer bit of column a x scaled column b
        (the slope of b changes above a cut of a, a varying-coefficient term, Hastie and Tibshirani, JRSS-B 1993); 'nan': a NaN indicator x scaled column b (the slope of b changes
        when a was imputed); 'thr_nan': both; 'thr2': a bit of a x a bit of b. Fitted on the training fold only."""
        from src.kaggle.models import LogisticRegressionGD
        c = self.cfg
        self.pca_ = None
        M = self.transform(df)
        p = LogisticRegressionGD(penalty="l2", alpha=c["pairs_alpha"], n_iter=20000).fit(M, y).predict_proba(M)[:, 1]
        r, w = y - p, p * (1 - p)
        Xb = self._base(df)
        Xn = X.assign(**{f"__nan_{k}": Xb[k].isna().astype(float).values for k in self.nan_cols_})
        Z = ((X - self.mean_) / self.std_)[self.cols_].values
        keys = []
        if c["pairs2_pool"] in ("thr", "thr_nan", "thr_best"):
            keys += [("thr", k, i) for k, e in self.edges_.items() for i in range(len(e))]
        if c["pairs2_pool"] in ("nan", "thr_nan"):
            keys += [("nan", k) for k in self.nan_cols_]
        cand, stats = [], []
        for key in keys:
            V = self._bit(Xn, key)[:, None] * Z
            Vc = V - (w @ V) / w.sum()
            st = (r @ Vc) ** 2 / np.maximum(w @ (Vc * Vc), 1e-12)
            st[self.cols_.index(key[1])] = -1.0  # a bit of a column times the same column is a shape term, skip
            stats.append(st)
            cand += [key + (b,) for b in self.cols_]
        if c["pairs2_pool"] == "thr_best" and stats:
            # only the best cut of a per (a, b) column pair: the kept products are distinct column pairs
            S, best = np.array(stats), {}
            for r_, key in enumerate(keys):
                for j, b in enumerate(self.cols_):
                    if S[r_, j] > best.get((key[1], b), (-np.inf,))[0]:
                        best[(key[1], b)] = (S[r_, j], key + (b,))
            stats, cand = [np.array([v[0] for v in best.values()])], [v[1] for v in best.values()]
        if c["pairs2_pool"] == "thr2":
            # bit of a x bit of b: a quadrant indicator (a above one cut and b above another, like two tree splits).
            # Only the best cut pair of each column pair is a candidate, so the kept products are distinct column pairs
            bk = [("thr", k, i) for k, e in self.edges_.items() for i in range(len(e))]
            T = np.column_stack([self._bit(Xn, q) for q in bk])
            # a product V of two bits is binary (V^2 = V), so for every pair at once: r'V = (T r)'T, w'V = (T w)'T,
            # and the weighted variance w'V - (w'V)^2 / sum(w), the denominator of the score statistic
            RV, WV = (T * r[:, None]).T @ T, (T * w[:, None]).T @ T
            S = (RV - r.sum() * WV / w.sum()) ** 2 / np.maximum(WV - WV ** 2 / w.sum(), 1e-12)
            cols = list(self.edges_)
            start = np.cumsum([0] + [len(self.edges_[k]) for k in cols])
            for ia in range(len(cols)):
                for ib in range(ia + 1, len(cols)):
                    blk = S[start[ia]:start[ia + 1], start[ib]:start[ib + 1]]
                    i, j = np.unravel_index(np.argmax(blk), blk.shape)
                    stats.append(blk[i:i + 1, j])
                    cand.append(bk[start[ia] + i] + (bk[start[ib] + j],))
        stat = np.concatenate(stats)
        return [cand[i] for i in np.argsort(-stat, kind="stable")[:c["pairs2_k"]]]

    def _bit(self, X, key):
        if key[0] == "nan":
            return X[f"__nan_{key[1]}"].values.astype(float)
        return (np.searchsorted(self.edges_[key[1]], X[key[1]].values, side="right") >= key[2] + 1).astype(float)

    def _pair_col(self, X, Z, p):
        v = Z[p[0]].values * Z[p[1]].values
        return v if len(p) == 2 else v * ((X[self.cfg["pairs_seg"]].values > 0.5) == p[2])

    @staticmethod
    def _pair_name(p):
        return f"{p[0]}*{p[1]}" + ("" if len(p) == 2 else f"|{p[2]}")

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
                    if c["thr_imp"] and k in self.nan_cols_:
                        # imputed rows get their own correction to the shape (an imputed value is not an observed one)
                        parts.append(th * X[f"__nan_{k}"].values[:, None]); names += [f"imp_thr_{k}_{i}" for i in range(len(e))]
                else:
                    oh = (b[:, None] == np.arange(len(e) + 1)[None, :]).astype(float)
                    parts.append(oh); names += [f"bin_{k}_{i}" for i in range(len(e) + 1)]
        if self.pairs_:
            Z = (X[self.cols_] - self.mean_[self.cols_]) / self.std_[self.cols_]
            parts.append(np.column_stack([self._pair_col(X, Z, p) for p in self.pairs_]))
            names += [self._pair_name(p) for p in self.pairs_]
        if self.pairs2_:
            Z = (X[self.cols_] - self.mean_[self.cols_]) / self.std_[self.cols_]
            parts.append(np.column_stack([self._bit(X, q[:-1]) * (self._bit(X, q[-1]) if isinstance(q[-1], tuple)
                                                                  else Z[q[-1]].values) for q in self.pairs2_]))
            names += ["x2:" + "|".join(map(str, q)) for q in self.pairs2_]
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
                pre = "nan_" if c["split_what"] == "nan" else "thr_"
                idx = [i for i, nm in enumerate(base) if nm.startswith(pre)]
                parts.append(M0[:, idx] * f); names += [f"{flag}*{base[i]}" for i in idx]
                if c["split_what"] == "thermo_raw":
                    # the flag group also gets its own linear slope per column, next to its own shape
                    Z = (X[self.cols_] - self.mean_[self.cols_]) / self.std_[self.cols_]
                    parts.append(Z.values * f); names += [f"{flag}*raw_{k}" for k in self.cols_]
                if c["split_what"] == "thermo_pair":
                    # the same first-stage pairs, with their own weights in the flag group (block 'splitpair')
                    pn = {self._pair_name(p) for p in self.pairs_}
                    idx = [i for i, nm in enumerate(base) if nm in pn]
                    parts.append(M0[:, idx] * f); names += [f"{flag}*pair:{base[i]}" for i in idx]
        if c["spline"]:
            parts.append(self.spl_.transform(X[self.spl_cols_].values)); names += [f"spl_{i}" for i in range(parts[-1].shape[1])]
        if not c["bins_only"]:
            raw = X[self.cols_]
            if c["scale"]:
                raw = (raw - self.mean_[self.cols_]) / self.std_[self.cols_]
            if c["rank_raw"]:
                raw = raw.copy()
                for k, q in self.rank_q_.items():
                    raw[k] = (np.interp(X[k], q, np.linspace(0, 1, 101)) - self.rank_mu_[k]) / self.rank_sd_[k]
            parts.insert(0, raw.values); names = self.cols_ + names
        self.names_ = names
        M = np.hstack(parts)
        pair_names = {self._pair_name(p) for p in self.pairs_}
        raw = set(self.cols_) if not c["bins_only"] else set()
        kind = lambda nm: ("splitpair" if "*pair:" in nm else "split" if "*thr_" in nm or "*nan_" in nm or "*raw_" in nm else "thr" if nm.startswith("thr_")
                           else "pair2" if nm.startswith("x2:") else "imp" if nm.startswith("imp_thr_")
                           else "pair" if nm in pair_names else "raw" if nm in raw else "other")
        # block of every column, for block_scale and for a per-block L1 share (exp_cls make_fp, block_l1)
        self.kinds_ = [kind(nm) for nm in names]
        if c["block_scale"]:
            # per-block penalty through column scaling: weight w on s*x costs alpha w^2, i.e. alpha/s^2 on x
            s = np.array([c["block_scale"].get(k, 1.0) for k in self.kinds_])
            M = M * s
        return M

    def transform(self, df):
        c = self.cfg
        X = self._base(df)
        ind = {f"__nan_{k}": X[k].isna().astype(float) for k in self.nan_cols_}
        X[self.log_cols_] = np.log1p(X[self.log_cols_].clip(lower=0))
        if c["clip"]:
            X = X.clip(self.lo_, self.hi_, axis=1)
        if c["impute"] in ("median", "linear", "pattern"):
            X = self._fill(X)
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
      impute_chain  with 'linear': a missing money column is predicted from the complete columns plus the other
                    money column when that one is observed in the row; 'pattern': one regression per missingness
                    pattern, using every column observed in that pattern
      impute_gk     with 'linear': separate imputation regressions for goalkeepers and outfield players
      age_mode      'onehot' adds one-hot age (clipped to [age_lo, age_hi]); 'onehot_pot' also adds
                    potensi x age one-hot, an age-specific potential slope (the potential-rating gap
                    shrinks nonlinearly with age and vanishes near 29)
      pca           None, int, or float in (0, 1): PCA on the final matrix, fitted on train (needs final_scale)
      age_x         columns multiplied by the age one-hot (age-specific slopes), needs age_mode != 'none'
      rep_onehot    add one-hot indicators for reputasi_internasional 2..5 (nonlinear reputation bonus)
      pos_clf       'sklearn' (LogisticRegression) or 'scratch' (SoftmaxRegressionGD) for 'clf' / 'soft'
      pos_feats     classifier inputs: 'attrs' (numeric without money and level), 'all' (every numeric column),
                    with suffix '_cat' also left-foot and body-build indicators, '_sq' (before '_cat') also squares
      pos_C         inverse L2 strength of the position classifier (sklearn convention); pos_tol GD tolerance
      thermo        numeric columns that get a thermometer code on thermo_bins train quantiles (None = all)
      block_scale   dict {name prefix: s}, e.g. {'GK*': 0.5}: that block is multiplied by s after final_scale
      thermo_top    extra quantiles (for example (0.97, 0.99)) added to the thermometer edges
      money_nan_x   add missing-indicator x every column built from a money column with NaN in train; 'split'
                    uses separate indicators for rows where every money column with NaN is missing
      nan_x_thr     money_nan_x also covers the thermometer columns of that money column
      money_cross_x missing-indicator of a money column x every column built from the other money columns (their
                    thermometer bits too), so the other money columns get their own slopes where one is missing
      gk_x          name prefixes of columns (for example 'age=', 'nilai_pasar*') copied once more for goalkeepers
      money_zero_nan  a zero money value is treated as missing (imputed, with its own NaN indicator)
      nan_both      0/1 indicator for rows missing both nilai_pasar and klausul_pelepasan (own intercept)
      thermo_x      pairs (a, b): thermometer bits of a (a in thermo) x scaled b, the slope of b varies with a
      thermo_x_k    k > 0 adds the k best further (a, b) pairs by a score test on the training residuals
      final_scale   standardize every column of the final matrix (one-hots and interactions too) with
                    train mean and std, which also conditions gradient descent better
    Numeric NaN is imputed with the train median before scaling.
    """

    DEFAULT = dict(round_level=True, level_mode="num", log_money=True, nan_ind=True, body_split=True,
                   pos_impute="gk", pos_mode="pos", inter="none", inter_cols=None, poly=(), drop=(), gk_thr=40.0,
                   final_scale=False, impute="median", rep_onehot=False, age_mode="none", age_lo=17, age_hi=33,
                   age_x=(), pca=None, pos_clf="sklearn", pos_C=1.0, pos_tol=1e-6, pos_feats="attrs",
                   thermo=(), thermo_bins=16, money_nan_x=False, nan_x_thr=False, gk_x=(),
                   impute_chain=False, impute_gk=False, thermo_top=(), block_scale=None, money_zero_nan=False,
                   nan_both=False, thermo_x=(), thermo_x_k=0, money_cross_x=False)

    def __init__(self, **cfg):
        self.cfg = {**self.DEFAULT, **cfg}

    def _base(self, df):
        c = self.cfg
        X = df.drop(columns=[k for k in ("id", "target") if k in df.columns]).copy()
        if c["round_level"]:
            X["level_liga"] = X["level_liga"].round()
        if c["money_zero_nan"]:
            # a zero market value or wage marks a player without a club (no league level either), not a real price
            X[MONEY] = X[MONEY].mask(X[MONEY] == 0)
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
        self.imp_chain_ = {}
        if c["impute"] == "linear":
            # money_zero_nan: a money column complete in the raw data (gaji) stays a predictor, zeros as median
            self.imp_pred_ = [k for k in self.num_ if not X[k].isna().any()
                              or (c["money_zero_nan"] and k in MONEY and not df[k].isna().any())]
            P = X[self.imp_pred_].fillna(self.median_[self.imp_pred_]).values
            g = self._gk(X)
            nan_money = [k for k in MONEY if X[k].isna().any()]
            for k in self.num_:
                obs = X[k].notna().values
                if obs.all():
                    continue
                for grp in ((False, True) if c["impute_gk"] else (False,)):
                    rows = obs & (g == grp)
                    A = np.column_stack([np.ones(rows.sum()), P[rows]])
                    self.imp_[(k, grp)] = np.linalg.lstsq(A, X.loc[rows, k].values, rcond=None)[0]
                    # chained: a missing money column is also predicted from the other money column when that
                    # one is observed (log release clause ~ log value + 0.58, r = 0.99)
                    for j in (nan_money if c["impute_chain"] and k in nan_money else []):
                        if j == k:
                            continue
                        rj = rows & X[j].notna().values
                        A = np.column_stack([np.ones(rj.sum()), P[rj], X.loc[rj, j].values])
                        self.imp_chain_[(k, j, grp)] = np.linalg.lstsq(A, X.loc[rj, k].values, rcond=None)[0]
            self.imp_pat_ = {}
            if c["impute_chain"] == "pattern":
                # one regression per missingness pattern: every column observed in the row is a predictor
                # (pattern-submodel imputation, Mercaldo and Blume, "Missing data and prediction: the pattern
                # submodel", Biostatistics 2020); patterns with < 200 complete training rows keep the base imputation
                nanc = [k for k in self.num_ if X[k].isna().any()]
                Mi = X[nanc].isna().values
                for pat in {tuple(r) for r in Mi if r.any()}:
                    S = [nanc[i] for i, m in enumerate(pat) if m]
                    extra = [j for j in nanc if j not in S]
                    ok = X[extra].notna().all(axis=1).values
                    for k in S:
                        for grp in ((False, True) if c["impute_gk"] else (False,)):
                            rows = ok & X[k].notna().values & (g == grp)
                            if rows.sum() < 200:
                                continue
                            A = np.column_stack([np.ones(rows.sum()), P[rows], X.loc[rows, extra].values])
                            self.imp_pat_[(pat, k, grp)] = np.linalg.lstsq(A, X.loc[rows, k].values, rcond=None)[0]
                self.imp_nanc_ = nanc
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
        # thermo_top adds edges at extra upper quantiles (the rating curve bends at the very top)
        q = np.r_[np.linspace(0, 1, c["thermo_bins"] + 1)[1:-1], list(c["thermo_top"])]
        self.thermo_edges_ = {k: np.unique(np.quantile(F[k], q)) for k in self.thermo_cols_}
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
        self.thermo_x_ = tuple(c["thermo_x"])
        if c["thermo_x_k"]:
            self.thermo_x_ += self._score_thermo_x(df, y, F)
        if c["final_scale"]:
            self._bs_off = True  # final statistics come from the unscaled blocks
            M = self.transform(df)
            self._bs_off = False
            sd = M.std(0)
            self.fmu_, self.fsd_ = M.mean(0), np.where(sd > 0, sd, 1.0)
        self.pca_ = None
        if c["pca"]:
            self.pca_ = PCA(n_components=c["pca"], random_state=0).fit(self.transform(df))
        return self

    def _score_thermo_x(self, df, y, F):
        """thermo_x_k extra (a, b) pairs for thermo_x, ranked by the largest single-bit score statistic
        (r'v)^2 / v'v of (thermometer bit of a) x (scaled b) on the residuals of a ridge fit of the current matrix
        (the score test for adding one column to a least-squares model). Training rows only."""
        self._bs_off = True
        M = self.transform(df)
        self._bs_off = False
        sd = M.std(0)
        A = np.column_stack([np.ones(len(M)), (M - M.mean(0)) / np.where(sd > 0, sd, 1.0)])
        pen = 1e-3 * len(M) * np.r_[0.0, np.ones(A.shape[1] - 1)]  # light ridge for a stable solve, bias free
        r = y - A @ np.linalg.solve(A.T @ A + np.diag(pen), A.T @ y)
        Z = (F - self.mean_) / self.std_
        best = {}
        for a in self.thermo_cols_:
            B = (F[a].values[:, None] >= self.thermo_edges_[a][None, :]).astype(float)
            for b in self.num_:
                if b == a or (a, b) in self.thermo_x_:
                    continue
                V = B * Z[b].values[:, None]
                Vc = V - V.mean(0)
                best[(a, b)] = float(np.max((r @ Vc) ** 2 / np.maximum((Vc * Vc).sum(0), 1e-12)))
        return tuple(sorted(best, key=best.get, reverse=True)[:self.cfg["thermo_x_k"]])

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
            g = self._gk(X)
            for (k, grp), beta in self.imp_.items():
                miss = X[k].isna().values & (g == grp)
                if miss.any():
                    F.loc[miss, k] = beta[0] + P[miss] @ beta[1:]
            for (k, j, grp), beta in self.imp_chain_.items():
                m = X[k].isna().values & X[j].notna().values & (g == grp)
                if m.any():
                    F.loc[m, k] = beta[0] + np.column_stack([P[m], X.loc[m, j].values]) @ beta[1:]
            if getattr(self, "imp_pat_", None):
                Mi = X[self.imp_nanc_].isna().values
                for (pat, k, grp), beta in self.imp_pat_.items():
                    m = (Mi == np.array(pat)).all(axis=1) & (g == grp)
                    if m.any():
                        extra = [j for j, mm in zip(self.imp_nanc_, pat) if not mm]
                        F.loc[m, k] = beta[0] + np.column_stack([P[m], X.loc[m, extra].values]) @ beta[1:]
        F = F.fillna(self.median_)
        for k in self.nan_cols_:
            F[f"nan_{k}"] = X[k].isna().astype(float)
        if c["nan_both"]:
            # rows missing both market value and release clause (OOF bias +0.16, a bit more common in test)
            F["nan_both"] = (X["nilai_pasar"].isna() & X["klausul_pelepasan"].isna()).astype(float)
        if c["level_mode"] == "onehot":
            for v in (2.0, 3.0, 4.0):
                F[f"level_{int(v)}"] = (F["level_liga"] == v).astype(float)
        if c["rep_onehot"]:
            for v in (2, 3, 4, 5):
                F[f"rep_{v}"] = (F["reputasi_internasional"] == v).astype(float)
        return F

    def _gk(self, X):
        """Goalkeeper flag from the GK attributes (False everywhere unless impute_gk)."""
        if not self.cfg["impute_gk"]:
            return np.zeros(len(X), bool)
        return (X[["kiper_menyelam", "kiper_menangkap", "kiper_refleks"]].mean(axis=1) > self.cfg["gk_thr"]).values

    def _pos_label(self, pos):
        return pos.map(POS_GROUP) if self.cfg["pos_mode"] == "group" else pos

    def _clf_matrix(self, X, F):
        """Inputs of the position classifier: standardized numeric columns, plus left-foot and build
        indicators when pos_feats ends with '_cat' (left/right and body build differ by position)."""
        Z = ((F[self.clf_attrs_] - self.mean_[self.clf_attrs_]) / self.std_[self.clf_attrs_]).values
        if "_sq" in self.cfg["pos_feats"]:
            # squares of the standardized inputs: a quadratic (Gaussian-like) position profile instead of a linear one
            Z = np.column_stack([Z, Z ** 2])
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
            for a, b in getattr(self, "thermo_x_", c["thermo_x"]):
                # varying coefficient: the slope of b changes with the level of a (thermometer bit of a x scaled b);
                # Hastie and Tibshirani, "Varying-coefficient models", JRSS-B 1993
                e = self.thermo_edges_[a]
                parts.append((F[a].values[:, None] >= e[None, :]) * Z[b].values[:, None]); names += [f"thr_{a}_{i}*{b}" for i in range(len(e))]
        if c["money_nan_x"] or c["money_cross_x"]:
            M0, base = np.hstack(parts), list(names)
        if c["money_cross_x"]:
            # where one money column is missing, every column built from the other money columns (thermometer bits
            # too) gets its own slope: value, wage and clause are collinear (r 0.99), so the fit splits the money
            # signal between them and a median-filled column would drop its share. Interaction columns inside the one
            # Linear Regression, nothing is fitted to fill the value (round 7, CONSTRAINT Q-16)
            for k in [m for m in MONEY if m in self.money_nan_]:
                miss = X[k].isna().values[:, None]
                idx = [i for i, nm in enumerate(base) if any(j != k and (nm == j or j in nm.split("*") or nm.startswith(f"thr_{j}_"))
                                                             for j in MONEY)]
                parts.append(M0[:, idx] * miss); names += [f"nanx_{k}x{base[i]}" for i in idx]
        if c["money_nan_x"]:
            # separate slopes for imputed money: missing-indicator x every column built from that money column
            for k in self.money_nan_:
                miss = X[k].isna().values
                idx = [i for i, nm in enumerate(base) if nm == k or k in nm.split("*")
                       or (c["nan_x_thr"] and nm.startswith(f"thr_{k}_"))]
                if c["money_nan_x"] == "split":
                    # rows with every money column missing were imputed without the chain: their own slopes
                    both = X[self.money_nan_].isna().all(axis=1).values
                    parts.append(M0[:, idx] * (miss & ~both)[:, None]); names += [f"nan_{k}x{base[i]}" for i in idx]
                    parts.append(M0[:, idx] * (miss & both)[:, None]); names += [f"nanb_{k}x{base[i]}" for i in idx]
                else:
                    parts.append(M0[:, idx] * miss[:, None]); names += [f"nan_{k}x{base[i]}" for i in idx]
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
        if c["block_scale"] and not getattr(self, "_bs_off", False):
            # per-block penalty: columns whose name starts with a prefix are multiplied by s after scaling,
            # so the L1/L2 strength on that block becomes alpha / s (L1) or alpha / s^2 (L2)
            s = np.array([next((v for k, v in c["block_scale"].items() if nm.startswith(k)), 1.0) for nm in names])
            M = M * s
        return self.pca_.transform(M) if getattr(self, "pca_", None) is not None else M

    def fit_transform(self, df, y=None):
        return self.fit(df, y).transform(df)
