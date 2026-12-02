"""Naive Bayes classifier from scratch (NumPy only), the course version of B-01.

Lecture [5] (Bayes Net, Naive Bayes as the simplest network: the class is the only parent of every feature):
    v_NB = argmax_v  P(v) * prod_i P(a_i | v)
  - P(v) = count(v) / N.
  - Categorical feature: P(a | v) = (count(a, v) + alpha) / (count(v) + alpha * |V_i|), where |V_i| is the
    number of distinct values of feature i in the training data. alpha = 1 is the Laplace smoothing of the
    lecture (+1 per count), so no probability is zero; alpha = 0 gives the plain counts of the slide.
  - Numeric feature: a Gaussian likelihood N(a; mu_v, sigma_v^2) with the class mean and variance. This is not
    in the slides; source: G. H. John and P. Langley, "Estimating Continuous Distributions in Bayesian
    Classifiers", UAI 1995, and scikit-learn's GaussianNB (https://scikit-learn.org/stable/modules/naive_bayes.html),
    whose var_smoothing (epsilon = var_smoothing * largest feature variance, added to every variance) is reused
    so that a constant feature does not divide by zero.
  - Log space: the product of many small probabilities underflows, so the sum of logs is used instead
    (C. D. Manning, P. Raghavan, H. Schuetze, "Introduction to Information Retrieval", 2008, section 13.2).
  - Missing value (NaN or None): the feature is left out of the product for that row, which is the same as
    summing P(a_i | v) over every value of a_i (it equals 1). At fit time a missing value is not counted, so
    count(v) above is the number of class-v rows where feature i is known.
  - A category never seen in training has count 0 in every class, so with alpha > 0 it gets
    alpha / (count(v) + alpha * |V_i|), never zero. With alpha = 0 it carries no information and is skipped.

Categorical columns may hold numbers or strings (an object array). Numeric columns must be numbers.
"""
import numpy as np

from src.models.base import SaveLoadMixin


def _is_missing(v):
    return v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))


class NaiveBayesScratch(SaveLoadMixin):
    def __init__(self, categorical_features=None, alpha=1.0, var_smoothing=1e-9):
        self.categorical_features = list(categorical_features or [])
        self.alpha, self.var_smoothing = alpha, var_smoothing

    # ----- fit -----
    def fit(self, X, y):
        X = np.asarray(X, dtype=object if np.asarray(X).dtype == object else float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D with one row per label")
        self.n_features_in_ = X.shape[1]
        self.classes_, yi = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        self.class_count_ = np.bincount(yi, minlength=K).astype(float)
        self.class_log_prior_ = np.log(self.class_count_ / len(yi))  # P(v) = count(v) / N

        cat = set(self.categorical_features)
        self.num_idx_ = np.array([j for j in range(X.shape[1]) if j not in cat], dtype=int)
        self._fit_gaussian(X[:, self.num_idx_].astype(float), yi, K)

        # categorical tables: values_[j], counts_[j] (K x |V_j|), feature_log_prob_[j], unseen_log_prob_[j]
        self.values_, self.counts_, self.feature_log_prob_, self.unseen_log_prob_ = {}, {}, {}, {}
        for j in self.categorical_features:
            col = X[:, j]
            known = np.array([not _is_missing(v) for v in col])
            vals = np.unique(col[known])
            index = {v: i for i, v in enumerate(vals)}
            counts = np.zeros((K, len(vals)))
            for v, k in zip(col[known], yi[known]):
                counts[k, index[v]] += 1
            n_known = counts.sum(axis=1, keepdims=True)  # count(v) among rows where feature j is known
            V = len(vals)
            with np.errstate(divide="ignore", invalid="ignore"):
                prob = (counts + self.alpha) / (n_known + self.alpha * V)
                logp = np.log(prob)
                unseen = np.log(self.alpha / (n_known[:, 0] + self.alpha * V)) if self.alpha > 0 else None
            self.values_[j], self.counts_[j] = vals, counts
            self.feature_log_prob_[j], self.unseen_log_prob_[j] = logp, unseen
        return self

    def _fit_gaussian(self, Xn, yi, K):
        d = Xn.shape[1]
        self.theta_, self.var_ = np.zeros((K, d)), np.ones((K, d))
        if d == 0:
            return
        eps = self.var_smoothing * np.nanmax(np.nanvar(Xn, axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            for k in range(K):
                Xk = Xn[yi == k]
                n_known = (~np.isnan(Xk)).sum(axis=0)
                mean = np.nansum(Xk, axis=0) / np.maximum(n_known, 1)
                var = np.nansum((Xk - mean) ** 2, axis=0) / np.maximum(n_known, 1)
                # a class with no known value of a feature: that feature gives no evidence for the class
                self.theta_[k] = np.where(n_known > 0, mean, 0.0)
                self.var_[k] = np.where(n_known > 0, var, 1.0)
        self.var_ = self.var_ + eps
        self.var_ = np.where(self.var_ > 0, self.var_, 1e-12)

    # ----- predict -----
    def joint_log_likelihood(self, X):
        """log P(v) + sum_i log P(a_i | v) for every row and class, shape (n_samples, n_classes)."""
        X = np.asarray(X, dtype=object if np.asarray(X).dtype == object else float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        K = len(self.classes_)
        jll = np.tile(self.class_log_prior_, (len(X), 1))

        if len(self.num_idx_):
            Xn = X[:, self.num_idx_].astype(float)
            for k in range(K):
                ll = -0.5 * (np.log(2 * np.pi * self.var_[k]) + (Xn - self.theta_[k]) ** 2 / self.var_[k])
                jll[:, k] += np.nansum(ll, axis=1)  # NaN term (missing value) is left out of the product

        for j in self.categorical_features:
            index = {v: i for i, v in enumerate(self.values_[j])}
            logp, unseen = self.feature_log_prob_[j], self.unseen_log_prob_[j]
            for r, v in enumerate(X[:, j]):
                if _is_missing(v):
                    continue
                i = index.get(v)
                if i is not None:
                    jll[r] += logp[:, i]
                elif unseen is not None:
                    jll[r] += unseen
        return jll

    def predict_log_proba(self, X):
        jll = self.joint_log_likelihood(X)
        # a row where every class has probability 0 (only possible with alpha = 0) falls back to the prior
        dead = ~np.isfinite(jll.max(axis=1))
        jll[dead] = self.class_log_prior_
        m = jll.max(axis=1, keepdims=True)
        return jll - (m + np.log(np.exp(jll - m).sum(axis=1, keepdims=True)))  # log-sum-exp normalization

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        # argmax returns the first class on a tie, so every run gives the same answer
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]
