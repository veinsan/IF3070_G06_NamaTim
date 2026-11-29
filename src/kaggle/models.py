"""From-scratch models for the Kaggle tasks. NumPy and the standard library only.

Interface (docs/ARCHITECTURE.md): fit(X, y) -> self, predict(X), predict_proba(X) for classifiers,
save(path), load(path). Anything random takes random_state.
"""
import math
import pickle

import numpy as np


class SaveLoadMixin:
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))
        return obj


def _soft_threshold(w, t):
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)


class _GDLinearBase(SaveLoadMixin):
    """Shared (proximal) gradient descent engine for linear and logistic regression.

    Objective: data_loss(w, b) + l2/2 * ||w||^2 + l1 * ||w||_1, the bias b is never penalized.
    L1 is handled with the proximal (soft-threshold) step of ISTA instead of a subgradient.
    optimizer="gd" is plain batch gradient descent. optimizer="nesterov" adds Nesterov momentum (FISTA)
    with gradient-based adaptive restart.
    Sources: Beck and Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse
    Problems", SIAM J. Imaging Sci. 2009; O'Donoghue and Candes, "Adaptive Restart for Accelerated
    Gradient Schemes", Found. Comput. Math. 2015.
    """

    def __init__(self, penalty=None, alpha=0.0, l1_ratio=0.5, lr="auto", n_iter=3000, tol=1e-6,
                 batch_size=None, optimizer="nesterov", random_state=42):
        self.penalty, self.alpha, self.l1_ratio = penalty, alpha, l1_ratio
        self.lr, self.n_iter, self.tol = lr, n_iter, tol
        self.batch_size, self.optimizer, self.random_state = batch_size, optimizer, random_state

    def _l1_l2(self):
        a = float(self.alpha)
        if self.penalty == "elasticnet" and np.ndim(self.l1_ratio):
            # one l1_ratio per column: a block can be L1-heavy while the rest stays L2
            r = np.asarray(self.l1_ratio, float)
            return a * r, a * (1 - r)
        return {None: (0.0, 0.0), "l2": (0.0, a), "l1": (a, 0.0),
                "elasticnet": (a * self.l1_ratio, a * (1 - self.l1_ratio))}[self.penalty]

    def _objective(self, X, y, w, b, l1, l2):
        return self._data_loss(X, y, w, b) + 0.5 * np.sum(l2 * w * w) + np.sum(l1 * np.abs(w))

    def _fit_gd(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        l1, l2 = self._l1_l2()
        if self.lr == "auto":
            # step 1/L, L = Lipschitz constant of the smooth part, from the spectral norm of [X, 1]
            s = np.linalg.norm(np.column_stack([X, np.ones(n)]), 2)
            lr = 1.0 / (self._curv * s * s / n + np.max(l2))
        else:
            lr = float(self.lr)
        w, b = np.zeros(d), self._init_bias(y)
        self.history_ = []
        if self.batch_size is None:
            w_prev, b_prev, t = w.copy(), b, 1.0
            for it in range(self.n_iter):
                if self.optimizer == "nesterov":
                    t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
                    beta = (t - 1) / t_new
                    vw, vb = w + beta * (w - w_prev), b + beta * (b - b_prev)
                else:
                    t_new, vw, vb = 1.0, w, b
                gw, gb = self._grad(X, y, vw, vb)
                w_new = vw - lr * (gw + l2 * vw)
                b_new = vb - lr * gb
                if np.any(l1 > 0):
                    w_new = _soft_threshold(w_new, lr * l1)
                # adaptive restart: momentum points uphill, reset it
                if self.optimizer == "nesterov" and (vw - w_new) @ (w_new - w) + (vb - b_new) * (b_new - b) > 0:
                    t_new = 1.0
                step = max(np.max(np.abs(w_new - w)) if d else 0.0, abs(b_new - b))
                w_prev, b_prev, w, b, t = w, b, w_new, b_new, t_new
                self.history_.append(self._objective(X, y, w, b, l1, l2))
                if step < self.tol:
                    break
        else:
            rng = np.random.default_rng(self.random_state)
            for epoch in range(self.n_iter):
                perm = rng.permutation(n)
                for s in range(0, n, self.batch_size):
                    idx = perm[s:s + self.batch_size]
                    gw, gb = self._grad(X[idx], y[idx], w, b)
                    w = w - lr * (gw + l2 * w)
                    b = b - lr * gb
                    if np.any(l1 > 0):
                        w = _soft_threshold(w, lr * l1)
                self.history_.append(self._objective(X, y, w, b, l1, l2))
        self.coef_, self.intercept_, self.n_iter_ = w, float(b), len(self.history_)
        return self


class LogisticRegressionGD(_GDLinearBase):
    """Binary logistic regression with None, l1, l2, or elasticnet penalty. Expects imputed, scaled X."""

    _curv = 0.25

    @staticmethod
    def _sigmoid(z):
        return 0.5 * (1.0 + np.tanh(0.5 * z))

    def _init_bias(self, y):
        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    def _data_loss(self, X, y, w, b):
        z = X @ w + b
        # log(1 + exp(z)) - y z, computed stably
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def _grad(self, X, y, w, b):
        r = self._sigmoid(X @ w + b) - y
        return X.T @ r / len(y), float(r.mean())

    def fit(self, X, y):
        self.classes_, yi = np.unique(y, return_inverse=True)
        return self._fit_gd(X, yi)

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = self._sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class SoftmaxRegressionGD(SaveLoadMixin):
    """Multinomial logistic (softmax) regression with an L2 penalty, bias not penalized. Expects scaled X.

    Objective: mean cross-entropy + alpha/2 * ||W||^2. Batch gradient descent with Nesterov momentum and
    gradient-based adaptive restart (same sources as _GDLinearBase). Step 1/L with L = ||[X, 1]||_2^2 / (2n) + alpha,
    since the Hessian of the softmax cross-entropy is bounded by 1/2 times the identity per sample
    (Bohning, "Multinomial logistic regression algorithm", Ann. Inst. Stat. Math. 1992).
    alpha = 1 / (C * n) gives the same optimum as scikit-learn LogisticRegression(C=C).
    """

    def __init__(self, alpha=1e-4, n_iter=5000, tol=1e-7):
        self.alpha, self.n_iter, self.tol = alpha, n_iter, tol

    @staticmethod
    def _softmax(Z):
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        n, d = X.shape
        K = len(self.classes_)
        Y = np.eye(K)[yi]
        a = float(self.alpha)
        lr = 1.0 / (0.5 * np.linalg.norm(np.column_stack([X, np.ones(n)]), 2) ** 2 / n + a)
        W, b = np.zeros((d, K)), np.log(Y.mean(0) + 1e-12)
        W_prev, b_prev, t = W.copy(), b.copy(), 1.0
        for it in range(self.n_iter):
            t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
            beta = (t - 1) / t_new
            vW, vb = W + beta * (W - W_prev), b + beta * (b - b_prev)
            R = self._softmax(X @ vW + vb) - Y
            W_new = vW - lr * (X.T @ R / n + a * vW)
            b_new = vb - lr * R.mean(0)
            if np.sum((vW - W_new) * (W_new - W)) + (vb - b_new) @ (b_new - b) > 0:
                t_new = 1.0
            step = max(np.abs(W_new - W).max(), np.abs(b_new - b).max())
            W_prev, b_prev, W, b, t = W, b, W_new, b_new, t_new
            if step < self.tol:
                break
        self.coef_, self.intercept_, self.n_iter_ = W, b, it + 1
        return self

    def predict_proba(self, X):
        return self._softmax(np.asarray(X, float) @ self.coef_ + self.intercept_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class LinearRegressionGD(_GDLinearBase):
    """Linear regression, loss = mean squared error / 2, penalty None, l2, or l1. Expects standardized X.

    solver="normal" solves the (ridge) normal equation instead, as a comparator only.
    round_sigma: the target is an integer (a rounded latent rating). With round_sigma = s, predict() returns the mean
    of round(f) for a latent f ~ N(Xw + b, s^2), which minimizes the expected squared error when y = round(f) (the
    rounded / grouped-data model: D. F. Heitjan, "Inference from grouped continuous data: a review", Statistical
    Science 4(2), 1989). s is a hyperparameter chosen by cross-validation; None returns Xw + b.
    """

    _curv = 1.0

    def __init__(self, penalty=None, alpha=0.0, lr="auto", n_iter=5000, tol=1e-7, batch_size=None,
                 optimizer="nesterov", solver="gd", random_state=42, round_sigma=None):
        super().__init__(penalty=penalty, alpha=alpha, lr=lr, n_iter=n_iter, tol=tol, batch_size=batch_size,
                         optimizer=optimizer, random_state=random_state)
        self.solver, self.round_sigma = solver, round_sigma

    def _init_bias(self, y):
        return float(y.mean())

    def _data_loss(self, X, y, w, b):
        r = X @ w + b - y
        return float(0.5 * np.mean(r * r))

    def _grad(self, X, y, w, b):
        r = X @ w + b - y
        return X.T @ r / len(y), float(r.mean())

    def fit(self, X, y):
        if self.solver == "gd":
            return self._fit_gd(X, y)
        if self.penalty not in (None, "l2"):
            raise ValueError("normal equation supports penalty None or 'l2' only")
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        A = np.column_stack([np.ones(n), X])
        reg = np.eye(d + 1) * (n * self.alpha if self.penalty == "l2" else 0.0)
        reg[0, 0] = 0.0  # bias not regularized
        theta = np.linalg.solve(A.T @ A + reg, A.T @ y)
        self.intercept_, self.coef_, self.history_, self.n_iter_ = float(theta[0]), theta[1:], [], 0
        return self

    def predict(self, X, round_sigma=None, support=None):
        """round_sigma overrides the fitted setting for this call; it may be one value per row. support: None or
        (lo, hi, eps), per-row bounds of the integer target (see rounded_mean)."""
        f = np.asarray(X, float) @ self.coef_ + self.intercept_
        s = getattr(self, "round_sigma", None) if round_sigma is None else round_sigma
        return f if s is None else rounded_mean(f, s, support=support)


_erf = np.vectorize(math.erf)


def rounded_mean(f, sigma, width=6, support=None):
    """E[round(F)] for F ~ N(f, sigma^2): sum over integers k near f of k * P(k - 1/2 <= F < k + 1/2).
    sigma is one value or one value per row. support = (lo, hi, eps): integers outside [lo, hi] (per row) keep only
    eps of their probability before renormalizing, a known range of the integer target (truncated rounding)."""
    f = np.asarray(f, float)
    s = np.broadcast_to(np.asarray(sigma, float), f.shape)[:, None]
    width = max(width, int(np.ceil(6 * s.max())) + 1)  # cover +-6 sigma of the latent value
    k = np.floor(f)[:, None] + np.arange(-width + 1, width + 1)[None, :]
    cdf = lambda t: 0.5 * (1.0 + _erf(t / (s * math.sqrt(2.0))))
    w = cdf(k + 0.5 - f[:, None]) - cdf(k - 0.5 - f[:, None])
    if support is not None:
        lo, hi, eps = support
        inside = (k >= np.asarray(lo, float)[:, None]) & (k <= np.asarray(hi, float)[:, None])
        w = np.where(inside, w, eps * w)
    return (w * k).sum(1) / w.sum(1)


class NaiveBayes(SaveLoadMixin):
    """Naive Bayes: Gaussian likelihood for numeric columns, Laplace-smoothed categorical likelihood for
    columns in categorical_features (integer or any hashable codes). Works in log space.

    NaN in a feature is ignored at fit time and marginalized out (term skipped) at predict time.
    A category unseen in training gets the smoothed probability of an empty count, never zero.
    var_smoothing follows scikit-learn's GaussianNB: epsilon = var_smoothing * max feature variance.
    """

    def __init__(self, categorical_features=None, var_smoothing=1e-9, alpha=1.0):
        self.categorical_features = list(categorical_features or [])
        self.var_smoothing, self.alpha = var_smoothing, alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        K, d = len(self.classes_), X.shape[1]
        self.class_log_prior_ = np.log(np.bincount(yi, minlength=K) / len(yi))
        cat = set(self.categorical_features)
        self.num_idx_ = np.array([j for j in range(d) if j not in cat], dtype=int)
        Xn = X[:, self.num_idx_]
        eps = self.var_smoothing * (np.nanmax(np.nanvar(Xn, axis=0)) if Xn.size else 0.0)
        self.theta_ = np.array([np.nanmean(Xn[yi == k], axis=0) for k in range(K)])
        self.var_ = np.array([np.nanvar(Xn[yi == k], axis=0) for k in range(K)]) + eps
        self.var_ = np.where(self.var_ > 0, self.var_, 1e-12)
        self.cat_tables_ = {}
        for j in self.categorical_features:
            col = X[:, j]
            known = ~np.isnan(col)
            vals = np.unique(col[known])
            V = len(vals) + 1  # +1 slot for unseen categories
            counts = np.array([[np.sum((col == v) & (yi == k)) for v in vals] for k in range(K)], float)
            tot = counts.sum(1, keepdims=True)
            logp = np.log((counts + self.alpha) / (tot + self.alpha * V))
            unseen = np.log(self.alpha / (tot[:, 0] + self.alpha * V))
            self.cat_tables_[j] = (vals, logp, unseen)
        return self

    def _joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        jll = np.tile(self.class_log_prior_, (len(X), 1))
        Xn = X[:, self.num_idx_]
        for k in range(len(self.classes_)):
            ll = -0.5 * (np.log(2 * np.pi * self.var_[k]) + (Xn - self.theta_[k]) ** 2 / self.var_[k])
            jll[:, k] += np.nansum(ll, axis=1)
        for j, (vals, logp, unseen) in self.cat_tables_.items():
            col = X[:, j]
            pos = np.searchsorted(vals, col)
            pos_c = np.clip(pos, 0, max(len(vals) - 1, 0))
            hit = (pos < len(vals)) & (vals[pos_c] == col) if len(vals) else np.zeros(len(col), bool)
            known = ~np.isnan(col)
            for k in range(len(self.classes_)):
                term = np.where(hit, logp[k, pos_c] if len(vals) else 0.0, unseen[k])
                jll[:, k] += np.where(known, term, 0.0)
        return jll

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _entropy(counts):
    n = counts.sum(-1, keepdims=True)
    p = counts / np.where(n > 0, n, 1.0)
    return -(p * np.log2(np.where(p > 0, p, 1.0))).sum(-1)


def _z_from_cf(cf):
    # one-sided normal quantile z with P(Z > z) = cf, by bisection on erfc (stdlib only)
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > cf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class C45Tree(SaveLoadMixin):
    """C4.5 decision tree (Quinlan 1993) for numeric and categorical features with missing values.

    - Attribute choice by gain ratio among attributes with at least average gain.
    - Numeric attributes: binary threshold split, threshold chosen by information gain, with the MDL
      correction log2(#cut points)/N from Quinlan, "Improved Use of Continuous Attributes in C4.5",
      JAIR 4, 1996.
    - Categorical attributes (categorical_features): one branch per value seen at the node.
    - Missing values: gain is scaled by the known fraction, split info counts "missing" as a branch, and
      a case with a missing value goes down every branch with a fractional weight (fit and predict).
    - Pruning: error-based (pessimistic) subtree replacement with confidence factor cf, using the upper
      confidence bound of Witten, Frank, and Hall, "Data Mining", 3rd ed., section 6.1.
    - laplace=True uses Laplace-corrected leaf probabilities, which ranks better for AUC (Provost and
      Domingos, "Tree Induction for Probability-Based Ranking", Machine Learning 52, 2003).
    """

    def __init__(self, max_depth=None, min_samples_split=4, min_samples_leaf=2, pruning=True, cf=0.25,
                 laplace=True, mdl_correction=True, categorical_features=None, random_state=42):
        self.max_depth, self.min_samples_split, self.min_samples_leaf = max_depth, min_samples_split, min_samples_leaf
        self.pruning, self.cf, self.laplace, self.mdl_correction = pruning, cf, laplace, mdl_correction
        self.categorical_features, self.random_state = list(categorical_features or []), random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self._cat = set(self.categorical_features)
        self.root_ = self._grow(X, yi, np.ones(len(yi)), 0)
        if self.pruning:
            self._z = _z_from_cf(self.cf)
            self._prune(self.root_)
        return self

    def _leaf(self, dist):
        return {"leaf": True, "dist": dist}

    def _grow(self, X, y, w, depth):
        dist = np.bincount(y, weights=w, minlength=self.n_classes_)
        N = dist.sum()
        if (self.max_depth is not None and depth >= self.max_depth) or N < self.min_samples_split \
                or dist.max() >= N - 1e-9:
            return self._leaf(dist)
        best = self._best_split(X, y, w, N)
        if best is None:
            return self._leaf(dist)
        j, thr, vals = best
        col = X[:, j]
        known = ~np.isnan(col)
        if j in self._cat:
            masks = [known & (col == v) for v in vals]
        else:
            masks = [known & (col <= thr), known & (col > thr)]
        wk = np.array([w[m].sum() for m in masks])
        frac = wk / wk.sum()
        miss = ~known
        children = []
        for m, f in zip(masks, frac):
            idx = m | miss
            cw = np.where(m, w, w * f)[idx]
            children.append(self._grow(X[idx], y[idx], cw, depth + 1))
        return {"leaf": False, "dist": dist, "feat": j, "thr": thr, "vals": vals, "frac": frac, "children": children}

    def _best_split(self, X, y, w, N):
        K, mleaf = self.n_classes_, self.min_samples_leaf
        cands = []
        for j in range(X.shape[1]):
            col = X[:, j]
            known = ~np.isnan(col)
            Nk = w[known].sum()
            if Nk < 2 * mleaf:
                continue
            xk, yk, wk = col[known], y[known], w[known]
            F = Nk / N
            base = _entropy(np.bincount(yk, weights=wk, minlength=K))
            if j in self._cat:
                vals, inv = np.unique(xk, return_inverse=True)
                if len(vals) < 2:
                    continue
                C = np.zeros((len(vals), K))
                np.add.at(C, (inv, yk), wk)
                bw = C.sum(1)
                if (bw >= mleaf).sum() < 2:
                    continue
                gain = F * (base - (bw * _entropy(C)).sum() / Nk)
                parts = np.append(bw, N - Nk) / N
                cands.append((gain, parts, j, None, vals))
                continue
            order = np.argsort(xk, kind="stable")
            xs, ys, ws = xk[order], yk[order], wk[order]
            onehot = np.zeros((len(xs), K))
            onehot[np.arange(len(xs)), ys] = ws
            C = np.cumsum(onehot, axis=0)[:-1]
            cut = xs[:-1] < xs[1:]
            if not cut.any():
                continue
            wl = C.sum(1)
            ok = cut & (wl >= mleaf) & (Nk - wl >= mleaf)
            if not ok.any():
                continue
            tot = C[-1] + onehot[-1]
            Cl, Cr = C[ok], tot - C[ok]
            wl_ok = wl[ok]
            info = base - (wl_ok * _entropy(Cl) + (Nk - wl_ok) * _entropy(Cr)) / Nk
            i = int(np.argmax(info))
            gain = F * info[i]
            if self.mdl_correction:
                gain -= math.log2(max(int(cut.sum()), 1)) / N
            pos = np.flatnonzero(ok)[i]
            thr = (xs[pos] + xs[pos + 1]) / 2
            parts = np.array([wl_ok[i], Nk - wl_ok[i], N - Nk]) / N
            cands.append((gain, parts, j, thr, None))
        cands = [c for c in cands if c[0] > 1e-12]
        if not cands:
            return None
        avg = np.mean([c[0] for c in cands])
        best, best_ratio = None, -1.0
        for gain, parts, j, thr, vals in cands:
            if gain < avg - 1e-12:
                continue
            p = parts[parts > 0]
            split_info = -(p * np.log2(p)).sum()
            ratio = gain / split_info if split_info > 0 else 0.0
            if ratio > best_ratio:
                best, best_ratio = (j, thr, vals), ratio
        return best

    def _est_errors(self, dist):
        N = dist.sum()
        if N <= 0:
            return 0.0
        f, z = (N - dist.max()) / N, self._z
        e = (f + z * z / (2 * N) + z * math.sqrt(max(f / N - f * f / N + z * z / (4 * N * N), 0.0))) / (1 + z * z / N)
        return N * e

    def _prune(self, node):
        leaf_err = self._est_errors(node["dist"])
        if node["leaf"]:
            return leaf_err
        sub_err = sum(self._prune(c) for c in node["children"])
        if leaf_err <= sub_err + 0.1:
            for k in ("feat", "thr", "vals", "frac", "children"):
                node.pop(k)
            node["leaf"] = True
            return leaf_err
        return sub_err

    def _leaf_proba(self, dist):
        if self.laplace:
            return (dist + 1.0) / (dist.sum() + self.n_classes_)
        s = dist.sum()
        return dist / s if s > 0 else np.full(self.n_classes_, 1.0 / self.n_classes_)

    def _route(self, node, X, idx, wts, out):
        if node["leaf"]:
            out[idx] += wts[:, None] * self._leaf_proba(node["dist"])
            return
        col = X[idx, node["feat"]]
        known = ~np.isnan(col)
        if node["vals"] is not None:
            masks = [known & (col == v) for v in node["vals"]]
            # unseen category is routed like a missing value
            miss = ~np.any(masks, axis=0)
        else:
            masks = [known & (col <= node["thr"]), known & (col > node["thr"])]
            miss = ~known
        for m, f, child in zip(masks, node["frac"], node["children"]):
            sel = m | miss
            if sel.any():
                self._route(child, X, idx[sel], np.where(m, wts, wts * f)[sel], out)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        out = np.zeros((len(X), self.n_classes_))
        self._route(self.root_, X, np.arange(len(X)), np.ones(len(X)), out)
        return out / out.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def n_nodes(self, node=None):
        node = self.root_ if node is None else node
        return 1 + (0 if node["leaf"] else sum(self.n_nodes(c) for c in node["children"]))
