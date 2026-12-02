"""C4.5 decision tree from scratch (NumPy and the standard library only), the course version of T-01 to T-04.

Ported from C45Tree in src/kaggle/models.py. Lectures [8] to [13]:
  - Attribute choice by gain ratio, Gain / SplitInformation [13]. To avoid a near-zero SplitInformation
    favouring a weak attribute, only attributes with at least the average gain are compared [13].
  - Numeric attributes [11]: binary split at a threshold halfway between two sorted neighbouring values,
    chosen by information gain. The MDL correction log2(#cut points) / N is subtracted from the gain
    (Quinlan, "Improved Use of Continuous Attributes in C4.5", JAIR 4, 1996), since a numeric attribute
    gets many tries at a good threshold.
  - Categorical attributes (categorical_features): one branch per value seen in the training data. A value
    with no rows at the node gives an empty branch, which becomes a leaf with the parent's majority class
    [8], [22].
  - Missing values [12]: gain uses only rows where the attribute is known and is scaled by the known
    fraction F; SplitInformation counts "missing" as one more part; a row with a missing value goes down
    every branch with a fractional weight, at fit and at predict time. No imputation runs before the tree.
  - Overfitting [10]: depth and sample limits, plus pessimistic (error-based) post-pruning on the training
    data. A subtree is replaced by a leaf when the leaf's estimated errors are no larger. The upper
    confidence bound for the error rate with confidence factor cf is from Witten, Frank, and Hall,
    "Data Mining", 3rd ed., section 6.1.
  - laplace=True gives Laplace-corrected leaf probabilities (n_k + 1) / (n + K), which rank better for AUC
    (Provost and Domingos, "Tree Induction for Probability-Based Ranking", Machine Learning 52, 2003).
"""
import math

import numpy as np

from src.models.base import SaveLoadMixin


def _entropy(counts):
    """Entropy in bits of the class counts along the last axis; 0 * log 0 is taken as 0 [9]."""
    n = counts.sum(-1, keepdims=True)
    p = counts / np.where(n > 0, n, 1.0)
    return -(p * np.log2(np.where(p > 0, p, 1.0))).sum(-1)


def _z_from_cf(cf):
    """One-sided normal quantile z with P(Z > z) = cf, by bisection on erfc (standard library only)."""
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > cf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class DecisionTreeC45(SaveLoadMixin):
    def __init__(self, max_depth=None, min_samples_split=4, min_samples_leaf=2, pruning=True, cf=0.25,
                 laplace=True, mdl_correction=True, categorical_features=None, random_state=42):
        self.max_depth, self.min_samples_split, self.min_samples_leaf = max_depth, min_samples_split, min_samples_leaf
        self.pruning, self.cf, self.laplace, self.mdl_correction = pruning, cf, laplace, mdl_correction
        # random_state is kept for the shared interface; the tree has no randomness
        self.categorical_features, self.random_state = list(categorical_features or []), random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self._cat = set(self.categorical_features)
        # every value of a categorical attribute in the training data, so a node can create empty branches
        self.cat_values_ = {j: np.unique(X[~np.isnan(X[:, j]), j]) for j in self._cat}
        w = np.ones(len(yi))
        # information gain of every attribute at the root, for checking against the lecture example [9]
        self.root_gains_ = {c[2]: float(c[0]) for c in self._candidates(X, yi, w, w.sum())}
        self.root_ = self._grow(X, yi, w, 0)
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
            vals = self.cat_values_[j]
            masks = [known & (col == v) for v in vals]
        else:
            masks = [known & (col <= thr), known & (col > thr)]
        wk = np.array([w[m].sum() for m in masks])
        frac = wk / wk.sum()
        miss = ~known
        children = []
        for m, f in zip(masks, frac):
            if f == 0:
                # empty branch: a leaf that predicts the parent's class distribution, so its majority [8], [22];
                # its own weight is 0, so pruning counts no errors for it
                children.append({"leaf": True, "dist": np.zeros(self.n_classes_), "pred": dist})
                continue
            idx = m | miss
            cw = np.where(m, w, w * f)[idx]
            children.append(self._grow(X[idx], y[idx], cw, depth + 1))
        return {"leaf": False, "dist": dist, "feat": j, "thr": thr, "vals": vals, "frac": frac, "children": children}

    def _candidates(self, X, y, w, N):
        """(gain, split parts, feature, threshold, values) for every attribute that can split this node."""
        K, mleaf = self.n_classes_, self.min_samples_leaf
        cands = []
        for j in range(X.shape[1]):
            col = X[:, j]
            known = ~np.isnan(col)
            Nk = w[known].sum()
            if Nk < 2 * mleaf:
                continue
            xk, yk, wk = col[known], y[known], w[known]
            F = Nk / N  # known fraction [12]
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
            # numeric: sort once, class counts left of every cut point by a cumulative sum [11]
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
        return cands

    def _best_split(self, X, y, w, N):
        cands = [c for c in self._candidates(X, y, w, N) if c[0] > 1e-12]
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
        """Pessimistic error count: N times the upper confidence bound of the training error rate."""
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
            out[idx] += wts[:, None] * self._leaf_proba(node.get("pred", node["dist"]))
            return
        col = X[idx, node["feat"]]
        known = ~np.isnan(col)
        if node["vals"] is not None:
            masks = [known & (col == v) for v in node["vals"]]
            # a category never seen in training is routed like a missing value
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
