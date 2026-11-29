"""From-scratch KNN (classification and regression) and a CART regression tree for the Kaggle tasks (NumPy only).

KNN follows lectures [4], [21]: Minkowski distance (p = 1 Manhattan, p = 2 Euclidean) on scaled numeric features,
majority or distance-weighted voting, predict_proba = (weighted) vote share. Learned feature weights scale each
column before the distance (feature weighting, Cunningham and Delany [21]):
  - 'nca': diagonal Neighbourhood Components Analysis on the training rows (svm.learn_nca_diag, Goldberger et al. 2004)
  - 'corr': |Pearson correlation| of each column with the target on the training rows (a filter weight)
Ties in distance are broken by training-row order (stable sort), so every run gives the same neighbours.

RegressionTree is CART for regression [23], [24]: binary splits on a threshold between sorted neighbouring values,
chosen by the largest reduction of the squared error (variance), mean of the target in each leaf, stopping at
max_depth / min_samples_leaf (L. Breiman, J. Friedman, R. Olshen, C. Stone, "Classification and Regression Trees",
1984). Missing values must be imputed before the tree.
"""
import numpy as np

from src.kaggle.models import SaveLoadMixin
from src.kaggle.svm import learn_nca_diag


class KNN(SaveLoadMixin):
    def __init__(self, k=15, p=2, weights="distance", learn=None, task="cls", nca_kw=None):
        self.k, self.p, self.weights, self.learn, self.task, self.nca_kw = k, p, weights, learn, task, nca_kw or {}

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.y_ = np.asarray(y, float)
        d = X.shape[1]
        if self.learn == "nca":
            th, _ = learn_nca_diag(X, y, np.full(d, 1.0 / d), **self.nca_kw)
            self.w_ = np.sqrt(th / th.mean())
        elif self.learn == "corr":
            Xc, yc = X - X.mean(0), self.y_ - self.y_.mean()
            r = np.abs(Xc.T @ yc) / (np.sqrt((Xc * Xc).sum(0) * (yc @ yc)) + 1e-12)
            self.w_ = r / r.mean()
        else:
            self.w_ = np.ones(d)
        self.X_ = X * self.w_
        return self

    def _neighbours(self, X):
        A = np.asarray(X, float) * self.w_
        D_out, I_out = [], []
        for s in range(0, len(A), 512):
            a = A[s:s + 512]
            if self.p == 2:
                D = np.sqrt(np.maximum((a * a).sum(1)[:, None] + (self.X_ * self.X_).sum(1)[None, :] - 2 * a @ self.X_.T, 0))
            else:
                D = (np.abs(a[:, None, :] - self.X_[None, :, :]) ** self.p).sum(2) ** (1.0 / self.p)
            I = np.argpartition(D, self.k, axis=1)[:, :self.k]
            Dk = np.take_along_axis(D, I, 1)
            # stable order by (distance, training index): ties always break the same way
            o = np.lexsort((I, Dk), axis=1)
            D_out.append(np.take_along_axis(Dk, o, 1)); I_out.append(np.take_along_axis(I, o, 1))
        return np.vstack(D_out), np.vstack(I_out)

    def _vote(self, X):
        D, I = self._neighbours(X)
        w = 1.0 / (D + 1e-9) if self.weights == "distance" else np.ones_like(D)
        return (self.y_[I] * w).sum(1) / w.sum(1)

    def predict_proba(self, X):
        p = self._vote(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        v = self._vote(X)
        return v if self.task == "reg" else (v > 0.5).astype(int)


class RegressionTree(SaveLoadMixin):
    def __init__(self, max_depth=8, min_samples_leaf=20):
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.tree_ = self._grow(X, y, 0)
        return self

    def _best(self, X, y):
        n, m = len(y), self.min_samples_leaf
        best = (0.0, None, None)
        total = y.sum()
        base = (y * y).sum() - total * total / n
        for j in range(X.shape[1]):
            o = np.argsort(X[:, j], kind="stable")
            xs, ys = X[o, j], y[o]
            cs = np.cumsum(ys)[:-1]
            cq = np.cumsum(ys * ys)[:-1]
            nl = np.arange(1, n)
            sse = (cq - cs * cs / nl) + ((ys * ys).sum() - cq - (total - cs) ** 2 / (n - nl))
            ok = (xs[1:] > xs[:-1]) & (nl >= m) & (n - nl >= m)
            if ok.any():
                i = np.argmin(np.where(ok, sse, np.inf))
                gain = base - sse[i]
                if gain > best[0]:
                    best = (gain, j, 0.5 * (xs[i] + xs[i + 1]))
        return best

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return float(y.mean())
        gain, j, t = self._best(X, y)
        if j is None:
            return float(y.mean())
        left = X[:, j] <= t
        return (j, t, self._grow(X[left], y[left], depth + 1), self._grow(X[~left], y[~left], depth + 1))

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.empty(len(X))
        stack = [(self.tree_, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if not isinstance(node, tuple):
                out[idx] = node
                continue
            j, t, l, r = node
            m = X[idx, j] <= t
            stack += [(l, idx[m]), (r, idx[~m])]
        return out
