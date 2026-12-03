"""From-scratch KNN (classification and regression) and a CART regression tree for the Kaggle tasks (NumPy only).

KNN follows lectures [4], [21]: Minkowski distance (p = 1 Manhattan, p = 2 Euclidean) or cosine distance
(p = 'cos', Cunningham and Delany [21], section 3) on scaled numeric features, majority, distance-weighted, or
similarity-weighted voting, predict_proba = (weighted) vote share. Similarity votes (weights='sim') weigh each of the k
neighbours by s^power, s = 1 / (1 + d) for Minkowski and s = max(cos, 0) for cosine: a large power keeps the vote
on the closest rows while k stays large (distance-weighted kNN, Dudani 1976, cited in [21]). Learned feature weights
scale each column before the distance (feature weighting, Cunningham and Delany [21]):
  - 'nca': diagonal Neighbourhood Components Analysis on the training rows (learn_nca_diag, Goldberger et al. 2004),
    theta ** nca_power
  - 'corr': |Pearson correlation| of each column with the target on the training rows (a filter weight)
Ties are broken by training-row order (stable sort), so every run gives the same neighbours.

RegressionTree is CART for regression [23], [24]: binary splits on a threshold between sorted neighbouring values,
chosen by the largest reduction of the squared error (variance), mean of the target in each leaf, stopping at
max_depth / min_samples_leaf (L. Breiman, J. Friedman, R. Olshen, C. Stone, "Classification and Regression Trees",
1984). Missing values must be imputed before the tree.
"""
import numpy as np

from src.kaggle.models import SaveLoadMixin


def _sqdist(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0, out=d)


def learn_nca_diag(X, y, theta0, n_sub=3000, n_iter=100, lr=0.05, seed=0, obj="acc"):
    """Per-feature scales theta (a diagonal metric d(a, b)^2 = sum_d theta_d (a_d - b_d)^2) by diagonal
    Neighbourhood Components Analysis: maximize the expected leave-one-out accuracy of a soft nearest-neighbour rule,
    f = sum_i sum_{j: y_j = y_i} p_ij, p_ij = exp(-d_ij^2) / sum_{k != i} exp(-d_ik^2)
    (J. Goldberger, S. Roweis, G. Hinton, R. Salakhutdinov, "Neighbourhood Components Analysis", NIPS 2004).
    Learned weights for the distance of a kNN rule follow the feature-weighting idea in Cunningham and Delany [21].
    Gradient ascent on log theta with Adam (Kingma and Ba, ICLR 2015) on a random subsample of the training rows.
    Returns (theta, LOO accuracy)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sub, len(X)), replace=False)
    Xs, ys = X[idx], np.asarray(y)[idx]
    same = (ys[:, None] == ys[None, :]).astype(float)
    np.fill_diagonal(same, 0.0)
    X2 = Xs * Xs
    lt = np.log(np.asarray(theta0, float))
    mom, var = np.zeros_like(lt), np.zeros_like(lt)
    best = (-np.inf, lt.copy())
    for t in range(1, n_iter + 1):
        th = np.exp(lt)
        D = _sqdist(Xs * np.sqrt(th), Xs * np.sqrt(th))
        np.fill_diagonal(D, np.inf)
        D -= D.min(1, keepdims=True)  # stable softmax per row
        P = np.exp(-D)
        P /= P.sum(1, keepdims=True)
        pi = (P * same).sum(1)
        f = pi.mean() if obj == "acc" else np.log(np.maximum(pi, 1e-12)).mean()
        if f > best[0]:
            best = (f, lt.copy())
        # df/dtheta_d = sum_ik M_ik (x_id - x_kd)^2 with M_ik = p_ik (p_i - [y_k = y_i]) (Goldberger et al., eq. 5);
        # for the log-likelihood objective sum_i log p_i (their eq. 6) the weight of row i is divided by p_i
        M = P * (pi[:, None] - same) if obj == "acc" else P * (1.0 - same / np.maximum(pi, 1e-12)[:, None])
        g = (M.sum(1) @ X2 + M.sum(0) @ X2 - 2.0 * np.einsum("id,id->d", Xs, M @ Xs)) / len(idx)
        g = g * th
        mom = 0.9 * mom + 0.1 * g
        var = 0.999 * var + 0.001 * g * g
        lt = lt + lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(var / (1 - 0.999 ** t)) + 1e-12)
    return np.exp(best[1]), best[0]


class KNN(SaveLoadMixin):
    def __init__(self, k=15, p=2, weights="distance", learn=None, task="cls", nca_kw=None, power=1.0, nca_power=1.0):
        self.k, self.p, self.weights, self.learn, self.task, self.nca_kw = k, p, weights, learn, task, nca_kw or {}
        self.power, self.nca_power = power, nca_power

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.y_ = np.asarray(y, float)
        d = X.shape[1]
        if self.learn == "nca":
            th, _ = learn_nca_diag(X, y, np.full(d, 1.0 / d), **self.nca_kw)
            th = th ** self.nca_power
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
        if self.p == "cos":
            A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
            Xn = self.X_ / (np.linalg.norm(self.X_, axis=1, keepdims=True) + 1e-12)
        step = 512 if self.p in (2, "cos") else 16  # the Minkowski broadcast holds step x n x d floats
        for s in range(0, len(A), step):
            a = A[s:s + step]
            if self.p == "cos":
                D = 1.0 - a @ Xn.T  # cosine distance, 1 - cos
            elif self.p == 2:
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
        if self.weights == "sim":
            s = np.maximum(1.0 - D, 0.0) if self.p == "cos" else 1.0 / (1.0 + D)
            w = s ** self.power + 1e-300  # the tiny floor keeps a row whose k similarities all underflow defined
        else:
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
