"""k-nearest neighbours classifier from scratch (NumPy only), the course version of KN-01.

Lecture [4] and Cunningham and Delany [21]: a query takes the class of its k nearest training rows.
  - Distance: Minkowski d(a, b) = (sum_d |a_d - b_d|^p)^(1/p); p = 2 is Euclidean, p = 1 is Manhattan.
    Numeric features should be scaled first, so no feature dominates the distance.
    A categorical (symbolic) feature adds 0 when the values match and 1 when they differ (the overlap metric
    in [21], section 2.1), inside the same sum.
  - Voting: 'uniform' is the majority vote of the k neighbours. 'distance' weights each vote by 1 / d [21],
    section 2.2; a neighbour at distance 0 takes all the weight, as in scikit-learn.
  - predict_proba is the (weighted) vote share per class, columns in the order of classes_.
  - Ties: neighbours at equal distance are ordered by training-row index, and a tied vote goes to the class
    that comes first in classes_, so every run gives the same answer.
k and the distance are chosen on validation data, never on test data [4].
"""
import numpy as np

from src.models.base import SaveLoadMixin


class KNNScratch(SaveLoadMixin):
    def __init__(self, k=5, metric="euclidean", p=2, weights="uniform", categorical_features=None,
                 random_state=42):
        self.k, self.metric, self.p, self.weights = k, metric, p, weights
        self.categorical_features, self.random_state = categorical_features, random_state

    def _p(self):
        return {"euclidean": 2, "manhattan": 1}.get(self.metric, self.p)

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        if self.k > len(X):
            raise ValueError(f"k={self.k} is larger than the {len(X)} training rows")
        self.classes_, self.y_idx_ = np.unique(y, return_inverse=True)
        self.X_ = X
        cat = np.zeros(X.shape[1], bool)
        if self.categorical_features:
            cat[list(self.categorical_features)] = True
        self.cat_ = cat
        return self

    def distances(self, X):
        """Distance from every query row to every training row, shape (n_queries, n_train)."""
        X = np.asarray(X, float)
        p = self._p()
        num, cat = ~self.cat_, self.cat_
        A, B = X[:, num], self.X_[:, num]
        if p == 2:
            # (a - b)^2 = a^2 + b^2 - 2ab avoids the (n_queries, n_train, n_features) array
            S = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T, 0.0)
        else:
            S = np.zeros((len(X), len(self.X_)))
            for d in range(A.shape[1]):
                S += np.abs(A[:, d:d + 1] - B[None, :, d]) ** p
        for d in np.flatnonzero(cat):
            S += (X[:, d:d + 1] != self.X_[None, :, d])  # 0/1 overlap distance, |0 or 1|^p = 0 or 1
        return S ** (1.0 / p)

    def kneighbors(self, X):
        """Distances and training indexes of the k nearest rows, nearest first."""
        D_out, I_out = [], []
        X = np.asarray(X, float)
        for s in range(0, len(X), 512):  # chunks keep the distance matrix small
            D = self.distances(X[s:s + 512])
            # stable sort: equal distances keep training-row order
            I = np.argsort(D, axis=1, kind="stable")[:, :self.k]
            D_out.append(np.take_along_axis(D, I, 1))
            I_out.append(I)
        return np.vstack(D_out), np.vstack(I_out)

    def predict_proba(self, X):
        D, I = self.kneighbors(X)
        if self.weights == "distance":
            with np.errstate(divide="ignore"):
                W = 1.0 / D
            zero = D == 0
            rows = zero.any(1)
            W[rows] = zero[rows].astype(float)  # an exact match takes all the weight
        else:
            W = np.ones_like(D)
        votes = np.zeros((len(D), len(self.classes_)))
        for c in range(len(self.classes_)):
            votes[:, c] = (W * (self.y_idx_[I] == c)).sum(1)
        return votes / votes.sum(1, keepdims=True)

    def predict(self, X):
        # argmax returns the first maximum, so a tied vote goes to the first class in classes_
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
