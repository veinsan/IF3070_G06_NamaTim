"""Sanity tests for the Kaggle KNN (NCA weights, similarity votes), the CART regression tree, and rounded_mean."""
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor

from src.kaggle.knn import KNN, RegressionTree, learn_nca_diag
from src.kaggle.models import rounded_mean


def _cls(n=500, seed=0):
    return make_classification(n, 8, random_state=seed, flip_y=0.05)


def test_nca_learns_the_informative_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = (X[:, 2] > 0).astype(int)
    theta, acc = learn_nca_diag(X, y, np.full(5, 0.2), n_iter=60)
    assert np.argmax(theta) == 2 and acc > 0.85


def test_knn_and_tree_match_sklearn():
    X, y = _cls()
    ours = KNN(k=7).fit(X[:400], y[:400]).predict_proba(X[400:])[:, 1]
    ref = KNeighborsClassifier(7, weights="distance").fit(X[:400], y[:400]).predict_proba(X[400:])[:, 1]
    assert np.allclose(ours, ref)
    Xr, yr = make_regression(500, 5, noise=3, random_state=1)
    t = RegressionTree(max_depth=5, min_samples_leaf=10).fit(Xr[:400], yr[:400]).predict(Xr[400:])
    r = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=0).fit(Xr[:400], yr[:400]).predict(Xr[400:])
    assert np.allclose(t, r)


def test_similarity_votes_match_sklearn():
    # the final model's vote: weight (1 / (1 + d))^8, Manhattan and Euclidean
    X, y = _cls()
    for p in (1, 2):
        ours = KNN(k=31, p=p, weights="sim", power=8).fit(X[:400], y[:400]).predict_proba(X[400:])[:, 1]
        ref = KNeighborsClassifier(31, p=p, weights=lambda d: (1 / (1 + d)) ** 8, algorithm="brute")
        assert np.allclose(ours, ref.fit(X[:400], y[:400]).predict_proba(X[400:])[:, 1])


def test_rounded_mean():
    f = np.array([64.0, 64.5, 64.9, 70.2])
    assert np.allclose(rounded_mean(f, 0.01), [64, 64.5, 65, 70], atol=1e-6)  # small sigma -> nearest integer
    assert np.allclose(rounded_mean(f, 5.0), f, atol=1e-3)  # large sigma -> identity
    per_row = rounded_mean(f, np.array([0.2, 0.2, 0.3, 0.3]))
    assert np.isclose(per_row[2], rounded_mean(f[2:3], 0.3)[0])
