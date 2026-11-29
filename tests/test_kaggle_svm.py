"""Sanity tests for the round 5 Kaggle models: SMO SVM / SVR, NCA, KNN, regression tree, rounded-mean prediction."""
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC as SkSVC
from sklearn.svm import SVR as SkSVR
from sklearn.tree import DecisionTreeRegressor

from src.kaggle.knn import KNN, RegressionTree
from src.kaggle.models import rounded_mean
from src.kaggle.svm import SVC, SVR, kernel, learn_nca_diag


def _cls(n=400, seed=0):
    return make_classification(n, 8, random_state=seed, flip_y=0.05)


def test_smo_matches_libsvm_decision_values():
    X, y = _cls()
    for blocks, kw in [([{"kind": "rbf", "gamma": 0.1}], dict(kernel="rbf", gamma=0.1)),
                       ([{"kind": "linear"}], dict(kernel="linear"))]:
        ours = SVC(C=2.0, blocks=blocks).fit(X, y).decision_function(X)
        ref = SkSVC(C=2.0, **kw).fit(X, y).decision_function(X)
        assert np.abs(ours - ref).max() < 0.02


def test_combined_kernel_equals_precomputed_libsvm():
    X, y = _cls()
    blocks = [{"kind": "linear", "cols": np.arange(4)}, {"kind": "rbf", "gamma": 0.2, "weight": 3.0, "cols": np.arange(4, 8)}]
    m = SVC(C=1.0, blocks=blocks).fit(X, y)
    K = kernel(X, X, m.blocks_)
    ref = SkSVC(C=1.0, kernel="precomputed").fit(K, y).decision_function(K)
    assert np.abs(m.decision_function(X) - ref).max() < 0.02


def test_platt_probabilities_keep_the_ranking():
    X, y = _cls()
    m = SVC(C=1.0, blocks=[{"kind": "rbf", "gamma": 0.1}]).fit(X[:300], y[:300])
    d, p = m.decision_function(X[300:]), m.predict_proba(X[300:])[:, 1]
    assert m.A_ < 0 and np.all((p >= 0) & (p <= 1))
    assert np.all(np.diff(p[np.argsort(d)]) >= -1e-12)


def test_svr_matches_libsvm():
    X, y = make_regression(300, 5, noise=3, random_state=0)
    ours = SVR(C=10.0, epsilon=2.0, blocks=[{"kind": "rbf", "gamma": 0.05}]).fit(X, y).predict(X)
    ref = SkSVR(C=10.0, epsilon=2.0, gamma=0.05).fit(X, y).predict(X)
    assert np.abs(ours - ref).max() < 0.05


def test_nca_learns_the_informative_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = (X[:, 2] > 0).astype(int)
    theta, acc = learn_nca_diag(X, y, np.full(5, 0.2), n_iter=60)
    assert np.argmax(theta) == 2 and acc > 0.85


def test_knn_and_tree_match_sklearn():
    X, y = _cls(500)
    ours = KNN(k=7).fit(X[:400], y[:400]).predict_proba(X[400:])[:, 1]
    ref = KNeighborsClassifier(7, weights="distance").fit(X[:400], y[:400]).predict_proba(X[400:])[:, 1]
    assert np.allclose(ours, ref)
    Xr, yr = make_regression(500, 5, noise=3, random_state=1)
    t = RegressionTree(max_depth=5, min_samples_leaf=10).fit(Xr[:400], yr[:400]).predict(Xr[400:])
    r = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=0).fit(Xr[:400], yr[:400]).predict(Xr[400:])
    assert np.allclose(t, r)


def test_rounded_mean():
    f = np.array([64.0, 64.5, 64.9, 70.2])
    assert np.allclose(rounded_mean(f, 0.01), [64, 64.5, 65, 70], atol=1e-6)  # small sigma -> nearest integer
    assert np.allclose(rounded_mean(f, 5.0), f, atol=1e-3)  # large sigma -> identity
    per_row = rounded_mean(f, np.array([0.2, 0.2, 0.3, 0.3]))
    assert np.isclose(per_row[2], rounded_mean(f[2:3], 0.3)[0])


def test_svm_save_load(tmp_path):
    X, y = _cls()
    m = SVC(C=1.0, blocks=[{"kind": "rbf", "gamma": 0.1}]).fit(X, y)
    m.save(tmp_path / "svm.pkl")
    assert np.array_equal(SVC.load(tmp_path / "svm.pkl").predict_proba(X), m.predict_proba(X))


def test_noise_options():
    from sklearn.metrics import roc_auc_score
    X, y = make_classification(1000, 8, random_state=0, class_sep=1.5)
    rng = np.random.default_rng(0)
    yn = y.copy()
    flip = rng.choice(700, 70, replace=False)
    yn[flip] = 1 - yn[flip]
    base = SVC(C=1.0, blocks=[{"kind": "rbf", "gamma": 0.1}]).fit(X[:700], yn[:700])
    ramp = SVC(C=1.0, blocks=[{"kind": "rbf", "gamma": 0.1}], ramp=dict(s=-0.5)).fit(X[:700], yn[:700])
    auc = lambda m: roc_auc_score(y[700:], m.decision_function(X[700:]))
    # the ramp flags the far-wrong rows and keeps a sane ranking (whether it helps is decided by CV, not here)
    assert 0 < ramp.n_ramp_ < 140 and auc(ramp) > auc(base) - 0.01
    enn = SVC(C=1.0, blocks=[{"kind": "rbf", "gamma": 0.1}], edit=dict(k=10, frac=0.8)).fit(X[:700], yn[:700])
    assert 0 < enn.n_removed_ < 140
    l2 = SVC(C=1.0, blocks=[{"kind": "rbf", "gamma": 0.1}], loss="l2").fit(X[:700], yn[:700])
    assert auc(l2) > 0.95
