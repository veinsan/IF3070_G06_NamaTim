"""Sanity tests for WeightedNaiveBayes and the L-BFGS optimizer (B-04)."""
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from src.models.naive_bayes import NaiveBayesScratch
from src.models.weighted_naive_bayes import WeightedNaiveBayes, lbfgs_minimize


def rosenbrock(x):
    a, b = x
    f = (1 - a) ** 2 + 100 * (b - a * a) ** 2
    g = np.array([-2 * (1 - a) - 400 * a * (b - a * a), 200 * (b - a * a)])
    return f, g


def test_lbfgs_rosenbrock_beats_gradient_descent():
    x, hist, _ = lbfgs_minimize(rosenbrock, np.array([-1.2, 1.0]), max_iter=200)
    assert np.allclose(x, [1, 1], atol=1e-4)
    assert all(b <= a for a, b in zip(hist, hist[1:]))       # monotone decrease (Armijo)
    _, hist_gd, _ = lbfgs_minimize(rosenbrock, np.array([-1.2, 1.0]), max_iter=200, direction="gd")
    assert hist[-1] < hist_gd[-1]


def _dependent_data(n=3000, seed=0):
    # one informative categorical feature repeated 5 times (Naive Bayes counts it 5 times) plus 3 weak ones
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    strong = np.where(rng.random(n) < 0.75, y, 1 - y)
    weak = [np.where(rng.random(n) < 0.6, y, 1 - y) for _ in range(3)]
    return np.column_stack([strong] * 5 + weak).astype(float), y


def test_unit_weights_equal_plain_naive_bayes():
    X, y = _dependent_data()
    plain = NaiveBayesScratch(categorical_features=range(8)).fit(X, y)
    w = WeightedNaiveBayes(categorical_features=range(8), max_iter=0).fit(X, y)
    assert np.allclose(w.weights_, 1)
    assert np.allclose(w.predict_proba(X), plain.predict_proba(X))


def test_weights_correct_double_counting():
    X, y = _dependent_data()
    Xte, yte = _dependent_data(seed=1)
    plain = NaiveBayesScratch(categorical_features=range(8)).fit(X, y)
    wnb = WeightedNaiveBayes(categorical_features=range(8)).fit(X, y)
    assert wnb.weights_[:5].sum() < 2.5                     # five copies share about one feature's weight
    assert log_loss(yte, wnb.predict_proba(Xte)) < log_loss(yte, plain.predict_proba(Xte)) - 0.05
    # the ranking of binary patterns barely changes, so AUC stays about the same while calibration improves
    assert roc_auc_score(yte, wnb.predict_proba(Xte)[:, 1]) >= roc_auc_score(yte, plain.predict_proba(Xte)[:, 1]) - 0.005
    gd = WeightedNaiveBayes(categorical_features=range(8), optimizer="gd", max_iter=wnb.n_iter_).fit(X, y)
    assert wnb.history_[-1] <= gd.history_[-1] + 1e-12


def test_gaussian_and_missing_values():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    X = np.column_stack([y + rng.normal(0, 1, 1000)] * 3 + [rng.normal(0, 1, 1000)])
    X[rng.random(X.shape) < 0.1] = np.nan
    m = WeightedNaiveBayes().fit(X, y)
    p = m.predict_proba(X)
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (m.weights_ > 0).all()


def test_save_and_load(tmp_path):
    X, y = _dependent_data()
    m = WeightedNaiveBayes(categorical_features=range(8)).fit(X, y)
    m.save(tmp_path / "wnb.pkl")
    r = WeightedNaiveBayes.load(tmp_path / "wnb.pkl")
    assert np.array_equal(r.predict_proba(X), m.predict_proba(X))
