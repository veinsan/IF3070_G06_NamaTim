"""Sanity tests for NaiveBayesScratch (B-01, B-02)."""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.naive_bayes import CategoricalNB, GaussianNB

from src.models.naive_bayes import NaiveBayesScratch

# Play Tennis, lecture [5] (Mitchell, Machine Learning, table 3.2): Outlook, Temperature, Humidity, Wind
PLAY_TENNIS = [
    ("Sunny", "Hot", "High", "Weak", "No"), ("Sunny", "Hot", "High", "Strong", "No"),
    ("Overcast", "Hot", "High", "Weak", "Yes"), ("Rain", "Mild", "High", "Weak", "Yes"),
    ("Rain", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Cool", "Normal", "Strong", "No"),
    ("Overcast", "Cool", "Normal", "Strong", "Yes"), ("Sunny", "Mild", "High", "Weak", "No"),
    ("Sunny", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Mild", "Normal", "Weak", "Yes"),
    ("Sunny", "Mild", "Normal", "Strong", "Yes"), ("Overcast", "Mild", "High", "Strong", "Yes"),
    ("Overcast", "Hot", "Normal", "Weak", "Yes"), ("Rain", "Mild", "High", "Strong", "No"),
]
QUERY = np.array([["Sunny", "Cool", "High", "Strong"]], dtype=object)


@pytest.fixture
def tennis():
    data = np.array(PLAY_TENNIS, dtype=object)
    return data[:, :4], data[:, 4]


def test_lecture_play_tennis_unsmoothed(tennis):
    X, y = tennis
    m = NaiveBayesScratch(categorical_features=[0, 1, 2, 3], alpha=0).fit(X, y)
    joint = np.exp(m.joint_log_likelihood(QUERY))[0]  # columns follow classes_ = ['No', 'Yes']
    assert list(m.classes_) == ["No", "Yes"]
    assert round(joint[1], 4) == 0.0053 and round(joint[0], 4) == 0.0206
    assert m.predict(QUERY)[0] == "No"


def test_laplace_smoothing_formula(tennis):
    X, y = tennis
    m = NaiveBayesScratch(categorical_features=[0, 1, 2, 3], alpha=1).fit(X, y)
    # P(Outlook=Overcast | No) = (0 + 1) / (5 + 3): no zero probability
    i = list(m.values_[0]).index("Overcast")
    no = list(m.classes_).index("No")
    assert np.isclose(np.exp(m.feature_log_prob_[0][no, i]), 1 / 8)
    # each smoothed distribution still sums to 1
    for j in range(4):
        assert np.allclose(np.exp(m.feature_log_prob_[j]).sum(axis=1), 1)


def test_unseen_category_and_missing_values(tennis):
    X, y = tennis
    m = NaiveBayesScratch(categorical_features=[0, 1, 2, 3]).fit(X, y)
    p = m.predict_proba(np.array([["Snow", "Cool", None, np.nan], [None, None, None, None]], dtype=object))
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (p > 0).all()
    # a row with every value missing gets the prior P(v) = count(v) / N
    assert np.allclose(p[1], m.class_count_ / m.class_count_.sum())
    # with alpha = 0 an unseen category is skipped instead of making every class zero
    m0 = NaiveBayesScratch(categorical_features=[0, 1, 2, 3], alpha=0).fit(X, y)
    assert np.isfinite(m0.predict_proba(np.array([["Snow", "Cool", "High", "Strong"]], dtype=object))).all()


def test_gaussian_matches_sklearn():
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=5, random_state=0)
    Xtr, ytr, Xte = X[:700], y[:700], X[700:]
    ours = NaiveBayesScratch().fit(Xtr, ytr)
    sk = GaussianNB().fit(Xtr, ytr)
    assert np.mean(ours.predict(Xte) == sk.predict(Xte)) >= 0.99
    assert np.allclose(ours.predict_proba(Xte), sk.predict_proba(Xte), atol=1e-6)


def test_categorical_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    X = np.column_stack([np.clip(rng.integers(0, 5, 600) + y * rng.integers(0, 2, 600), 0, 4) for _ in range(6)])
    ours = NaiveBayesScratch(categorical_features=range(6), alpha=1.0).fit(X[:400], y[:400])
    sk = CategoricalNB(alpha=1.0).fit(X[:400], y[:400])
    assert np.allclose(ours.predict_proba(X[400:]), sk.predict_proba(X[400:]), atol=1e-10)


def test_mixed_features_with_nan():
    X, y = make_classification(n_samples=500, n_features=6, random_state=1)
    X[:, 0] = np.digitize(X[:, 0], [-1, 0, 1])  # a categorical column
    X[np.random.default_rng(1).random(X.shape) < 0.1] = np.nan
    p = NaiveBayesScratch(categorical_features=[0]).fit(X, y).predict_proba(X)
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)


def test_save_and_load(tmp_path, tennis):
    X, y = tennis
    m = NaiveBayesScratch(categorical_features=[0, 1, 2, 3]).fit(X, y)
    path = tmp_path / "nb.pkl"
    m.save(path)
    restored = NaiveBayesScratch.load(path)
    assert np.array_equal(restored.predict_proba(X), m.predict_proba(X))
    assert np.array_equal(restored.predict(QUERY), m.predict(QUERY))
