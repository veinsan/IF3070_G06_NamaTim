import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from src.kaggle.models import LogisticRegressionGD
from src.models.logistic_regression import LogisticRegressionScratch


def _toy(seed=0):
    X, y = make_classification(
        n_samples=500,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        class_sep=1.2,
        random_state=seed,
    )
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X[:360])
    Xte = scaler.transform(X[360:])
    return Xtr, Xte, y[:360], y[360:]


@pytest.mark.parametrize("optimizer", ["sga", "gd", "nesterov", "adam"])
def test_accuracy_matches_sklearn_and_loss_decreases(optimizer):
    # L-01: accuracy within 2 percentage points of scikit-learn LogisticRegression, loss decreases
    Xtr, Xte, ytr, yte = _toy()
    n = len(ytr)
    alpha = 1e-3
    m = LogisticRegressionScratch(
        penalty="l2",
        alpha=alpha,
        optimizer=optimizer,
        n_iter=600 if optimizer == "sga" else 3000,
        random_state=42,
    ).fit(Xtr, ytr)
    sk = LogisticRegression(C=1.0 / (n * alpha), max_iter=5000).fit(Xtr, ytr)
    acc_ours = accuracy_score(yte, m.predict(Xte))
    acc_sk = accuracy_score(yte, sk.predict(Xte))
    assert abs(acc_ours - acc_sk) <= 0.02
    assert m.history_[-1] < m.history_[0]


def test_sga_is_reproducible_and_uses_half_threshold():
    # L-01: lecture [16] stochastic gradient ascent is reproducible with a fixed seed and predicts 1 when p >= 0.5
    Xtr, Xte, ytr, _ = _toy()
    a = LogisticRegressionScratch(optimizer="sga", n_iter=30, random_state=7).fit(Xtr, ytr)
    b = LogisticRegressionScratch(optimizer="sga", n_iter=30, random_state=7).fit(Xtr, ytr)
    np.testing.assert_array_equal(a.coef_, b.coef_)
    assert a.intercept_ == b.intercept_
    proba = a.predict_proba(Xte)
    assert proba.shape == (len(Xte), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(a.predict(Xte), (proba[:, 1] >= 0.5).astype(int))


def test_batch_gd_loss_never_increases():
    Xtr, _, ytr, _ = _toy()
    h = np.array(LogisticRegressionScratch(optimizer="gd", n_iter=400, tol=0.0).fit(Xtr, ytr).history_)
    assert np.all(np.diff(h) <= 1e-9)


@pytest.mark.parametrize("penalty", ["l1", "l2", "elasticnet"])
def test_larger_alpha_shrinks_weights(penalty):
    # L-02: larger alpha shrinks the weight norm for all three penalties
    Xtr, _, ytr, _ = _toy()
    norms = [
        np.linalg.norm(
            LogisticRegressionScratch(penalty=penalty, alpha=a, l1_ratio=0.5, optimizer="nesterov").fit(Xtr, ytr).coef_
        )
        for a in (0.0, 0.01, 0.05, 0.2)
    ]
    assert all(n2 < n1 for n1, n2 in zip(norms, norms[1:]))


@pytest.mark.parametrize("penalty", ["l1", "elasticnet"])
def test_l1_and_elasticnet_drive_weights_to_zero(penalty):
    # L-02: L1 and Elastic Net produce exact zeros
    Xtr, _, ytr, _ = _toy()
    plain = LogisticRegressionScratch(penalty=None, optimizer="nesterov").fit(Xtr, ytr)
    sparse = LogisticRegressionScratch(penalty=penalty, alpha=0.08, l1_ratio=0.6, optimizer="nesterov").fit(Xtr, ytr)
    assert np.sum(plain.coef_ == 0.0) == 0
    assert np.sum(sparse.coef_ == 0.0) >= 1


@pytest.mark.parametrize("penalty", ["l1", "l2", "elasticnet"])
def test_bias_is_not_penalized(penalty):
    # L-02: a huge penalty shrinks weights to ~0 while the bias stays at the log-odds of y
    Xtr, _, ytr, _ = _toy()
    # create an imbalanced target so the unpenalized log-odds bias is clearly non-zero
    mask = (ytr == 1) | (np.arange(len(ytr)) % 3 == 0)
    Xm, ym = Xtr[mask], ytr[mask]
    p_bar = ym.mean()
    expected_b = np.log(p_bar / (1.0 - p_bar))
    m = LogisticRegressionScratch(penalty=penalty, alpha=1e3, l1_ratio=0.5, optimizer="nesterov").fit(Xm, ym)
    assert np.max(np.abs(m.coef_)) < 1e-2
    assert m.intercept_ == pytest.approx(expected_b, abs=0.05)


def test_matches_sklearn_coefficients_l2_l1_elasticnet():
    # L-02 / L-03: alpha = 1 / (n * C) aligns our mean log-loss objective with scikit-learn
    Xtr, _, ytr, _ = _toy()
    n = len(ytr)

    m_l2 = LogisticRegressionScratch(penalty="l2", alpha=0.02, optimizer="nesterov", tol=1e-9, n_iter=10000).fit(
        Xtr, ytr
    )
    sk_l2 = LogisticRegression(penalty="l2", C=1.0 / (n * 0.02), tol=1e-9, max_iter=10000).fit(Xtr, ytr)
    np.testing.assert_allclose(m_l2.coef_, sk_l2.coef_[0], atol=1e-3)
    assert m_l2.intercept_ == pytest.approx(float(sk_l2.intercept_[0]), abs=1e-3)

    m_l1 = LogisticRegressionScratch(penalty="l1", alpha=0.02, optimizer="nesterov", tol=1e-9, n_iter=10000).fit(
        Xtr, ytr
    )
    sk_l1 = LogisticRegression(
        penalty="l1", C=1.0 / (n * 0.02), solver="saga", tol=1e-8, max_iter=20000, random_state=42
    ).fit(Xtr, ytr)
    np.testing.assert_allclose(m_l1.coef_, sk_l1.coef_[0], atol=5e-3)

    m_en = LogisticRegressionScratch(
        penalty="elasticnet", alpha=0.02, l1_ratio=0.5, optimizer="nesterov", tol=1e-9, n_iter=10000
    ).fit(Xtr, ytr)
    sk_en = LogisticRegression(
        penalty="elasticnet", C=1.0 / (n * 0.02), l1_ratio=0.5, solver="saga", tol=1e-8, max_iter=20000, random_state=42
    ).fit(Xtr, ytr)
    np.testing.assert_allclose(m_en.coef_, sk_en.coef_[0], atol=5e-3)


@pytest.mark.parametrize("penalty,alpha", [(None, 0.0), ("l2", 3e-3), ("l1", 3e-4), ("elasticnet", 3e-3)])
def test_nesterov_reproduces_kaggle_logreg(penalty, alpha):
    # Port preserves the exact Kaggle LogisticRegressionGD behavior
    Xtr, _, ytr, _ = _toy()
    ours = LogisticRegressionScratch(penalty=penalty, alpha=alpha, l1_ratio=0.05, optimizer="nesterov").fit(Xtr, ytr)
    kaggle = LogisticRegressionGD(penalty=penalty, alpha=alpha, l1_ratio=0.05, optimizer="nesterov").fit(Xtr, ytr)
    np.testing.assert_allclose(ours.coef_, kaggle.coef_, atol=1e-12)
    assert ours.intercept_ == pytest.approx(kaggle.intercept_, abs=1e-12)


@pytest.mark.parametrize("penalty", [None, "l2", "l1", "elasticnet"])
def test_adam_bonus_optimizer_no_worse_than_plain_gd(penalty):
    # L-05: Adam reaches a loss no worse than plain GD within the same iteration budget
    Xtr, _, ytr, _ = _toy()
    alpha = 0.0 if penalty is None else 0.01
    gd = LogisticRegressionScratch(penalty=penalty, alpha=alpha, optimizer="gd", n_iter=200, tol=0.0).fit(Xtr, ytr)
    adam = LogisticRegressionScratch(penalty=penalty, alpha=alpha, optimizer="adam", n_iter=200, tol=0.0).fit(
        Xtr, ytr
    )
    assert adam.history_[-1] <= gd.history_[-1] + 1e-4


def test_save_load_round_trip(tmp_path):
    # L-03: saved and loaded model produces identical predictions and probabilities
    Xtr, Xte, ytr, _ = _toy()
    m = LogisticRegressionScratch(penalty="elasticnet", alpha=0.01, l1_ratio=0.3, optimizer="adam", n_iter=300).fit(
        Xtr, ytr
    )
    out = tmp_path / "logreg.pkl"
    m.save(out)
    restored = LogisticRegressionScratch.load(out)
    assert type(restored) is LogisticRegressionScratch
    np.testing.assert_array_equal(restored.predict(Xte), m.predict(Xte))
    np.testing.assert_array_equal(restored.predict_proba(Xte), m.predict_proba(Xte))


def test_invalid_arguments():
    with pytest.raises(ValueError):
        LogisticRegressionScratch(penalty="ridge")
    with pytest.raises(ValueError):
        LogisticRegressionScratch(optimizer="lbfgs")
    with pytest.raises(ValueError):
        LogisticRegressionScratch(alpha=-0.1)
    with pytest.raises(ValueError):
        LogisticRegressionScratch(penalty="elasticnet", l1_ratio=1.5)
