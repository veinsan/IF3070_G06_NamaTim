import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from src.kaggle.models import LinearRegressionGD
from src.models.linear_regression import LinearRegressionScratch


def _toy(seed=0):
    X, y = make_regression(n_samples=400, n_features=8, n_informative=5, noise=10.0, bias=50.0, random_state=seed)
    X = StandardScaler().fit_transform(X)
    return X[:300], X[300:], y[:300], y[300:]


@pytest.mark.parametrize("batch_size", [None, 32])
def test_r2_matches_sklearn_and_loss_decreases(batch_size):
    # G-01: R^2 within 0.01 of LinearRegression, loss goes down
    Xtr, Xte, ytr, yte = _toy()
    m = LinearRegressionScratch(batch_size=batch_size, n_iter=5000 if batch_size is None else 200).fit(Xtr, ytr)
    sk = LinearRegression().fit(Xtr, ytr)
    assert abs(r2_score(yte, m.predict(Xte)) - r2_score(yte, sk.predict(Xte))) < 0.01
    assert m.history_[-1] < m.history_[0]


def test_batch_gd_loss_never_increases():
    # with step 1/L every batch step lowers the loss (or keeps it)
    Xtr, _, ytr, _ = _toy()
    h = np.array(LinearRegressionScratch(n_iter=500, tol=0).fit(Xtr, ytr).history_)
    assert np.all(np.diff(h) <= 1e-9)


def test_mini_batch_is_reproducible():
    Xtr, _, ytr, _ = _toy()
    a = LinearRegressionScratch(batch_size=16, n_iter=20, random_state=3).fit(Xtr, ytr)
    b = LinearRegressionScratch(batch_size=16, n_iter=20, random_state=3).fit(Xtr, ytr)
    np.testing.assert_array_equal(a.coef_, b.coef_)


@pytest.mark.parametrize("penalty", ["l1", "l2"])
def test_larger_alpha_shrinks_weights(penalty):
    # G-02
    Xtr, _, ytr, _ = _toy()
    norms = [np.linalg.norm(LinearRegressionScratch(penalty=penalty, alpha=a).fit(Xtr, ytr).coef_)
             for a in (0.0, 0.1, 1.0, 10.0)]
    assert all(n2 < n1 for n1, n2 in zip(norms, norms[1:]))


def test_l1_sets_weights_to_zero():
    Xtr, _, ytr, _ = _toy()
    plain = LinearRegressionScratch().fit(Xtr, ytr)
    lasso = LinearRegressionScratch(penalty="l1", alpha=5.0).fit(Xtr, ytr)
    assert np.sum(plain.coef_ == 0) == 0
    assert np.sum(lasso.coef_ == 0) >= 1


@pytest.mark.parametrize("penalty", ["l1", "l2"])
def test_bias_not_penalized(penalty):
    # a huge penalty pushes every weight to 0, but the bias still fits the mean of y
    Xtr, _, ytr, _ = _toy()
    m = LinearRegressionScratch(penalty=penalty, alpha=1e4).fit(Xtr, ytr)
    assert np.abs(m.coef_).max() < 0.1
    assert m.intercept_ == pytest.approx(ytr.mean(), abs=0.1)


def test_matches_ridge_and_lasso():
    # our L2 loss equals Ridge(alpha = n * alpha), our L1 loss equals Lasso(alpha)
    Xtr, _, ytr, _ = _toy()
    n = len(ytr)
    ridge = LinearRegressionScratch(penalty="l2", alpha=0.1, optimizer="nesterov", tol=1e-10).fit(Xtr, ytr)
    np.testing.assert_allclose(ridge.coef_, Ridge(alpha=n * 0.1).fit(Xtr, ytr).coef_, atol=1e-6)
    lasso = LinearRegressionScratch(penalty="l1", alpha=2.0, optimizer="nesterov", tol=1e-10).fit(Xtr, ytr)
    sk = Lasso(alpha=2.0, tol=1e-10, max_iter=100000).fit(Xtr, ytr)
    np.testing.assert_allclose(lasso.coef_, sk.coef_, atol=1e-6)
    assert lasso.intercept_ == pytest.approx(sk.intercept_, abs=1e-6)


@pytest.mark.parametrize("penalty,alpha", [(None, 0.0), ("l2", 0.1)])
def test_normal_equation_matches_gd(penalty, alpha):
    # G-03: coefficients within 0.01
    Xtr, _, ytr, _ = _toy()
    gd = LinearRegressionScratch(penalty=penalty, alpha=alpha).fit(Xtr, ytr)
    ne = LinearRegressionScratch(penalty=penalty, alpha=alpha, solver="normal").fit(Xtr, ytr)
    np.testing.assert_allclose(gd.coef_, ne.coef_, atol=0.01)
    assert gd.intercept_ == pytest.approx(ne.intercept_, abs=0.01)


def test_normal_equation_rejects_l1():
    Xtr, _, ytr, _ = _toy()
    with pytest.raises(ValueError):
        LinearRegressionScratch(penalty="l1", alpha=1.0, solver="normal").fit(Xtr, ytr)


def test_bad_arguments():
    with pytest.raises(ValueError):
        LinearRegressionScratch(penalty="elasticnet")
    with pytest.raises(ValueError):
        LinearRegressionScratch(optimizer="adam")


@pytest.mark.parametrize("penalty,alpha", [(None, 0.0), ("l2", 1e-3), ("l1", 0.5)])
def test_nesterov_equals_kaggle_version(penalty, alpha):
    # the port keeps the Kaggle algorithm: same weights as LinearRegressionGD
    Xtr, _, ytr, _ = _toy()
    ours = LinearRegressionScratch(penalty=penalty, alpha=alpha, optimizer="nesterov").fit(Xtr, ytr)
    kaggle = LinearRegressionGD(penalty=penalty, alpha=alpha, optimizer="nesterov").fit(Xtr, ytr)
    np.testing.assert_array_equal(ours.coef_, kaggle.coef_)
    assert ours.intercept_ == kaggle.intercept_


def test_save_load_round_trip(tmp_path):
    # G-04
    Xtr, Xte, ytr, _ = _toy()
    m = LinearRegressionScratch(penalty="l2", alpha=0.1, batch_size=32, n_iter=50).fit(Xtr, ytr)
    m.save(tmp_path / "linreg.pkl")
    restored = LinearRegressionScratch.load(tmp_path / "linreg.pkl")
    assert type(restored) is LinearRegressionScratch
    np.testing.assert_array_equal(restored.predict(Xte), m.predict(Xte))


def _correlated(seed=0):
    # strongly correlated columns make plain gradient descent slow (ill-conditioned X^T X)
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(500, 10))
    X = StandardScaler().fit_transform(Z @ (np.eye(10) + 0.9 * rng.normal(size=(10, 10))) + 3.0 * Z[:, :1])
    return X, X @ rng.normal(size=10) + 20.0 + rng.normal(size=500)


@pytest.mark.parametrize("penalty,alpha", [(None, 0.0), ("l2", 1e-3), ("l1", 0.05)])
def test_nesterov_no_worse_than_gd(penalty, alpha):
    # G-05: with the same iteration budget and step, Nesterov ends at a loss no worse than plain GD
    X, y = _correlated()
    gd = LinearRegressionScratch(penalty=penalty, alpha=alpha, n_iter=300, tol=0).fit(X, y)
    nes = LinearRegressionScratch(penalty=penalty, alpha=alpha, n_iter=300, tol=0, optimizer="nesterov").fit(X, y)
    assert nes.history_[-1] <= gd.history_[-1]


def test_nesterov_needs_fewer_iterations():
    X, y = _correlated()
    gd = LinearRegressionScratch(n_iter=200000, tol=1e-8).fit(X, y)
    nes = LinearRegressionScratch(n_iter=200000, tol=1e-8, optimizer="nesterov").fit(X, y)
    ne = LinearRegressionScratch(solver="normal").fit(X, y)
    assert nes.n_iter_ < gd.n_iter_
    np.testing.assert_allclose(nes.coef_, ne.coef_, atol=1e-4)
