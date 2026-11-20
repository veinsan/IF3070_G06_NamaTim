import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.kaggle.models import C45Tree, LinearRegressionGD, LogisticRegressionGD, NaiveBayes, SoftmaxRegressionGD


@pytest.fixture(scope="module")
def cls_data():
    X, y = make_classification(n_samples=800, n_features=8, n_informative=5, random_state=0)
    X = StandardScaler().fit_transform(X)
    return X[:600], y[:600], X[600:], y[600:]


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_regression(n_samples=500, n_features=6, noise=5.0, random_state=0)
    return StandardScaler().fit_transform(X), y + 50


def test_logreg_matches_sklearn_and_loss_decreases(cls_data):
    Xtr, ytr, Xte, yte = cls_data
    m = LogisticRegressionGD(penalty="l2", alpha=1e-3, n_iter=5000, tol=1e-9).fit(Xtr, ytr)
    sk = LogisticRegression(C=1 / (1e-3 * len(ytr)), max_iter=5000).fit(Xtr, ytr)
    assert np.allclose(m.coef_, sk.coef_[0], atol=1e-3)
    assert abs(accuracy_score(yte, m.predict(Xte)) - accuracy_score(yte, sk.predict(Xte))) <= 0.02
    assert m.history_[-1] < m.history_[0]
    assert m.predict_proba(Xte).shape == (len(Xte), 2)


def test_logreg_penalties(cls_data):
    Xtr, ytr, _, _ = cls_data
    small = LogisticRegressionGD(penalty="l2", alpha=1e-3).fit(Xtr, ytr)
    big = LogisticRegressionGD(penalty="l2", alpha=1.0).fit(Xtr, ytr)
    assert np.linalg.norm(big.coef_) < np.linalg.norm(small.coef_)
    l1 = LogisticRegressionGD(penalty="l1", alpha=0.05).fit(Xtr, ytr)
    assert np.sum(l1.coef_ == 0) > 0
    en = LogisticRegressionGD(penalty="elasticnet", alpha=0.05, l1_ratio=0.5).fit(Xtr, ytr)
    assert np.isfinite(en.coef_).all()
    # bias is not penalized: a huge alpha zeroes the weights but keeps the class log-odds
    huge = LogisticRegressionGD(penalty="l1", alpha=100.0).fit(Xtr, ytr)
    assert np.allclose(huge.coef_, 0) and abs(huge.intercept_ - np.log(ytr.mean() / (1 - ytr.mean()))) < 1e-6


def test_logreg_per_column_l1_ratio(cls_data):
    Xtr, ytr, _, _ = cls_data
    kw = dict(penalty="elasticnet", alpha=0.05, n_iter=3000)
    same = LogisticRegressionGD(l1_ratio=np.full(Xtr.shape[1], 0.5), **kw).fit(Xtr, ytr)
    assert np.allclose(same.coef_, LogisticRegressionGD(l1_ratio=0.5, **kw).fit(Xtr, ytr).coef_)
    # L1 only on the last four columns: zeros appear there, the first four stay dense (pure L2)
    r = np.r_[np.zeros(4), np.ones(4)]
    m = LogisticRegressionGD(l1_ratio=r, **kw).fit(Xtr, ytr)
    assert np.all(m.coef_[:4] != 0) and np.any(m.coef_[4:] == 0)


def test_logreg_minibatch_and_plain_gd(cls_data):
    Xtr, ytr, Xte, yte = cls_data
    full = LogisticRegressionGD(penalty="l2", alpha=1e-3).fit(Xtr, ytr)
    mb = LogisticRegressionGD(penalty="l2", alpha=1e-3, batch_size=64, n_iter=50, lr=0.1, random_state=1).fit(Xtr, ytr)
    gd = LogisticRegressionGD(penalty="l2", alpha=1e-3, optimizer="gd", n_iter=5000).fit(Xtr, ytr)
    a = roc_auc_score(yte, full.predict_proba(Xte)[:, 1])
    assert abs(roc_auc_score(yte, mb.predict_proba(Xte)[:, 1]) - a) < 0.01
    assert abs(roc_auc_score(yte, gd.predict_proba(Xte)[:, 1]) - a) < 0.01


def test_linreg_gd_matches_sklearn(reg_data):
    X, y = reg_data
    gd = LinearRegressionGD().fit(X, y)
    ne = LinearRegressionGD(solver="normal").fit(X, y)
    sk = LinearRegression().fit(X, y)
    assert abs(r2_score(y, gd.predict(X)) - r2_score(y, sk.predict(X))) < 0.01
    assert np.allclose(gd.coef_, ne.coef_, atol=0.01)
    assert gd.history_[-1] < gd.history_[0]


def test_linreg_penalties_match_sklearn(reg_data):
    X, y = reg_data
    n = len(y)
    ridge = LinearRegressionGD(penalty="l2", alpha=0.5).fit(X, y)
    # our loss is MSE/2 + alpha/2 ||w||^2, sklearn Ridge is ||r||^2 + a ||w||^2, so a = n * alpha
    assert np.allclose(ridge.coef_, Ridge(alpha=n * 0.5).fit(X, y).coef_, atol=1e-3)
    lasso = LinearRegressionGD(penalty="l1", alpha=2.0).fit(X, y)
    assert np.allclose(lasso.coef_, Lasso(alpha=2.0).fit(X, y).coef_, atol=1e-3)
    assert np.linalg.norm(ridge.coef_) < np.linalg.norm(LinearRegressionGD().fit(X, y).coef_)
    big = LinearRegressionGD(penalty="l1", alpha=1e4).fit(X, y)
    assert np.allclose(big.coef_, 0) and abs(big.intercept_ - y.mean()) < 1e-6


def test_naive_bayes_matches_gaussiannb(cls_data):
    Xtr, ytr, Xte, _ = cls_data
    ours = NaiveBayes().fit(Xtr, ytr).predict(Xte)
    assert np.mean(ours == GaussianNB().fit(Xtr, ytr).predict(Xte)) >= 0.99


def test_naive_bayes_categorical_unseen_and_nan():
    X = np.array([[0, 1.0], [1, 2.0], [0, 1.5], [1, 3.0], [2, 2.5], [2, 0.5]])
    y = np.array([0, 1, 0, 1, 1, 0])
    m = NaiveBayes(categorical_features=[0]).fit(X, y)
    p = m.predict_proba(np.array([[7, 1.0], [np.nan, np.nan]]))
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (p > 0).all()


def test_c45_close_to_sklearn_and_handles_nan(cls_data):
    Xtr, ytr, Xte, yte = cls_data
    ours = C45Tree(pruning=True).fit(Xtr, ytr)
    sk = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(Xtr, ytr)
    assert accuracy_score(yte, ours.predict(Xte)) >= accuracy_score(yte, sk.predict(Xte)) - 0.05
    rng = np.random.default_rng(0)
    Xn = Xtr.copy()
    Xn[rng.random(Xn.shape) < 0.1] = np.nan
    Xt = Xte.copy()
    Xt[rng.random(Xt.shape) < 0.1] = np.nan
    m = C45Tree().fit(Xn, ytr)
    p = m.predict_proba(Xt)
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
    assert roc_auc_score(yte, p[:, 1]) > 0.8


def test_c45_pruning_shrinks_tree():
    # noisy labels, so the unpruned tree overfits and pruning has something to remove
    X, y = make_classification(n_samples=800, n_features=8, n_informative=5, flip_y=0.2, random_state=0)
    Xtr, ytr, Xte, yte = X[:600], y[:600], X[600:], y[600:]
    full = C45Tree(pruning=False, min_samples_leaf=1, min_samples_split=2).fit(Xtr, ytr)
    pruned = C45Tree(pruning=True, min_samples_leaf=1, min_samples_split=2).fit(Xtr, ytr)
    assert pruned.n_nodes() < full.n_nodes()
    assert accuracy_score(yte, pruned.predict(Xte)) >= accuracy_score(yte, full.predict(Xte)) - 0.01


def test_c45_categorical_and_unseen():
    X = np.array([[0, 1.0], [0, 2.0], [1, 1.5], [1, 3.0], [2, 2.5], [2, 0.5], [0, 1.1], [1, 2.9]] * 3)
    y = np.array([0, 0, 1, 1, 0, 0, 0, 1] * 3)
    m = C45Tree(categorical_features=[0], pruning=False, min_samples_leaf=1).fit(X, y)
    p = m.predict_proba(np.array([[9, 1.0], [np.nan, 2.0]]))
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)


@pytest.mark.parametrize("make", [
    lambda: LogisticRegressionGD(penalty="elasticnet", alpha=0.01),
    lambda: NaiveBayes(),
    lambda: C45Tree(),
])
def test_save_load_classifiers(tmp_path, cls_data, make):
    Xtr, ytr, Xte, _ = cls_data
    m = make().fit(Xtr, ytr)
    path = tmp_path / "m.pkl"
    m.save(path)
    assert np.allclose(type(m).load(path).predict_proba(Xte), m.predict_proba(Xte))


def test_save_load_linreg(tmp_path, reg_data):
    X, y = reg_data
    m = LinearRegressionGD(penalty="l2", alpha=0.1).fit(X, y)
    m.save(tmp_path / "lr.pkl")
    assert np.allclose(LinearRegressionGD.load(tmp_path / "lr.pkl").predict(X), m.predict(X))


def test_softmax_matches_sklearn_multinomial(tmp_path):
    X, y = make_classification(n_samples=600, n_features=6, n_informative=4, n_classes=3, random_state=0)
    X = StandardScaler().fit_transform(X)
    m = SoftmaxRegressionGD(alpha=1 / (1.0 * len(y)), n_iter=20000, tol=1e-9).fit(X, y)
    sk = LogisticRegression(C=1.0, max_iter=20000, tol=1e-10).fit(X, y)
    assert np.abs(m.predict_proba(X) - sk.predict_proba(X)).max() < 1e-4
    assert np.allclose(m.predict_proba(X).sum(1), 1.0)
    m.save(tmp_path / "sm.pkl")
    assert np.allclose(SoftmaxRegressionGD.load(tmp_path / "sm.pkl").predict_proba(X), m.predict_proba(X))
