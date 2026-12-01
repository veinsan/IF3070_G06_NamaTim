import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.models.svm import SVMScratch


def _toy(seed=0):
    X, y = make_classification(n_samples=400, n_features=6, n_informative=4, random_state=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


def test_separable_support_vectors_on_margin():
    X, y = make_blobs(n_samples=60, centers=[[-3, -3], [3, 3]], cluster_std=0.6, random_state=1)
    m = SVMScratch(C=1e3, kernel="linear", tol=1e-6).fit(X, y)
    z = np.where(y[m.support_] == m.classes_[1], 1.0, -1.0)
    margins = z * (m.support_vectors_ @ m.coef_ + m.intercept_)
    np.testing.assert_allclose(margins, 1.0, atol=1e-3)
    assert (m.predict(X) == y).all()


@pytest.mark.parametrize("kernel,kw", [("linear", {}), ("poly", dict(degree=3, coef0=1.0)), ("rbf", {})])
def test_accuracy_matches_sklearn(kernel, kw):
    Xtr, Xte, ytr, yte = _toy()
    ours = SVMScratch(C=1.0, kernel=kernel, **kw).fit(Xtr, ytr)
    sk = SVC(C=1.0, kernel=kernel, **kw).fit(Xtr, ytr)
    acc_ours, acc_sk = (ours.predict(Xte) == yte).mean(), (sk.predict(Xte) == yte).mean()
    assert abs(acc_ours - acc_sk) <= 0.02
    # same dual problem and stopping rule as LIBSVM, so the decision values agree closely too
    np.testing.assert_allclose(ours.decision_function(Xte), sk.decision_function(Xte), atol=1e-2)


def test_proba_and_labels():
    Xtr, Xte, ytr, _ = _toy()
    m = SVMScratch(kernel="rbf").fit(Xtr, np.where(ytr == 1, "phish", "legit"))
    P = m.predict_proba(Xte)
    assert P.shape == (len(Xte), 2) and np.allclose(P.sum(1), 1)
    assert set(m.predict(Xte)) <= {"legit", "phish"}


def test_save_load_round_trip(tmp_path):
    Xtr, Xte, ytr, _ = _toy()
    m = SVMScratch(kernel="rbf").fit(Xtr, ytr)
    m.save(tmp_path / "svm.pkl")
    r = SVMScratch.load(tmp_path / "svm.pkl")
    np.testing.assert_array_equal(r.predict_proba(Xte), m.predict_proba(Xte))
