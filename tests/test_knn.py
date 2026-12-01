import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier

from src.models.knn import KNNScratch


def _toy():
    X, y = make_classification(n_samples=300, n_features=5, n_informative=3, n_classes=3, n_clusters_per_class=1,
                               random_state=0)
    return X[:200], X[200:], y[:200], y[200:]


@pytest.mark.parametrize("metric,p", [("euclidean", 2), ("manhattan", 1), ("minkowski", 3)])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_matches_sklearn(metric, p, weights):
    Xtr, Xte, ytr, _ = _toy()
    ours = KNNScratch(k=7, metric=metric, p=p, weights=weights).fit(Xtr, ytr)
    sk = KNeighborsClassifier(n_neighbors=7, metric="minkowski", p=p, weights=weights, algorithm="brute").fit(Xtr, ytr)
    np.testing.assert_array_equal(ours.predict(Xte), sk.predict(Xte))
    np.testing.assert_allclose(ours.predict_proba(Xte), sk.predict_proba(Xte), atol=1e-12)


def test_categorical_overlap_distance():
    X = np.array([[0.0, 1], [0.0, 2], [3.0, 1]])
    m = KNNScratch(k=1, categorical_features=[1]).fit(X, [0, 1, 0])
    # query (0, 2): row 0 differs only in the category (distance 1), row 1 matches exactly, row 2 is sqrt(9 + 1)
    np.testing.assert_allclose(m.distances([[0.0, 2]])[0], [1.0, 0.0, np.sqrt(10)])
    assert m.predict([[0.0, 2]])[0] == 1


def test_exact_match_takes_all_weight_and_ties_are_stable():
    X = np.array([[0.0], [1.0], [-1.0]])
    m = KNNScratch(k=3, weights="distance").fit(X, ["a", "b", "b"])
    np.testing.assert_array_equal(m.predict_proba([[0.0]]), [[1.0, 0.0]])
    tie = KNNScratch(k=2).fit(np.array([[1.0], [-1.0]]), ["b", "a"])
    assert tie.predict([[0.0]])[0] == "a"  # 1-1 vote goes to the first class in classes_


def test_save_load_round_trip(tmp_path):
    Xtr, Xte, ytr, _ = _toy()
    m = KNNScratch(k=5, weights="distance").fit(Xtr, ytr)
    m.save(tmp_path / "knn.pkl")
    np.testing.assert_array_equal(KNNScratch.load(tmp_path / "knn.pkl").predict_proba(Xte), m.predict_proba(Xte))
