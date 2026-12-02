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


def test_lecture_exercise():
    # lecture [4], slide 10: (hobi, umur, pendidikan) -> kelas, query (olahraga, dewasa, s1), symbolic distance
    rows = """game remaja sma 1; game dewasa s1 2; game dewasa diploma 3; baca dewasa s1 3;
              olahraga dewasa-muda s1 2; olahraga dewasa-muda diploma 3; game dewasa-muda sma 1;
              olahraga dewasa-muda sma 1; baca dewasa-muda sma 1; game dewasa-muda s1 3; baca remaja diploma 1;
              game remaja diploma 2; game dewasa sma 3"""
    data = [r.split() for r in rows.split(";")]
    codes = [{v: i for i, v in enumerate(sorted({r[j] for r in data} | {q}))}
             for j, q in enumerate(["olahraga", "dewasa", "s1"])]
    X = np.array([[codes[j][r[j]] for j in range(3)] for r in data], float)
    y = np.array([int(r[3]) for r in data])
    q = [[codes[0]["olahraga"], codes[1]["dewasa"], codes[2]["s1"]]]
    m = KNNScratch(k=5, metric="manhattan", categorical_features=[0, 1, 2]).fit(X, y)
    np.testing.assert_array_equal(m.distances(q)[0], [3, 1, 2, 1, 1, 2, 3, 2, 3, 2, 3, 3, 2])  # slide's column
    # k = 5: ids 2, 4, 5 at distance 1 (classes 2, 3, 2), then ids 3, 6 at distance 2 by index (classes 3, 3)
    np.testing.assert_array_equal(m.kneighbors(q)[1][0], [1, 3, 4, 2, 5])
    assert m.predict(q)[0] == 3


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
