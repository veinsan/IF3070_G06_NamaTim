"""Sanity tests for the Naive Bayes graph (B-03)."""
import numpy as np
import pytest

from src.models.naive_bayes import NaiveBayesScratch
from src.viz.nb_graph import feature_class_mi, plot_nb_graph


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.column_stack([
        y.astype(float),                          # 0: categorical copy of the class -> 1 bit
        rng.integers(0, 3, n).astype(float),      # 1: categorical noise -> about 0 bit
        y * 20.0 + rng.normal(0, 1, n),           # 2: Gaussian, far apart -> about 1 bit
        rng.normal(0, 1, n),                      # 3: Gaussian noise -> about 0 bit
    ])
    X = np.column_stack([X, X[:, 2] + rng.normal(0, 0.1, n)])  # 4: almost a copy of 2 (dependent pair)
    return X, y


def test_mutual_information_bounds():
    X, y = _data()
    m = NaiveBayesScratch(categorical_features=[0, 1]).fit(X, y)
    mi = feature_class_mi(m)
    assert abs(mi[0] - 1.0) < 0.01 and abs(mi[2] - 1.0) < 0.01
    assert mi[1] < 0.01 and mi[3] < 0.01
    assert (mi >= -1e-9).all()


def test_plot_top_n_and_dependent_pairs(tmp_path):
    X, y = _data()
    names = ["copy", "noise_cat", "signal", "noise_num", "signal_copy"]
    m = NaiveBayesScratch(categorical_features=[0, 1]).fit(X, y)
    out = plot_nb_graph(m, names, tmp_path / "g3.png", top_n=3, X=X, y=y)
    assert (tmp_path / "g3.png").stat().st_size > 0
    assert len(out["features"]) == 3 and set(out["features"]) <= {"copy", "signal", "signal_copy"}
    assert out["mutual_information"] == sorted(out["mutual_information"], reverse=True)
    assert any({a, b} == {"signal", "signal_copy"} for a, b, _ in out["dependent_pairs"])
    out5 = plot_nb_graph(m, names, tmp_path / "g5.png", top_n=5)
    assert len(out5["features"]) == 5 and out5["dependent_pairs"] == []


def test_feature_names_must_match(tmp_path):
    X, y = _data()
    m = NaiveBayesScratch().fit(X, y)
    with pytest.raises(ValueError):
        plot_nb_graph(m, ["a", "b"], tmp_path / "bad.png")
