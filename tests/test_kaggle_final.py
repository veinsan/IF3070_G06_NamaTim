"""Smoke tests of the final Kaggle models on small subsamples: fit, predict, save and load."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.kaggle.cv import DATA
from src.kaggle.submit import read


def _data(task):
    if not (DATA[task] / "train.csv").exists():
        pytest.skip("Kaggle data not present")
    return read(task)


def test_final_knn_fits_predicts_and_round_trips(tmp_path):
    from src.kaggle.final_cls import FinalKNN
    train, y, _, _ = _data("cls")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    fit, query = idx[:1500], idx[1500:1800]
    model = FinalKNN(nca_kw=dict(n_sub=500, n_iter=10)).fit(train.iloc[fit], y[fit])
    p = model.predict_proba(train.iloc[query])[:, 1]
    assert p.shape == (300,) and np.all((p >= 0) & (p <= 1))
    assert roc_auc_score(y[query], p) > 0.9
    path = tmp_path / "knn.pkl"
    model.save(path)
    assert np.array_equal(FinalKNN.load(path).predict_proba(train.iloc[query]), model.predict_proba(train.iloc[query]))


def test_final_linreg_fits_predicts_and_round_trips(tmp_path):
    from src.kaggle.final_reg import FinalLinReg
    train, y, _, _ = _data("reg")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    fit, query = idx[:2500], idx[2500:2800]
    model = FinalLinReg(n_iter=3000).fit(train.iloc[fit], y[fit])
    pred = model.predict(train.iloc[query])
    assert pred.shape == (300,) and np.all((pred >= 47) & (pred <= 91))
    assert np.sqrt(np.mean((pred - y[query]) ** 2)) < 1.5
    path = tmp_path / "reg.pkl"
    model.save(path)
    assert np.array_equal(FinalLinReg.load(path).predict(train.iloc[query]), pred)
