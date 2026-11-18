import numpy as np
import pandas as pd
import pytest

from src.kaggle.prep import ClsPrep, RegPrep, _auc
from src.kaggle.cv import DATA

needs_data = pytest.mark.skipif(not (DATA["cls"] / "train.csv").exists(), reason="Kaggle data not downloaded")


def test_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.integers(0, 10, 300).astype(float)
    assert abs(_auc(y, s) - roc_auc_score(y, s)) < 1e-12


@needs_data
@pytest.mark.parametrize("cfg", [dict(), dict(bins=32, bins_mode="thermo", pairs_topk=10), dict(pca=10),
                                 dict(bins=32, bins_mode="thermo", bins_min_unique=10, split_by="indeks_google",
                                      split_what="thermo", pairs_score=5),
                                 dict(impute="none", nan_ind=False, bins=10, bins_only=True, bins_mode="ordinal")])
def test_cls_prep_fit_on_train_only(cfg):
    df = pd.read_csv(DATA["cls"] / "train.csv", dtype={"id": str})
    y = df.pop("target").values
    a, b = df.iloc[:5000], df.iloc[5000:]
    p = ClsPrep(**cfg).fit(a, y[:5000])
    out1 = p.transform(b)
    # transforming different rows must not change how b is transformed (no statistics from transform input)
    out2 = p.transform(pd.concat([b, a.iloc[:100]]))[: len(b)]
    assert np.allclose(out1, out2, equal_nan=True)
    if cfg.get("impute", "median") == "median":
        assert not np.isnan(out1).any()


@needs_data
@pytest.mark.parametrize("cfg", [dict(), dict(inter="pos"), dict(pos_impute="centroid", inter="gk", pos_mode="group"),
                                 dict(pos_impute="soft", pos_clf="scratch", pos_feats="attrs_cat", inter="pos", pos_mode="group",
                                      impute="linear", thermo=("reaksi", "nilai_pasar"), money_nan_x=True, final_scale=True)])
def test_reg_prep_unseen_category_and_nan(cfg):
    df = pd.read_csv(DATA["reg"] / "train.csv", dtype={"id": str}).drop(columns="target")
    p = RegPrep(**cfg).fit(df.iloc[:5000])
    odd = df.iloc[5000:5010].copy()
    odd.loc[odd.index[0], "posisi_utama"] = "Libero"
    odd.loc[odd.index[1], "tipe_badan"] = "Aneh (200+)"
    odd.loc[odd.index[2], ["reaksi", "nilai_pasar", "posisi_utama"]] = np.nan
    X = p.transform(odd)
    assert X.shape[0] == 10 and np.isfinite(X).all()
    assert np.allclose(p.transform(df.iloc[5000:5010]), p.transform(df.iloc[5000:6000])[:10])
