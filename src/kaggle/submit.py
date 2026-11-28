"""Write the four Kaggle submissions from the configurations chosen by local CV.

Run: python -m src.kaggle.submit
Each model is one from-scratch model, fitted once on the full training set. Preprocessing is fitted on the
training set only and test.csv is only transformed.
"""
import hashlib

import numpy as np
import pandas as pd

from src.kaggle.cv import DATA, ROOT
from src.kaggle.models import LinearRegressionGD, LogisticRegressionGD
from src.kaggle.prep import ClsPrep, RegPrep

OUT = ROOT / "output" / "submissions"
Y_MIN, Y_MAX = 47, 91

_MONEY = ("nilai_pasar", "gaji", "klausul_pelepasan")
REG_PREP = dict(
    round_level=True, log_money=True, body_split=True, impute="linear", pos_impute="soft", pos_mode="group",
    inter="pos", inter_cols="attrs", final_scale=True, rep_onehot=True, age_mode="onehot",
    poly=(("reaksi", "reaksi"), ("potensi", "potensi"), ("ketenangan", "ketenangan"), ("potensi", "usia"), ("usia", "usia"))
    + tuple((m, "usia") for m in _MONEY) + tuple((m, "level_liga") for m in _MONEY) + tuple((m, m) for m in _MONEY)
    + tuple((m, "potensi") for m in _MONEY)
    + (("nilai_pasar", "gaji"), ("nilai_pasar", "klausul_pelepasan"), ("gaji", "klausul_pelepasan")),
    # round 2: from-scratch softmax position imputer (also uses foot and body build), thermometer 16 on the key
    # columns, separate slopes for imputed money
    pos_clf="scratch", pos_feats="attrs_cat", thermo=("reaksi", "potensi", "ketenangan", "usia") + _MONEY,
    thermo_bins=16, money_nan_x=True,
    # round 3: one imputation regression per missingness pattern (a missing market value is predicted from the
    # release clause), separate for goalkeepers; thermometer edges at the 97th and 99th percentiles; age one-hot up
    # to 38; 2x L1 on the thermometer block
    impute_chain="pattern", impute_gk=True, thermo_top=(0.97, 0.99), age_hi=38, block_scale={"thr_": 0.5},
)
# round 3: the position classifier uses every numeric column and their squares
REG_PREP["pos_feats"] = "all_sq_cat"
# round 4: a zero market value or wage is missing (players without a club); varying coefficients: thermometer bits of
# a x scaled b for 8 fixed pairs, plus 4 pairs chosen in the training data by a score test
REG_PREP.update(
    money_zero_nan=True,
    thermo_x=(("potensi", "usia"), ("reaksi", "usia"), ("usia", "potensi"), ("usia", "reaksi"), ("potensi", "reaksi"),
              ("reaksi", "potensi"), ("nilai_pasar", "usia"), ("gaji", "usia")),
    thermo_x_k=4,
)

# round 2: thermometer for every column with > 10 distinct values, plus a second thermometer copy for indeks_google = 1
CLS_PREP = dict(bins=32, bins_mode="thermo", bins_min_unique=10, split_by="indeks_google", split_what="thermo")
# round 3: 30 score-test pairs with 8x the L2 on the pair block (column scale 0.35)
CLS_PAIRS = dict(CLS_PREP, pairs_score=30, block_scale={"pair": 0.35})
# round 4: per-pattern regression imputation (round 3), score-test base models at alpha 5e-3, and a second stage of
# 200 (thermometer bit of a) x (scaled b) products with 8x the L2
CLS_POOL = dict(CLS_PAIRS, impute="pattern", pairs_alpha=5e-3, pairs2_pool="thr", pairs2_k=200,
                block_scale={"pair": 0.35, "pair2": 0.35})

FINAL = {
    # round 4 submission 1: elastic net with 5% L1 (same CV as L2, smaller gap, sparser weights) (r4_pb_en)
    "classification_1": dict(prep=CLS_POOL, model=dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05, n_iter=20000)),
    # round 4 submission 2: the same features with median imputation and L2, the imputation hedge (r4_pb_med)
    "classification_2": dict(prep=dict(CLS_POOL, impute="median"), model=dict(penalty="l2", alpha=3e-3, n_iter=20000)),
    # round 4: L1 2e-4 (the larger matrix needs twice the L1 of round 3)
    "regression_1": dict(prep=REG_PREP, model=dict(penalty="l1", alpha=2e-4, n_iter=60000, tol=1e-9)),
    "regression_2": dict(prep=REG_PREP, model=dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9)),
}


def read(task):
    tr = pd.read_csv(DATA[task] / "train.csv", dtype={"id": str})
    te = pd.read_csv(DATA[task] / "test.csv", dtype={"id": str})
    ss = pd.read_csv(DATA[task] / "sample_submission.csv", dtype={"id": str})
    return tr.drop(columns=["target"]), tr["target"].values, te, ss


def fit_predict(task, cfg, tr, y, te):
    if task == "cls":
        prep = ClsPrep(**cfg["prep"]).fit(tr, y)
        model = LogisticRegressionGD(**cfg["model"]).fit(prep.transform(tr), y)
        return model, model.predict_proba(prep.transform(te))[:, 1]
    prep = RegPrep(**cfg["prep"]).fit(tr, y)
    model = LinearRegressionGD(**cfg["model"]).fit(prep.transform(tr), y.astype(float))
    return model, np.clip(model.predict(prep.transform(te)), Y_MIN, Y_MAX)


def validate(sub, ss, task):
    assert list(sub.columns) == ["id", "target"]
    assert len(sub) == len(ss) and sub["id"].is_unique
    assert set(sub["id"]) == set(ss["id"]), "ids differ from sample_submission"
    assert np.isfinite(sub["target"]).all()
    if task == "cls":
        assert sub["target"].between(0, 1).all()
    else:
        assert sub["target"].between(Y_MIN, Y_MAX).all()


def write(name, task, pred, te, ss):
    sub = pd.DataFrame({"id": te["id"].values, "target": pred})
    # keep the sample_submission row order
    sub = ss[["id"]].merge(sub, on="id", how="left")
    validate(sub, ss, task)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.csv"
    sub.to_csv(path, index=False)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    for name, cfg in FINAL.items():
        if cfg is None:
            continue
        task = "cls" if name.startswith("classification") else "reg"
        tr, y, te, ss = read(task)
        _, pred = fit_predict(task, cfg, tr, y, te)
        path, h = write(name, task, pred, te, ss)
        print(f"{name}: {path.name} rows={len(pred)} mean={pred.mean():.4f} sha256={h[:16]}")
