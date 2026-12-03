"""Submission helpers shared by submit_final.py and the final notebooks: read the competition files, check a
submission against sample_submission.csv, and write it with its sha256. Also holds the Logistic Regression feature
map of rounds 2 to 4 (CLS_POOL), which the classification notebook uses for its Logistic Regression models.
"""
import hashlib

import numpy as np
import pandas as pd

from src.kaggle.cv import DATA, ROOT

OUT = ROOT / "output" / "submissions"
Y_MIN, Y_MAX = 47, 91

# round 2: thermometer for every column with > 10 distinct values, plus a second thermometer copy for indeks_google = 1
CLS_PREP = dict(bins=32, bins_mode="thermo", bins_min_unique=10, split_by="indeks_google", split_what="thermo")
# round 3: 30 score-test pairs with 8x the L2 on the pair block (column scale 0.35)
CLS_PAIRS = dict(CLS_PREP, pairs_score=30, block_scale={"pair": 0.35})
# round 4: score-test base models at alpha 5e-3, and a second stage of 200 (thermometer bit of a) x (scaled b) products
# with 8x the L2. Round 4 imputed with one regression per missingness pattern; the round 7 notebook uses the median,
# the safest reading of CONSTRAINT Q-16 when the classification side was rebuilt (the user later allowed both).
CLS_POOL = dict(CLS_PAIRS, impute="median", pairs_alpha=5e-3, pairs2_pool="thr", pairs2_k=200,
                block_scale={"pair": 0.35, "pair2": 0.35})


def read(task):
    tr = pd.read_csv(DATA[task] / "train.csv", dtype={"id": str})
    te = pd.read_csv(DATA[task] / "test.csv", dtype={"id": str})
    ss = pd.read_csv(DATA[task] / "sample_submission.csv", dtype={"id": str})
    return tr.drop(columns=["target"]), tr["target"].values, te, ss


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
