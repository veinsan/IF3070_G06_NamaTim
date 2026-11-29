"""Write the four Kaggle submissions from the configurations chosen by local CV (round 5).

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
from src.kaggle.svm import SVC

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

# round 5: one soft-margin SVM (SMO) with one combined kernel K = K_lin(round 4 map) + w K_rbf(raw z space). The
# linear block is the round 4 Logistic Regression feature map; the RBF block on the log / imputed / z-scored raw
# columns adds a local correction (rows close in feature space share the label beyond the per-feature model).
# Submission 1 learns the relative feature weights of the RBF block with diagonal NCA on the training rows.
RBF_ISO = dict(kind="rbf", gamma=0.06, weight=200.0, sel="raw")
# NCA is learned on every training row (n_sub larger than the data; r5_nca60_suball), RBF weight 300 (r5_p_w300),
# bandwidth 0.05 (r5_q_g0.05)
RBF_NCA = dict(kind="ard", gamma=0.05, weight=300.0, sel="raw", learn="nca", norm=True, learn_kw=dict(n_iter=60, n_sub=10 ** 6))
# round 5b: a third block, an RBF on the round 4 feature map itself (closeness in thermometer / quantile space)
RBF_PB = dict(kind="rbf", gamma=0.004, weight=100.0)
# round 5e: a weighted Laplacian (L1) block on the same NCA metric (square roots of the NCA weights, mean 0.05) (r5e_lap_w300)
LAP_NCA = dict(kind="lap", gamma=0.05, weight=300.0, sel="raw", learn="nca", norm=True, learn_kw=dict(n_iter=60, n_sub=10 ** 6))
CLS_SVM = dict(model="svc", preps={"pb": CLS_POOL, "z": dict(impute="pattern")}, C=0.01)

FINAL = {
    # round 5 submission 1: combined kernel with NCA feature weights in the RBF block (r5_nca60_suball, r5_p_w300,
    # r5_q_g0.05) plus an RBF block on the round 4 map (r5c_pb_g0.004_w100) and an NCA-Laplacian block (r5e_lap_w300)
    "classification_1": dict(CLS_SVM, blocks=[("pb", dict(kind="linear")), ("z", RBF_NCA), ("pb", RBF_PB), ("z", LAP_NCA)]),
    # round 5 submission 2: the same SVM with an isotropic RBF block, the kernel-learning hedge (r5_mix_C0.01_w200_g0.06)
    "classification_2": dict(CLS_SVM, blocks=[("pb", dict(kind="linear")), ("z", RBF_ISO)]),
    # round 5: round 4 models with the rounded-mean prediction E[round(f)], f ~ N(Xw + b, sigma^2): sigma 0.21, and
    # 0.26 for goalkeepers and rows without a position, where the latent rating is predicted less precisely
    # round 5b: the integer support is cut by potensi (at most potensi + 1; within potensi +- 1 from age 29)
    "regression_1": dict(prep=REG_PREP, model=dict(penalty="l1", alpha=2e-4, n_iter=60000, tol=1e-9, round_sigma=0.21),
                         sigma_seg=0.26, support=dict(age=29, eps=0.06)),
    "regression_2": dict(prep=REG_PREP, model=dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9, round_sigma=0.21),
                         sigma_seg=0.26, support=dict(age=29, eps=0.06)),
}


def support_rows(cfg, df):
    """Known range of the integer rating (round 5b, eda5_visual.py): the rating is at most potensi + 1 (99.9% of the
    training rows), and from age `age` on it is within potensi +- 1 (96 to 100% per age). Integers outside keep a
    share eps of their probability, so the rare exceptions do not get a hard zero."""
    sup = cfg.get("support")
    if not sup:
        return None
    pot, old = df["potensi"].values.astype(float), df["usia"].values >= sup["age"]
    return np.where(old, pot - 1, -np.inf), pot + 1, sup["eps"]


def sigma_rows(cfg, df):
    """Per-row sigma of the rounded-mean prediction: sigma_seg for goalkeepers and rows with a missing position."""
    s0 = cfg["model"].get("round_sigma")
    if s0 is None or "sigma_seg" not in cfg:
        return s0
    seg = (df["posisi_utama"] == "Kiper") | df["posisi_utama"].isna()
    return np.where(seg.values, cfg["sigma_seg"], s0)


def read(task):
    tr = pd.read_csv(DATA[task] / "train.csv", dtype={"id": str})
    te = pd.read_csv(DATA[task] / "test.csv", dtype={"id": str})
    ss = pd.read_csv(DATA[task] / "sample_submission.csv", dtype={"id": str})
    return tr.drop(columns=["target"]), tr["target"].values, te, ss


def svc_matrices(cfg, tr, y, others):
    """Fit every ClsPrep of an SVM config on tr, stack the transformed blocks, and give each kernel block its columns
    ('sel' keeps one ClsPrep column kind, for example 'raw'). Returns (preps, blocks, X_tr, [X_other...])."""
    preps = {k: ClsPrep(**p).fit(tr, y) for k, p in cfg["preps"].items()}
    keys = list(dict.fromkeys(k for k, _ in cfg["blocks"]))
    mats = [np.hstack([preps[k].transform(d) for k in keys]) for d in [tr, *others]]
    offs, o = {}, 0
    for k in keys:  # kinds_ (block of every column) is set by transform()
        offs[k] = np.arange(o, o + len(preps[k].kinds_)); o += len(preps[k].kinds_)
    blocks = []
    for k, b in cfg["blocks"]:
        b = dict(b)
        sel = b.pop("sel", None)
        blocks.append(dict(b, cols=offs[k] if sel is None else offs[k][np.array(preps[k].kinds_) == sel]))
    return preps, blocks, mats[0], mats[1:]


def fit_predict(task, cfg, tr, y, te):
    if task == "cls" and cfg.get("model") == "svc":
        _, blocks, Xtr, (Xte,) = svc_matrices(cfg, tr, y, [te])
        model = SVC(C=cfg["C"], blocks=blocks, dtype=np.float32).fit(Xtr, y)
        return model, model.predict_proba(Xte)[:, 1]
    if task == "cls":
        prep = ClsPrep(**cfg["prep"]).fit(tr, y)
        model = LogisticRegressionGD(**cfg["model"]).fit(prep.transform(tr), y)
        return model, model.predict_proba(prep.transform(te))[:, 1]
    prep = RegPrep(**cfg["prep"]).fit(tr, y)
    model = LinearRegressionGD(**cfg["model"]).fit(prep.transform(tr), y.astype(float))
    return model, np.clip(model.predict(prep.transform(te), round_sigma=sigma_rows(cfg, te), support=support_rows(cfg, te)),
                          Y_MIN, Y_MAX)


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
