"""Round 7 (2026-12-03): Kaggle models after the assistant's answer (CONSTRAINT Q-16): only KNN, DTL, Logistic
Regression, Naive Bayes, or Linear Regression from scratch; this round first read the answer on helper models in the safest way
(no model whose output feeds the final model), which the user and a later answer relaxed for feature estimators.

cls: KNN with similarity^power votes (a classmate's hint: k = 91, power 8), swept over k, power, distance and
     feature weights on the 15 cached round 5 folds with median imputation (data/cache_r5/cls_zm_*, preprocessing
     fitted on each training fold; build it with `python -m src.kaggle.foldcache cls zm`). NCA weights are learned
     once per fold on its training rows; the grid only reuses the sorted neighbour lists, so every configuration is
     scored on the same splits. 'grid' is the broad sweep, 'fine' the sweep around its best; the per-fold AUCs go to
     output/experiments/r7_knn_<sweep>.json. Result: FinalKNN (final_cls.py), CV AUC 0.99037.
reg: Linear Regression (GD + L1) on the round 4 feature map without its helper models: median imputation instead
     of the pattern regressions, and the position rule of RegPrep ('gk') instead of the position classifier.

Run: python -m src.kaggle.exp7 cls [grid|fine] | reg
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import roc_auc_score

from src.kaggle.cv import ROOT, log_result, make_splits, repeated_cv
from src.kaggle.foldcache import load_fold
from src.kaggle.knn import learn_nca_diag

KS = (15, 31, 51, 71, 91, 121, 151, 201, 301)
POWERS = (0, 1, 2, 4, 8, 12, 16, 24, 32)
# feature weighting -> exponent of the NCA weights (0 = no weights)
WEIGHTS = {"none": 0.0, "nca0.5": 0.5, "nca0.75": 0.75, "nca": 1.0, "nca1.25": 1.25, "nca1.5": 1.5}
SWEEPS = {  # pass 1: the broad grid; pass 2: around its best (NCA weights, Manhattan, power 8, k 71 to 91)
    "grid": dict(weights=("none", "nca", "nca1.5"), metrics=("l2", "l1", "cos"), ks=KS, powers=POWERS),
    "fine": dict(weights=("nca0.5", "nca0.75", "nca", "nca1.25"), metrics=("l1",), ks=(41, 51, 61, 71, 81, 91, 101, 121),
                 powers=(5, 6, 7, 8, 9, 10)),
}


def _neigh(A, B, metric, kmax):
    """Top kmax training rows for each row of A: similarities s (1/(1+d), or max(cos, 0)) sorted descending."""
    S_out, I_out = [], []
    if metric == "cos":
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
        B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    step = 16 if metric == "l1" else 256
    for s in range(0, len(A), step):
        a = A[s:s + step]
        if metric == "cos":
            S = np.maximum(a @ B.T, 0.0)
        elif metric == "l2":
            S = 1.0 / (1.0 + np.sqrt(np.maximum((a * a).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * a @ B.T, 0)))
        else:
            S = 1.0 / (1.0 + np.abs(a[:, None, :] - B[None, :, :]).sum(2))
        I = np.argpartition(-S, kmax, axis=1)[:, :kmax]
        Sk = np.take_along_axis(S, I, 1)
        o = np.lexsort((I, -Sk), axis=1)
        S_out.append(np.take_along_axis(Sk, o, 1))
        I_out.append(np.take_along_axis(I, o, 1))
    return np.vstack(S_out), np.vstack(I_out)


def _fold(k, y, tr, va, weights, metrics, ks, powers):
    m = load_fold("cls", "zm", k)
    Xtr, Xva = m["Xtr"].astype(float), m["Xva"].astype(float)
    ytr, yva = y[tr].astype(float), y[va]
    d = Xtr.shape[1]
    th, _ = learn_nca_diag(Xtr, y[tr], np.full(d, 1.0 / d))
    res = {}
    for wname in weights:
        t = th ** WEIGHTS[wname]
        w = np.sqrt(t / t.mean())
        for metric in metrics:
            S, I = _neigh(Xva * w, Xtr * w, metric, max(ks))
            Y = ytr[I]
            for K in ks:
                for P in powers:
                    W = S[:, :K] ** P + 1e-300
                    res[f"{wname}|{metric}|{K}|{P}"] = float(roc_auc_score(yva, (Y[:, :K] * W).sum(1) / W.sum(1)))
    return res


def cls(sweep="grid"):
    from src.kaggle.exp_cls import load
    df, y = load()
    splits = make_splits("cls", df, y)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=15)(delayed(_fold)(k, y, tr, va, **SWEEPS[sweep]) for k, (tr, va) in enumerate(splits))
    folds = {key: [r[key] for r in res] for key in res[0]}
    (ROOT / "output" / "experiments" / f"r7_knn_{sweep}.json").write_text(json.dumps(folds), encoding="utf-8")
    for key in sorted(folds, key=lambda key: -np.mean(folds[key]))[:25]:
        f = np.array(folds[key])
        print(f"{key:22s} cv={f.mean():.5f} std={f.std():.5f}")


def reg():
    from src.kaggle.exp_reg import L1R4, TK4, load, make_fp
    clean = dict(TK4, impute="median", impute_chain=False, impute_gk=False, pos_impute="gk")
    df, y = load()
    runs = [("r7_lr_clean", "round 4 map without helper models (median imputation, GK rule, no position classifier)", clean),
            ("r7_lr_clean_posnone", "same, NaN position is its own level (no GK rule)", dict(clean, pos_impute="none"))]
    for name, hyp, cfg in runs[int(sys.argv[2]) if len(sys.argv) > 2 else 0:]:
        res = repeated_cv("reg", df, y, make_fp(cfg, L1R4), n_jobs=15)
        log_result("reg", name, hyp, dict(prep=cfg, kw=L1R4), res)


if __name__ == "__main__":
    if sys.argv[1] == "cls":
        cls(*sys.argv[2:3])
    else:
        reg()
