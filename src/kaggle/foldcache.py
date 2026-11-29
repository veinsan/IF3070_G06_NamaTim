"""Round 5: preprocessing fitted once per CV training fold, cached, so kernel models can be screened quickly.

For each of the 15 shared splits (cv.make_splits) a preprocessor is fitted on the training fold only, and the
training and validation matrices it produces are saved to data/cache_r5/<task>_<key>_<k>.npz (git-ignored).
cached_cv() then runs a model on those matrices and returns the same dict as cv.repeated_cv, so cv.paired() compares
a cached run with any logged run fold by fold.

Run: python -m src.kaggle.foldcache <task> <key> [<key> ...]   (keys in PREPS)
"""
import sys
import time

import numpy as np
from joblib import Parallel, delayed, parallel_config

from src.kaggle.cv import ROOT, make_splits, score
from src.kaggle.prep import ClsPrep, RegPrep

CACHE = ROOT / "data" / "cache_r5"


def _preps():
    from src.kaggle import exp_cls, exp_reg
    return {
        "cls": {
            "pb": exp_cls.PB,  # round 4 best feature map (1,437 columns)
            "z": dict(impute="pattern"),  # log1p + per-pattern imputation + z-score + NaN indicators (raw space)
            "zm": dict(impute="median"),
            "b3": exp_cls.B3,  # round 3 best (30 score-test pairs, no bit x column products)
            "spa": dict(exp_cls.SPA, impute="pattern"),  # round 2 additive map (thermometer + index copy), no pairs
        },
        "reg": {
            "tk4": exp_reg.TK4,  # round 4 best feature map (724 columns)
        },
    }


def _load(task):
    from src.kaggle import exp_cls, exp_reg
    return (exp_cls if task == "cls" else exp_reg).load()


def path(task, key, k):
    return CACHE / f"{task}_{key}_{k}.npz"


def _one(task, key, cfg, k, df, y, tr, va):
    t0 = time.time()
    P = (ClsPrep if task == "cls" else RegPrep)(**cfg).fit(df.iloc[tr], y[tr])
    Xtr, Xva = P.transform(df.iloc[tr]), P.transform(df.iloc[va])
    names = np.array(getattr(P, "names_", []), dtype=str)
    kinds = np.array(getattr(P, "kinds_", []), dtype=str)
    np.savez(path(task, key, k), Xtr=Xtr.astype(np.float32), Xva=Xva.astype(np.float32), names=names, kinds=kinds)
    return round(time.time() - t0, 1)


def build(task, key, n_jobs=-1):
    CACHE.mkdir(parents=True, exist_ok=True)
    df, y = _load(task)
    splits = make_splits(task, df, y)
    cfg = _preps()[task][key]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        secs = Parallel(n_jobs=n_jobs)(delayed(_one)(task, key, cfg, k, df, y, tr, va) for k, (tr, va) in enumerate(splits))
    print(f"cached {task}/{key}: 15 folds, max {max(secs)} s per fold")


def load_fold(task, key, k):
    f = np.load(path(task, key, k))
    return {n: f[n] for n in f.files}


def _fold(task, keys, model_fn, k, y, tr, va):
    mats = {key: load_fold(task, key, k) for key in keys}
    p_tr, p_va, info = model_fn({k_: m["Xtr"] for k_, m in mats.items()}, y[tr],
                                {k_: m["Xva"] for k_, m in mats.items()}, mats)
    return score(task, y[tr], p_tr), score(task, y[va], p_va), p_va, info


def cached_cv(task, keys, model_fn, n_jobs=15, return_oof=False, ks=None):
    """model_fn(Xtr: {key: matrix}, ytr, Xva: {key: matrix}, meta) -> (pred_tr, pred_va, info dict).
    ks: subset of fold indices for a quick screen (for example range(5) = the seed 0 folds)."""
    df, y = _load(task)
    splits = make_splits(task, df, y)
    ks = list(range(len(splits))) if ks is None else list(ks)
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=min(n_jobs, len(ks)))(delayed(_fold)(task, keys, model_fn, k, y, *splits[k]) for k in ks)
    tr_s, va_s = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    rep = va_s.reshape(-1, 5).mean(1) if len(ks) % 5 == 0 else va_s
    out = dict(cv=float(va_s.mean()), std=float(va_s.std()), rep_std=float(rep.std()), train=float(tr_s.mean()),
               gap=float(tr_s.mean() - va_s.mean()), folds=va_s.round(5).tolist(), secs=round(time.time() - t0, 1),
               info=[r[3] for r in res], ks=ks)
    if return_oof:
        oof = np.full((len(y), 3), np.nan)
        for k, r in zip(ks, res):
            oof[splits[k][1], k // 5] = r[2]
        out["oof"] = oof
    return out


if __name__ == "__main__":
    task = sys.argv[1]
    for key in sys.argv[2:]:
        build(task, key)
