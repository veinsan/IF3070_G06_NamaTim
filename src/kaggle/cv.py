"""Validation harness: repeated (stratified) K-fold, with preprocessing fitted inside each training fold."""
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = {"cls": ROOT / "data" / "t2-if3070-c-2026-2027", "reg": ROOT / "data" / "t2-if3070-r-2026-2027"}
SEEDS = (0, 1, 2)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def score(task, y, pred):
    return float(roc_auc_score(y, pred)) if task == "cls" else rmse(y, pred)


def _one_fold(task, df, y, tr, va, fit_predict):
    """fit_predict(train_df, y_train, [dfs to predict]) -> list of predictions."""
    p_tr, p_va = fit_predict(df.iloc[tr], y[tr], [df.iloc[tr], df.iloc[va]])
    return score(task, y[tr], p_tr), score(task, y[va], p_va), p_va


def make_splits(task, df, y, n_splits=5, seeds=SEEDS):
    """The 15 (train, val) index pairs shared by every run: stratified for classification, plain K-fold for regression."""
    splits = []
    for s in seeds:
        kf = StratifiedKFold(n_splits, shuffle=True, random_state=s) if task == "cls" else KFold(n_splits, shuffle=True, random_state=s)
        splits += list(kf.split(df, y))
    return splits


def repeated_cv(task, df, y, fit_predict, n_splits=5, seeds=SEEDS, n_jobs=-1, return_oof=False):
    splits = make_splits(task, df, y, n_splits, seeds)
    t0 = time.time()
    # one BLAS thread per worker: 15 folds run in parallel instead of oversubscribing the cores
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(delayed(_one_fold)(task, df, y, tr, va, fit_predict) for tr, va in splits)
    tr_s, va_s = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    # per-repeat mean, so std of repeat means is also visible
    rep = va_s.reshape(len(seeds), n_splits).mean(1)
    out = dict(cv=float(va_s.mean()), std=float(va_s.std()), rep_std=float(rep.std()), train=float(tr_s.mean()),
               gap=float(tr_s.mean() - va_s.mean()), folds=va_s.round(5).tolist(), secs=round(time.time() - t0, 1))
    if return_oof:
        # one out-of-fold prediction vector per seed (rows x seeds), for error analysis
        oof = np.full((len(y), len(seeds)), np.nan)
        for i, ((_, va), r) in enumerate(zip(splits, res)):
            oof[va, i // n_splits] = r[2]
        out["oof"] = oof
    return out


def log_result(task, name, hypothesis, cfg, res, decision="", path=None):
    path = path or ROOT / "output" / "experiments" / f"{'classification' if task == 'cls' else 'regression'}_results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(name=name, hypothesis=hypothesis, cfg=cfg, decision=decision, **res), default=str) + "\n")
    print(f"{name:40s} cv={res['cv']:.5f} std={res['std']:.5f} train={res['train']:.5f} gap={res['gap']:+.5f} ({res['secs']}s)")


def paired(res_a, res_b):
    """Mean and 2-sigma of the paired fold difference b - a (same splits). Higher = b better for AUC."""
    d = np.array(res_b["folds"]) - np.array(res_a["folds"])
    return float(d.mean()), float(2 * d.std(ddof=1) / np.sqrt(len(d)))


def load_results(task):
    path = ROOT / "output" / "experiments" / f"{'classification' if task == 'cls' else 'regression'}_results.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return {r["name"]: r for r in rows}
