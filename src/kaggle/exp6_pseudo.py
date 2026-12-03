"""Round 6 semi-supervised check: self-training of the final SVM with pseudo-labelled test rows (Q-12).

For each fold: fit FinalSVM on the training fold, label the most confident share q of the test rows with its own
prediction, refit the whole pipeline on training fold + pseudo-labelled rows, and score the validation fold. The
validation rows are never labelled or used. Compared with the plain fit on the same fold.

    python -m src.kaggle.exp6_pseudo <q> [seeds...]
"""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.kaggle.cv import ROOT, make_splits
from src.kaggle.final_cls import FinalSVM
from src.kaggle.submit import read

LOG = ROOT / "output" / "experiments" / "classification_results.jsonl"


def _fold(fold, tr, va, q):
    with threadpool_limits(limits=2):
        train, y, test, _ = read("cls")
        base = FinalSVM().fit(train.iloc[tr], y[tr])
        auc0 = roc_auc_score(y[va], base.decision_function(train.iloc[va]))
        p = base.predict_proba(test)[:, 1]
        conf = np.abs(p - .5)
        keep = conf >= np.quantile(conf, 1 - q)
        aug = pd.concat([train.iloc[tr], test[keep]], ignore_index=True)
        y_aug = np.r_[y[tr], (p[keep] >= .5).astype(int)]
        self_trained = FinalSVM().fit(aug, y_aug)
        auc1 = roc_auc_score(y[va], self_trained.decision_function(train.iloc[va]))
        return fold, auc0, auc1


def main(q, seeds):
    train, y, _, _ = read("cls")
    splits = make_splits("cls", train, y)
    ks = [k for k in range(15) if k // 5 in seeds]
    out = sorted(Parallel(n_jobs=5)(delayed(_fold)(k, *splits[k], q) for k in ks))
    a0, a1 = np.array([r[1] for r in out]), np.array([r[2] for r in out])
    d = a1 - a0
    se2 = 2 * d.std(ddof=1) / np.sqrt(len(d))
    res = dict(name=f"r6_pseudo_q{q}_seeds{''.join(map(str, seeds))}", cv=float(a1.mean()), ref=float(a0.mean()),
               gain=float(d.mean()), two_se=float(se2), wins=int((d > 0).sum()), n=len(d), folds=a1.round(6).tolist(),
               ref_folds=a0.round(6).tolist(), passes=bool(d.mean() > se2),
               note="self-training: refit on training fold + confident pseudo-labelled test rows")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(res, flush=True)


if __name__ == "__main__":
    from src.kaggle import exp6_pseudo
    exp6_pseudo.main(float(sys.argv[1]), [int(s) for s in sys.argv[2:]] or [0])
