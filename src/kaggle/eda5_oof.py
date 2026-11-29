"""Round 5 EDA step 1: out-of-fold predictions of the round 4 best models on the 15 CV folds.

Run: python -m src.kaggle.eda5_oof [cls] [reg]
Writes output/eda/oof_r4_<task>.npz (oof: rows x 3 seeds, y, id) and checks that the CV score reproduces the
logged round 4 value (r4_pb_en 0.99056, r4_k4_l1_2e-4 0.37678). The later round 5 analyses read these files.
"""
import sys

import numpy as np

from src.kaggle import exp_cls, exp_reg
from src.kaggle.cv import ROOT, repeated_cv

OUT = ROOT / "output" / "eda"
BEST = {
    "cls": dict(fp=lambda: exp_cls.make_fp(exp_cls.PB, "lr", dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05,
                                                                    n_iter=20000)), load=exp_cls.load, logged=0.99056),
    "reg": dict(fp=lambda: exp_reg.make_fp(exp_reg.TK4, dict(penalty="l1", alpha=2e-4, n_iter=20000, tol=1e-7)),
                load=exp_reg.load, logged=0.37678),
}

def best5_cls():
    """OOF decision values of the round 5 best classification kernel (cached fold matrices, exp5.py)."""
    from src.kaggle import exp5
    from src.kaggle.foldcache import cached_cv
    blocks = exp5.BEST_BLOCKS + [exp5.PBB, exp5.LAP(0.05, 300.0)]
    res = cached_cv("cls", ["pb", "z"], exp5.svc(blocks, 0.01), n_jobs=8, return_oof=True)
    df, y = exp_cls.load()
    print(f"cls5: cv={res['cv']:.5f} (r5e_lap_w300 0.99286)")
    np.savez(OUT / "oof_r5_cls.npz", oof=res["oof"], y=y, id=df["id"].values, folds=np.array(res["folds"]),
             theta=np.array([i["theta"][0] for i in res["info"]], dtype=object))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["cls5"]:
        best5_cls()
        sys.exit()
    for task in sys.argv[1:] or ["cls", "reg"]:
        b = BEST[task]
        df, y = b["load"]()
        res = repeated_cv(task, df, y, b["fp"](), return_oof=True)
        print(f"{task}: cv={res['cv']:.5f} (logged {b['logged']}) std={res['std']:.5f} secs={res['secs']}")
        assert abs(res["cv"] - b["logged"]) < 5e-5, "round 4 best does not reproduce"
        np.savez(OUT / f"oof_r4_{task}.npz", oof=res["oof"], y=y, id=df["id"].values, folds=np.array(res["folds"]))
