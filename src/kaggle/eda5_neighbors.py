"""Round 5 EDA: near-duplicates across folds, train vs test shift by nearest-neighbour distance, and local structure.

Run: python -m src.kaggle.eda5_neighbors
For each seed-0 fold, distances are measured in the space of the training fold (classification: the cached 'z'
matrix = log1p, per-pattern imputation, z-score, NaN indicators; regression: z-scored numeric columns, median fill).
- val -> train-fold nearest-neighbour distance vs test -> full-train distance (test is only transformed with
  statistics of the training data; nothing is fitted on it). If validation rows had near-copies in the training fold
  that test rows lack, CV would be optimistic.
- label agreement of the nearest neighbour as a function of distance, and kNN AUC / RMSE for several k (how much a
  purely local model can do, which bounds what an RBF kernel adds).
Writes output/eda/r5_neighbors.txt and r5_neighbors.png.
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from src.kaggle.cv import DATA, ROOT, make_splits
from src.kaggle.prep import ClsPrep

OUT = ROOT / "output" / "eda"


def nn(A, B, k=50):
    """k nearest training rows (in A) of each row of B: (distances, indices), exact, in chunks."""
    a2 = (A * A).sum(1)
    D, I = [], []
    for s in range(0, len(B), 1024):
        b = B[s:s + 1024]
        d = np.maximum((b * b).sum(1)[:, None] + a2[None, :] - 2 * b @ A.T, 0)
        i = np.argpartition(d, k, axis=1)[:, :k]
        dd = np.take_along_axis(d, i, 1)
        o = np.argsort(dd, 1)
        D.append(np.sqrt(np.take_along_axis(dd, o, 1))); I.append(np.take_along_axis(i, o, 1))
    return np.vstack(D), np.vstack(I)


def reg_matrix(tr, other):
    num = [c for c in tr.columns if c not in ("id", "target") and pd.api.types.is_numeric_dtype(tr[c])]
    X = tr[num].astype(float)
    for m in ("nilai_pasar", "gaji", "klausul_pelepasan"):
        X[m] = np.log1p(X[m])
    med, mu, sd = X.median(), None, None
    X = X.fillna(med); mu, sd = X.mean(), X.std()
    f = lambda d: ((d[num].astype(float).assign(**{m: np.log1p(d[m]) for m in ("nilai_pasar", "gaji", "klausul_pelepasan")})
                    .fillna(med) - mu) / sd).values
    return f(tr), f(other)


def main():
    lines, panels = [], []
    for task in ("cls", "reg"):
        tr = pd.read_csv(DATA[task] / "train.csv", dtype={"id": str})
        te = pd.read_csv(DATA[task] / "test.csv", dtype={"id": str})
        y = tr["target"].values
        X = tr.drop(columns=["target"])
        sp = make_splits(task, X, y)[:5]
        dv, agree, ks_res = [], [], {k: [] for k in (1, 5, 15, 50)}
        for t, v in sp:
            if task == "cls":
                P = ClsPrep(impute="pattern").fit(X.iloc[t], y[t])
                A, B = P.transform(X.iloc[t]), P.transform(X.iloc[v])
            else:
                A, B = reg_matrix(X.iloc[t], X.iloc[v])
            D, I = nn(A, B)
            dv.append(D[:, 0])
            yt = y[t]
            agree.append((D[:, 0], yt[I[:, 0]], y[v]))
            for k in ks_res:
                w = 1.0 / (D[:, :k] + 1e-6)
                pred = (yt[I[:, :k]] * w).sum(1) / w.sum(1)
                ks_res[k].append(roc_auc_score(y[v], pred) if task == "cls" else np.sqrt(np.mean((pred - y[v]) ** 2)))
        dv = np.concatenate(dv)
        # test vs the full training set, with statistics fitted on train only. The training set is 25% larger than a
        # fold, which makes test distances slightly shorter; the 80% subsample below removes that difference.
        rng = np.random.default_rng(0)
        sub = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        if task == "cls":
            P = ClsPrep(impute="pattern").fit(X.iloc[sub], y[sub])
            A, T = P.transform(X.iloc[sub]), P.transform(te)
        else:
            A, T = reg_matrix(X.iloc[sub], te)
        Dt, _ = nn(A, T, k=1)
        dt = Dt[:, 0]
        q = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75]
        lines.append(f"[{task}] NN distance quantiles {q}: val->train-fold " + " ".join(f"{np.quantile(dv, a):.3f}" for a in q)
                     + " | test->80% train " + " ".join(f"{np.quantile(dt, a):.3f}" for a in q))
        thr = np.quantile(dv, 0.01)
        lines.append(f"[{task}] share closer than the 1% val quantile ({thr:.3f}): val 0.010, test {np.mean(dt < thr):.4f}")
        d0 = np.concatenate([a[0] for a in agree]); yn = np.concatenate([a[1] for a in agree]); yv = np.concatenate([a[2] for a in agree])
        bins = np.quantile(d0, [0, .01, .05, .25, .5, .75, 1])
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (d0 >= lo) & (d0 <= hi)
            if task == "cls":
                lines.append(f"[{task}]   NN dist {lo:.3f}-{hi:.3f}: n {m.sum()}, NN label agrees {np.mean(yn[m] == yv[m]):.3f}")
            else:
                lines.append(f"[{task}]   NN dist {lo:.3f}-{hi:.3f}: n {m.sum()}, |target - NN target| mean {np.mean(np.abs(yn[m] - yv[m])):.2f}")
        lines.append(f"[{task}] distance-weighted kNN on this space, seed 0 folds: "
                     + ", ".join(f"k={k}: {np.mean(v):.4f}" for k, v in ks_res.items()))
        panels.append((task, dv, dt))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, (task, dv, dt) in zip(axes, panels):
        hi = np.quantile(np.r_[dv, dt], 0.99)
        ax.hist(dv, bins=60, range=(0, hi), density=True, alpha=0.6, label="val -> train fold")
        ax.hist(dt, bins=60, range=(0, hi), density=True, alpha=0.6, label="test -> 80% train")
        ax.set_title(f"{task}: nearest-neighbour distance"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "r5_neighbors.png", dpi=120)
    (OUT / "r5_neighbors.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
