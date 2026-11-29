"""Round 5 EDA: error analysis of the round 4 best models on their out-of-fold predictions (eda5_oof.py).

Run: python -m src.kaggle.eda5_oof && python -m src.kaggle.eda5_errors
- Segment table: share of the loss per segment (classification: log loss and within-segment AUC; regression:
  squared error, RMSE, bias).
- Local structure left in the residuals: the correlation between a row's OOF residual and the mean OOF residual of
  its k nearest training rows (raw z space: log1p, imputation, z-score; neighbours among the other rows). A positive
  correlation means rows that are close in feature space are wrong in the same direction, which a local (RBF) kernel
  term can learn and a per-feature model cannot. Only training rows are used.
- Regression: rounding. The target is an integer; the residual is binned by the fractional part of the prediction.
Writes output/eda/r5_errors.txt and r5_errors.png.
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from src.kaggle.cv import DATA, ROOT
from src.kaggle.eda5_neighbors import nn, reg_matrix
from src.kaggle.prep import ClsPrep

OUT = ROOT / "output" / "eda"


def local_corr(Z, r, ks=(5, 10, 30)):
    D, I = nn(Z, Z, k=max(ks) + 1)
    D, I = D[:, 1:], I[:, 1:]  # drop the row itself
    out = {}
    for k in ks:
        nb = r[I[:, :k]].mean(1)
        out[k] = np.corrcoef(r, nb)[0, 1]
    # by distance to the nearest neighbour (quartiles)
    q = np.quantile(D[:, 0], [0, .25, .5, .75, 1])
    nb = r[I[:, :10]].mean(1)
    by = [(f"{lo:.2f}-{hi:.2f}", np.corrcoef(r[m], nb[m])[0, 1]) for lo, hi in zip(q[:-1], q[1:])
          for m in [(D[:, 0] >= lo) & (D[:, 0] <= hi)]]
    return out, by, nb


def cls(lines, axes):
    f = np.load(OUT / "oof_r4_cls.npz", allow_pickle=True)
    oof, y = f["oof"], f["y"]
    tr = pd.read_csv(DATA["cls"] / "train.csv", dtype={"id": str})
    p = np.clip(oof.mean(1), 1e-6, 1 - 1e-6)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    lines.append(f"[cls] OOF AUC per seed {[round(roc_auc_score(y, oof[:, s]), 5) for s in range(3)]}, mean log loss {ll.mean():.4f}")
    seg = {"indeks_google=1": tr.indeks_google == 1, "indeks_google=0": tr.indeks_google == 0,
           "any NaN": tr.isna().any(axis=1), "usia_domain=-1": tr.usia_domain == -1,
           "jumlah_hyperlink=0": tr.jumlah_hyperlink == 0, "formulir_login=1": tr.formulir_login == 1,
           "judul_kosong=1": tr.judul_kosong == 1, "domain_di_judul=0": tr.domain_di_judul == 0,
           "against flag": (tr.indeks_google == 1) & (y == 0) | (tr.indeks_google == 0) & (y == 1)}
    for nm, m in seg.items():
        m = m.values
        auc = roc_auc_score(y[m], p[m]) if len(np.unique(y[m])) == 2 else np.nan
        lines.append(f"[cls]   {nm:22s} n {m.sum():5d}  loss share {ll[m].sum() / ll.sum():.3f}  log loss {ll[m].mean():.3f}  AUC {auc:.4f}")
    Z = ClsPrep(impute="pattern").fit(tr.drop(columns="target"), y).transform(tr.drop(columns="target"))
    r = y - p
    out, by, nb = local_corr(Z, r)
    lines.append("[cls] corr(residual, mean residual of k nearest rows): " + ", ".join(f"k={k}: {v:.3f}" for k, v in out.items()))
    lines.append("[cls]   by nearest-neighbour distance quartile (k=10): " + ", ".join(f"{a}: {v:.3f}" for a, v in by))
    axes[0].scatter(nb, r, s=3, alpha=0.3)
    axes[0].set_xlabel("mean OOF residual of 10 nearest rows"); axes[0].set_ylabel("OOF residual y - p")
    axes[0].set_title(f"classification: local residual structure (r={out[10]:.2f})", fontsize=9)


def reg(lines, axes):
    f = np.load(OUT / "oof_r4_reg.npz", allow_pickle=True)
    oof, y = f["oof"], f["y"].astype(float)
    tr = pd.read_csv(DATA["reg"] / "train.csv", dtype={"id": str})
    p = oof.mean(1)
    e = p - y
    lines.append(f"[reg] OOF RMSE per seed {[round(float(np.sqrt(np.mean((oof[:, s] - y) ** 2))), 5) for s in range(3)]}")
    for nm, m in {"GK": tr.posisi_utama == "Kiper", "position NaN": tr.posisi_utama.isna(),
                  "target >= 80": y >= 80, "target <= 55": y <= 55, "age >= 32": tr.usia >= 32,
                  "potensi < target": tr.potensi < y, "money NaN": tr[["nilai_pasar", "klausul_pelepasan"]].isna().any(axis=1)}.items():
        m = np.asarray(m)
        lines.append(f"[reg]   {nm:18s} n {m.sum():5d}  sq-error share {np.sum(e[m] ** 2) / np.sum(e ** 2):.3f}  RMSE {np.sqrt(np.mean(e[m] ** 2)):.3f}  bias {e[m].mean():+.3f}")
    Z, _ = reg_matrix(tr.drop(columns="target"), tr.drop(columns="target"))
    out, by, nb = local_corr(Z, -e)
    lines.append("[reg] corr(residual, mean residual of k nearest rows): " + ", ".join(f"k={k}: {v:.3f}" for k, v in out.items()))
    lines.append("[reg]   by nearest-neighbour distance quartile (k=10): " + ", ".join(f"{a}: {v:.3f}" for a, v in by))
    # rounding: y is an integer; if the model were exact up to rounding, the residual would depend on frac(p)
    fr = p - np.floor(p)
    b = np.minimum((fr * 10).astype(int), 9)
    lines.append("[reg] mean residual y - p by fractional part of p (0.0-0.1 ... 0.9-1.0): "
                 + " ".join(f"{-e[b == i].mean():+.3f}" for i in range(10)))
    lines.append(f"[reg] RMSE of round(p) {np.sqrt(np.mean((np.round(p) - y) ** 2)):.4f} vs p {np.sqrt(np.mean(e ** 2)):.4f}; "
                 f"uniform rounding noise alone gives {1 / np.sqrt(12):.4f}")
    axes[1].scatter(nb, -e, s=3, alpha=0.3)
    axes[1].set_xlabel("mean OOF residual of 10 nearest rows"); axes[1].set_ylabel("OOF residual y - p")
    axes[1].set_title(f"regression: local residual structure (r={out[10]:.2f})", fontsize=9)


if __name__ == "__main__":
    lines = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cls(lines, axes)
    reg(lines, axes)
    fig.tight_layout(); fig.savefig(OUT / "r5_errors.png", dpi=120)
    (OUT / "r5_errors.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
