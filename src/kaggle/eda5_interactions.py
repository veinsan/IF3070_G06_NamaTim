"""Round 5 EDA: pairwise interactions left in the OOF residuals of the round 4 best models.

Run: python -m src.kaggle.eda5_oof && python -m src.kaggle.eda5_interactions
For every pair of raw numeric columns (a, b), the rows are cut into a 4 x 4 grid of training quantiles and the share
of the residual variance explained by the 16 cell means is measured (an eta-squared). Under no interaction this share
is about 15 / n from chance alone, so it is reported as a multiple of that level. Compared with the local structure in
eda5_errors.py, this tells whether what the per-feature model misses is a pairwise interaction (which the score-test
pairs target) or a local, higher-order pattern (which an RBF kernel targets). Only training rows are used.
Writes output/eda/r5_interactions.txt and r5_interactions.png (residual means of the strongest pair per task).
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.kaggle.cv import DATA, ROOT

OUT = ROOT / "output" / "eda"


def screen(X, r, top=10):
    cols = [c for c in X.columns if X[c].nunique() > 3]
    q = {c: pd.qcut(X[c].fillna(X[c].median()).rank(method="first"), 4, labels=False).values.astype(int) for c in cols}
    n, tot = len(r), np.sum((r - r.mean()) ** 2)
    out = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            cell = q[a] * 4 + q[b]
            cnt = np.bincount(cell, minlength=16)
            mean = np.bincount(cell, weights=r, minlength=16) / np.maximum(cnt, 1)
            # main effects of a and b removed: interaction part of the cell means only
            ma = np.bincount(q[a], weights=r, minlength=4) / np.maximum(np.bincount(q[a], minlength=4), 1)
            mb = np.bincount(q[b], weights=r, minlength=4) / np.maximum(np.bincount(q[b], minlength=4), 1)
            inter = mean.reshape(4, 4) - ma[:, None] - mb[None, :] + r.mean()
            share = np.sum(cnt.reshape(4, 4) * inter ** 2) / tot
            out.append((a, b, share, share / (9 / n)))
    return pd.DataFrame(out, columns=["a", "b", "share", "x_chance"]).sort_values("share", ascending=False), q


def main():
    lines = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task, f in zip(axes, ("cls", "reg"), ("oof_r4_cls.npz", "oof_r4_reg.npz")):
        d = np.load(OUT / f, allow_pickle=True)
        oof, y = d["oof"], d["y"].astype(float)
        tr = pd.read_csv(DATA[task] / "train.csv", dtype={"id": str})
        X = tr.drop(columns=["id", "target"]).select_dtypes("number")
        r = y - oof.mean(1)
        S, q = screen(X, r)
        lines.append(f"[{task}] {len(S)} pairs screened; interaction share of residual variance (multiple of the chance "
                     f"level 9/n): median {S.x_chance.median():.2f}x, 99th percentile {S.x_chance.quantile(.99):.2f}x")
        for _, row in S.head(8).iterrows():
            lines.append(f"[{task}]   {row.a} x {row.b}: {row.share:.4f} ({row.x_chance:.1f}x chance)")
        a, b = S.iloc[0].a, S.iloc[0].b
        cell = q[a] * 4 + q[b]
        m = (np.bincount(cell, weights=r, minlength=16) / np.maximum(np.bincount(cell, minlength=16), 1)).reshape(4, 4)
        im = ax.imshow(m, cmap="coolwarm", vmin=-np.abs(m).max(), vmax=np.abs(m).max())
        ax.set_xlabel(f"{b} quartile"); ax.set_ylabel(f"{a} quartile")
        ax.set_title(f"{task}: mean OOF residual, strongest pair", fontsize=9)
        fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(OUT / "r5_interactions.png", dpi=120)
    (OUT / "r5_interactions.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
