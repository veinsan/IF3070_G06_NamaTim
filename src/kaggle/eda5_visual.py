"""Round 5 EDA, visual pass on the current best models (varied plots: embeddings, heatmaps, hexbins, ICE curves,
segment ROC curves, reliability, violins, Q-Q). Training data only; test rows are never used here.

Run: python -m src.kaggle.eda5_oof cls5 && python -m src.kaggle.eda5_visual
Inputs: output/eda/oof_r5_cls.npz (OOF decision values of the 4-block SVM, with the NCA weights of every fold),
output/eda/oof_r4_cls.npz, output/eda/oof_r4_reg.npz. Writes output/eda/r5v_*.png and r5v_findings.txt.
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve

from src.kaggle.cv import DATA, ROOT, make_splits
from src.kaggle.eda5_neighbors import nn
from src.kaggle.models import rounded_mean
from src.kaggle.prep import POS_GROUP, ClsPrep

OUT = ROOT / "output" / "eda"
C0, C1, GREY = "#2563EB", "#DC2626", "#64748B"


def platt_oof(f, y):
    """Sigmoid of the OOF decision values (for EDA only: a monotone map, so every AUC is unchanged)."""
    from src.kaggle.svm import _platt
    A, B = _platt(f, y)
    return 1 / (1 + np.exp(f * A + B))


def cls(lines):
    tr = pd.read_csv(DATA["cls"] / "train.csv", dtype={"id": str})
    X = tr.drop(columns="target")
    f5 = np.load(OUT / "oof_r5_cls.npz", allow_pickle=True)
    f4 = np.load(OUT / "oof_r4_cls.npz", allow_pickle=True)
    y = f5["y"].astype(int)
    d5 = f5["oof"].mean(1)  # mean over the 3 seeds, for the pictures only
    p5 = platt_oof(d5, y)
    p4 = f4["oof"].mean(1)
    theta = np.array([np.asarray(t, float) for t in f5["theta"]])  # 15 folds x 81 NCA weights
    P = ClsPrep(impute="pattern").fit(X, y)
    Z = P.transform(X)
    names = np.array(P.names_)
    raw = np.array(P.kinds_) == "raw"
    Z, names = Z[:, raw], names[raw]

    # 1. NCA weight stability across the 15 training folds (heatmap)
    order = np.argsort(-theta.mean(0))
    cv = theta.std(0) / theta.mean(0)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    im = ax.imshow(theta[:, order[:40]], aspect="auto", cmap="viridis")
    ax.set_xticks(range(40), names[order[:40]], rotation=90, fontsize=7)
    ax.set_ylabel("training fold"); ax.set_title("NCA feature weights per fold (40 largest, mean-normalized to 0.05)")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(OUT / "r5v_cls_nca_heatmap.png", dpi=120); plt.close(fig)
    lines.append(f"[cls] NCA weights: top 8 by mean {[(n, round(float(t), 3)) for n, t in zip(names[order[:8]], theta.mean(0)[order[:8]])]}")
    lines.append(f"[cls]   fold-to-fold coefficient of variation: median {np.median(cv):.2f}, top-20 features {np.median(cv[order[:20]]):.2f}, "
                 f"bottom-20 {np.median(cv[order[-20:]]):.2f}")

    # 2. embedding of the NCA metric space (PCA) coloured by label, mistakes marked
    th = theta.mean(0)
    E = PCA(2, random_state=0).fit_transform(Z * np.sqrt(th / th.mean()))
    wrong = np.abs(y - p5) > 0.5
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for lab, c in ((0, C0), (1, C1)):
        m = y == lab
        axes[0].scatter(E[m, 0], E[m, 1], s=3, alpha=0.25, c=c, label=["legitimate", "phishing"][lab])
    axes[0].scatter(E[wrong, 0], E[wrong, 1], s=18, facecolors="none", edgecolors="k", lw=0.6, label="OOF mistake (|y - p| > 0.5)")
    axes[0].legend(markerscale=3, fontsize=8); axes[0].set_title("NCA-weighted raw space, PCA projection")
    hb = axes[1].hexbin(E[:, 0], E[:, 1], C=np.abs(y - p5), gridsize=45, reduce_C_function=np.mean, cmap="magma", mincnt=3)
    fig.colorbar(hb, ax=axes[1], label="mean |y - p| (OOF)"); axes[1].set_title("where the errors are (hexbin of |y - p|)")
    fig.tight_layout(); fig.savefig(OUT / "r5v_cls_embedding.png", dpi=120); plt.close(fig)
    lines.append(f"[cls] OOF mistakes at 0.5: {int(wrong.sum())} rows ({wrong.mean():.3%}); against the indeks_google direction: "
                 f"{np.mean(((tr.indeks_google == 1) & (y == 0) | (tr.indeks_google == 0) & (y == 1)).values[wrong]):.2f} of them")

    # 3. local density vs error (hexbin + binned mean)
    Zs = Z * np.sqrt(th)
    D, I = nn(Zs, Zs, k=11)
    dnn = D[:, 1]
    agree = (y[I[:, 1:]] == y[:, None]).mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    hb = axes[0].hexbin(np.log(dnn + 1e-3), np.abs(y - p5), gridsize=40, bins="log", cmap="Blues")
    q = np.quantile(dnn, np.linspace(0, 1, 11))
    mids, means = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (dnn >= lo) & (dnn <= hi)
        mids.append(np.log(np.median(dnn[m]) + 1e-3)); means.append(np.abs(y - p5)[m].mean())
    axes[0].plot(mids, means, "o-", c=C1, label="decile mean"); axes[0].legend()
    axes[0].set_xlabel("log distance to the nearest training row (NCA metric)"); axes[0].set_ylabel("|y - p| (OOF)")
    axes[0].set_title("error vs local density")
    for lab, c in ((0, C0), (1, C1)):
        axes[1].hist(agree[y == lab], bins=11, range=(0, 1), alpha=0.6, color=c, label=["legitimate", "phishing"][lab], density=True)
    axes[1].set_xlabel("share of the 10 nearest rows with the same label"); axes[1].legend(); axes[1].set_title("neighbourhood purity")
    fig.colorbar(hb, ax=axes[0]); fig.tight_layout(); fig.savefig(OUT / "r5v_cls_density.png", dpi=120); plt.close(fig)
    dq = np.quantile(dnn, [0, .25, .5, .75, 1])
    lines.append("[cls] OOF AUC by nearest-neighbour distance quartile (NCA metric): " + ", ".join(
        f"{lo:.2f}-{hi:.2f}: {roc_auc_score(y[m], d5[m]):.4f}" for lo, hi in zip(dq[:-1], dq[1:]) for m in [(dnn >= lo) & (dnn <= hi)]))
    lines.append(f"[cls] rows whose 10 nearest rows mostly carry the other label (purity < 0.3): {int((agree < 0.3).sum())}, "
                 f"OOF |y - p| there {np.abs(y - p5)[agree < 0.3].mean():.3f} vs {np.abs(y - p5)[agree >= 0.3].mean():.3f}")

    # 4. ROC curves per segment, round 4 (dashed) vs round 5 (solid)
    segs = {"indeks_google = 1": tr.indeks_google.values == 1, "indeks_google = 0": tr.indeks_google.values == 0,
            "any NaN": tr.isna().any(axis=1).values, "jumlah_hyperlink = 0": tr.jumlah_hyperlink.values == 0}
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for (nm, m), c in zip(segs.items(), (C0, C1, "#16A34A", "#9333EA")):
        for p, ls, tag in ((p4, "--", "r4"), (d5, "-", "r5")):
            fpr, tpr, _ = roc_curve(y[m], p[m])
            ax.plot(fpr, tpr, ls, c=c, lw=1.2, label=f"{nm} {tag} AUC {roc_auc_score(y[m], p[m]):.4f}")
        lines.append(f"[cls] segment {nm}: n {m.sum()}, AUC r4 {roc_auc_score(y[m], p4[m]):.4f} -> r5 {roc_auc_score(y[m], d5[m]):.4f}")
    ax.set_xlim(0, 0.2); ax.set_ylim(0.8, 1.0); ax.set_xlabel("false positive rate (zoom)"); ax.set_ylabel("true positive rate")
    ax.legend(fontsize=7); ax.set_title("ROC per segment, round 4 LR (dashed) vs round 5 SVM (solid)")
    fig.tight_layout(); fig.savefig(OUT / "r5v_cls_roc_segments.png", dpi=120); plt.close(fig)

    # 5. which rows moved: r4 vs r5 rank, and the reliability diagram of the round 5 scores
    r4r, r5r = pd.Series(p4).rank(pct=True).values, pd.Series(d5).rank(pct=True).values
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for lab, c in ((0, C0), (1, C1)):
        m = y == lab
        axes[0].scatter(r4r[m], r5r[m], s=3, alpha=0.3, c=c, label=["legitimate", "phishing"][lab])
    axes[0].plot([0, 1], [0, 1], c=GREY, lw=0.8); axes[0].legend(markerscale=4)
    axes[0].set_xlabel("rank of the round 4 OOF score"); axes[0].set_ylabel("rank of the round 5 OOF score")
    axes[0].set_title("rows the kernel moved")
    bins = np.quantile(p5, np.linspace(0, 1, 16))
    idx = np.clip(np.searchsorted(bins, p5, side="right") - 1, 0, 14)
    axes[1].plot([0, 1], [0, 1], c=GREY, lw=0.8)
    axes[1].plot([p5[idx == b].mean() for b in range(15)], [y[idx == b].mean() for b in range(15)], "o-", c=C1)
    axes[1].set_xlabel("mean predicted probability (OOF, Platt on OOF)"); axes[1].set_ylabel("observed phishing rate")
    axes[1].set_title("reliability (15 quantile bins)")
    fig.tight_layout(); fig.savefig(OUT / "r5v_cls_moved.png", dpi=120); plt.close(fig)
    up = (r5r - r4r) * np.where(y == 1, 1, -1)  # > 0: the row moved in the right direction
    lines.append(f"[cls] rank moves in the right direction: {np.mean(up > 0.05):.3f} of rows by > 5 points, wrong direction "
                 f"{np.mean(up < -0.05):.3f}; right-direction share among rows against the indeks_google direction "
                 f"{np.mean(up[((tr.indeks_google == 1) & (y == 0) | (tr.indeks_google == 0) & (y == 1)).values] > 0):.3f}")

    # 6. ICE curves of the round 5 decision function for the 4 largest NCA weights (one training fold, 400 rows)
    from src.kaggle import exp_cls
    from src.kaggle.submit import svc_matrices
    from src.kaggle.svm import SVC
    sp = make_splits("cls", X, y)[0]
    trn = np.random.default_rng(0).choice(sp[0], 3000, replace=False)
    cfg = dict(model="svc", preps={"pb": exp_cls.PB, "z": dict(impute="pattern")}, C=0.01,
               blocks=[("pb", dict(kind="linear")), ("z", dict(kind="ard", gamma=0.05, weight=300.0, sel="raw")),
                       ("pb", dict(kind="rbf", gamma=0.004, weight=100.0))])
    preps, blocks, Xa, _ = svc_matrices(cfg, X.iloc[trn], y[trn], [])
    blocks[1]["theta"] = th / th.mean() * 0.05
    m = SVC(C=0.01, blocks=blocks, dtype=np.float32, platt=False).fit(Xa, y[trn])
    va = np.random.default_rng(1).choice(sp[1], 300, replace=False)
    feats = [n for n in names[order] if X[n].nunique() > 10][:4]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, ft in zip(axes, feats):
        grid = np.quantile(X[ft].dropna(), np.linspace(0.02, 0.98, 25))
        curves = []
        for g in grid:
            Xg = X.iloc[va].copy(); Xg[ft] = g
            curves.append(m.decision_function(np.hstack([preps[k].transform(Xg) for k in ("pb", "z")])))
        C = np.array(curves).T
        for row, lab in zip(C[:120], y[va][:120]):
            ax.plot(grid, row, c=C1 if lab else C0, alpha=0.15, lw=0.7)
        ax.plot(grid, C.mean(0), c="k", lw=2.2, label="partial dependence")
        ax.set_title(ft, fontsize=10); ax.set_xscale("symlog" if X[ft].max() > 100 else "linear"); ax.set_xlabel("value")
    axes[0].set_ylabel("SVM decision value"); axes[0].legend(fontsize=8)
    fig.suptitle("ICE curves (red phishing, blue legitimate) and partial dependence of the round 5 SVM")
    fig.tight_layout(); fig.savefig(OUT / "r5v_cls_ice.png", dpi=120); plt.close(fig)
    lines.append(f"[cls] ICE features (largest NCA weights with > 10 values): {feats}")


def reg(lines):
    tr = pd.read_csv(DATA["reg"] / "train.csv", dtype={"id": str})
    f = np.load(OUT / "oof_r4_reg.npz", allow_pickle=True)
    y = f["y"].astype(float)
    lat = f["oof"].mean(1)
    seg = ((tr.posisi_utama == "Kiper") | tr.posisi_utama.isna()).values
    pred = np.clip(np.where(seg, rounded_mean(lat, 0.26), rounded_mean(lat, 0.21)), 47, 91)
    res, res0 = y - pred, y - lat
    grp = tr.posisi_utama.map(POS_GROUP).fillna("missing").values

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    # rounding curve before / after the rounded-mean prediction
    fr = lat - np.floor(lat)
    b = np.minimum((fr * 20).astype(int), 19)
    for r, c, tag in ((res0, GREY, "linear prediction"), (res, C1, "rounded mean")):
        mu = np.array([r[b == i].mean() for i in range(20)])
        se = np.array([r[b == i].std() / np.sqrt((b == i).sum()) for i in range(20)])
        x = (np.arange(20) + 0.5) / 20
        axes[0, 0].plot(x, mu, "o-", c=c, label=tag); axes[0, 0].fill_between(x, mu - 2 * se, mu + 2 * se, color=c, alpha=0.15)
    axes[0, 0].axhline(0, c="k", lw=0.6); axes[0, 0].legend()
    axes[0, 0].set_xlabel("fractional part of the latent prediction"); axes[0, 0].set_ylabel("mean residual y - prediction")
    axes[0, 0].set_title("rounding structure, before and after (OOF, ±2 SE band)")
    # residual violins per position group
    groups = sorted(set(grp), key=lambda g: -np.mean(res[grp == g] ** 2))
    axes[0, 1].violinplot([res[grp == g] for g in groups], showmedians=True)
    axes[0, 1].set_xticks(range(1, len(groups) + 1), groups); axes[0, 1].set_ylim(-2, 2)
    axes[0, 1].set_title("residual by position group (sorted by MSE)")
    # predicted vs actual hexbin
    hb = axes[1, 0].hexbin(pred, y, gridsize=60, bins="log", cmap="viridis")
    axes[1, 0].plot([47, 91], [47, 91], c=C1, lw=0.8); axes[1, 0].set_xlabel("prediction (OOF)"); axes[1, 0].set_ylabel("target")
    axes[1, 0].set_title("prediction vs target"); fig.colorbar(hb, ax=axes[1, 0])
    # Q-Q plot of the residuals
    (osm, osr), (slope, icpt, rr) = stats.probplot(res, dist="norm")
    axes[1, 1].plot(osm, osr, ".", ms=2, c=C0); axes[1, 1].plot(osm, slope * osm + icpt, c=C1, lw=0.8)
    axes[1, 1].set_title(f"Q-Q plot of the residuals vs normal (r = {rr:.3f})"); axes[1, 1].set_xlabel("normal quantile")
    fig.tight_layout(); fig.savefig(OUT / "r5v_reg_residuals.png", dpi=120); plt.close(fig)
    amp0 = np.ptp([res0[b == i].mean() for i in range(20)])
    amp1 = np.ptp([res[b == i].mean() for i in range(20)])
    lines.append(f"[reg] rounding curve amplitude (max - min of the binned mean residual): linear {amp0:.3f} -> rounded mean {amp1:.3f}")
    lines.append("[reg] RMSE by position group: " + ", ".join(f"{g} {np.sqrt(np.mean(res[grp == g] ** 2)):.3f}" for g in groups))
    lines.append(f"[reg] residual kurtosis {stats.kurtosis(res):.2f}, skew {stats.skew(res):.3f}; |res| > 1: {np.mean(np.abs(res) > 1):.4f}")

    # potential minus rating by age (hexbin + quantile lines) and money vs rating
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    gap = tr.potensi - y
    hb = axes[0].hexbin(tr.usia, gap, gridsize=(26, 40), bins="log", cmap="Greens")
    ages = np.arange(17, 40)
    for qq, ls in ((0.1, ":"), (0.5, "-"), (0.9, ":")):
        axes[0].plot(ages, [np.quantile(gap[tr.usia == a], qq) if (tr.usia == a).sum() > 20 else np.nan for a in ages], ls, c="k")
    axes[0].axhline(0, c=C1, lw=0.8); axes[0].set_xlabel("age"); axes[0].set_ylabel("potensi - target")
    axes[0].set_title("potential minus rating by age (10/50/90% lines)"); fig.colorbar(hb, ax=axes[0])
    m = tr.nilai_pasar.notna() & (tr.nilai_pasar > 0)
    axes[1].scatter(np.log10(tr.nilai_pasar[m]), y[m], s=2, c=tr.usia[m], cmap="coolwarm", alpha=0.4)
    axes[1].set_xlabel("log10 market value"); axes[1].set_ylabel("target"); axes[1].set_title("market value vs rating (colour = age)")
    fig.tight_layout(); fig.savefig(OUT / "r5v_reg_potential_money.png", dpi=120); plt.close(fig)
    old = tr.usia >= 31
    lines.append(f"[reg] age >= 31: potensi == target in {np.mean(gap[old] == 0):.3f}, |potensi - target| <= 1 in {np.mean(np.abs(gap[old]) <= 1):.3f}, "
                 f"OOF RMSE there {np.sqrt(np.mean(res[old.values] ** 2)):.3f} vs {np.sqrt(np.mean(res[~old.values] ** 2)):.3f}")


if __name__ == "__main__":
    lines = []
    reg(lines)
    cls(lines)
    (OUT / "r5v_findings.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
