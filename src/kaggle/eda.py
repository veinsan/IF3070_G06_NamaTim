"""EDA for both Kaggle tasks. Writes numbers to output/eda/*.txt|csv and figures to output/eda/*.png.

Run: python -m src.kaggle.eda
Test features are only read to measure train/test shift; nothing is fitted on them.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "eda"
C_DIR = ROOT / "data" / "t2-if3070-c-2026-2027"
R_DIR = ROOT / "data" / "t2-if3070-r-2026-2027"


def ks_stat(a, b):
    """Two-sample Kolmogorov-Smirnov statistic (max CDF gap), NaN dropped."""
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a)
                               - np.searchsorted(b, grid, "right") / len(b))))


def classification(lines):
    tr = pd.read_csv(C_DIR / "train.csv", dtype={"id": str})
    te = pd.read_csv(C_DIR / "test.csv", dtype={"id": str})
    feats = [c for c in tr.columns if c not in ("id", "target")]
    y = tr["target"].values
    lines.append(f"[C] train {tr.shape} test {te.shape} pos_rate {y.mean():.4f}")

    rows = []
    for c in feats:
        x = tr[c].values.astype(float)
        m = ~np.isnan(x)
        auc = roc_auc_score(y[m], x[m]) if np.unique(x[m]).size > 1 else 0.5
        xt = te[c].values.astype(float)
        rows.append(dict(
            feature=c, nunique=int(tr[c].nunique()), nan_tr=int((~m).sum()), nan_te=int(np.isnan(xt).sum()),
            neg1_tr=int((x == -1).sum()), min=np.nanmin(x), median=np.nanmedian(x), max=np.nanmax(x),
            skew=float(pd.Series(x).skew()), auc_uni=auc, auc_abs=max(auc, 1 - auc),
            ks_shift=ks_stat(x, xt), mean_tr=np.nanmean(x), mean_te=np.nanmean(xt),
            nan_rate_pos=float(np.isnan(x[y == 1]).mean()), nan_rate_neg=float(np.isnan(x[y == 0]).mean()),
        ))
    prof = pd.DataFrame(rows).sort_values("auc_abs", ascending=False)
    prof.to_csv(OUT / "cls_feature_profile.csv", index=False)
    lines.append("[C] top 15 univariate |AUC|:\n" + prof.head(15)[["feature", "auc_uni", "nan_tr", "skew"]].to_string(index=False))
    lines.append("[C] top 10 KS shift train vs test:\n" + prof.sort_values("ks_shift", ascending=False).head(10)[["feature", "ks_shift", "mean_tr", "mean_te"]].to_string(index=False))
    nan_cols = prof[prof.nan_tr > 0]
    lines.append("[C] NaN rate by class (is missingness informative?):\n" + nan_cols[["feature", "nan_tr", "nan_rate_pos", "nan_rate_neg"]].to_string(index=False))
    lines.append(f"[C] rows with any NaN: train {tr[feats].isna().any(axis=1).sum()}, test {te[feats].isna().any(axis=1).sum()}")

    # -1 sentinel vs target
    for c in ["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web", "peringkat_halaman"]:
        s = tr[c] == -1
        lines.append(f"[C] {c}: -1 rows {s.sum()}, pos rate when -1 {y[s].mean() if s.any() else float('nan'):.3f}, else {y[~s].mean():.3f}, zero rows {(tr[c]==0).sum()}")

    # duplicates / label conflicts on features (NaN-aware via fillna sentinel)
    key = tr[feats].fillna(-999).round(6).astype(str).agg("|".join, axis=1)
    g = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"].agg(["size", "nunique", "mean"])
    dup_rows = int(g.loc[g["size"] > 1, "size"].sum())
    conflict_rows = int(g.loc[g["nunique"] > 1, "size"].sum())
    lines.append(f"[C] exact feature duplicates: {dup_rows} rows in {int((g['size']>1).sum())} groups; label-conflict rows {conflict_rows}")
    # near duplicates: same URL-structure block (first 37 cols) only
    url_cols = feats[:37]
    key2 = tr[url_cols].fillna(-999).round(6).astype(str).agg("|".join, axis=1)
    g2 = pd.DataFrame({"k": key2, "y": y}).groupby("k")["y"].agg(["size", "nunique"])
    lines.append(f"[C] near-dup (URL block only): {int(g2.loc[g2['size']>1,'size'].sum())} rows, conflicts {int(g2.loc[g2['nunique']>1,'size'].sum())}")
    tekey = te[feats].fillna(-999).round(6).astype(str).agg("|".join, axis=1)
    lines.append(f"[C] test rows whose full feature vector appears in train: {int(tekey.isin(set(key)).sum())}")

    # figures: top-12 feature distributions by class (log1p for skewed)
    top = prof.head(12)["feature"].tolist()
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, c in zip(axes.ravel(), top):
        x = tr[c].astype(float)
        if x.max() > 50 and x.min() >= -1:
            x = np.log1p(x.clip(lower=0)); ttl = f"log1p({c})"
        else:
            ttl = c
        for cls, col in [(0, "#16A34A"), (1, "#DC2626")]:
            ax.hist(x[y == cls].dropna(), bins=40, alpha=.5, color=col, density=True, label=str(cls))
        ax.set_title(ttl, fontsize=9)
    axes[0, 0].legend(title="target")
    fig.suptitle("Classification: top univariate features by class (1 = phishing)")
    fig.tight_layout(); fig.savefig(OUT / "cls_top_features.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sh = prof.sort_values("ks_shift", ascending=False).head(20)
    ax.barh(sh.feature[::-1], sh.ks_shift[::-1], color="#64748B"); ax.set_xlabel("KS statistic train vs test")
    ax.set_title("Classification: train/test shift"); fig.tight_layout(); fig.savefig(OUT / "cls_shift.png", dpi=110); plt.close(fig)

    num = tr[feats].astype(float)
    corr = num.corr().abs()
    hi = [(a, b, corr.loc[a, b]) for i, a in enumerate(feats) for b in feats[i + 1:] if corr.loc[a, b] > 0.9]
    lines.append("[C] |corr|>0.9 pairs: " + "; ".join(f"{a}~{b}:{v:.2f}" for a, b, v in hi))


def regression(lines):
    tr = pd.read_csv(R_DIR / "train.csv", dtype={"id": str})
    te = pd.read_csv(R_DIR / "test.csv", dtype={"id": str})
    y = tr["target"].values
    cats = ["posisi_utama", "kaki_dominan", "tipe_badan"]
    nums = [c for c in tr.columns if c not in cats + ["id", "target"]]
    lines.append(f"[R] train {tr.shape} test {te.shape} target mean {y.mean():.3f} std {y.std():.3f} min {y.min()} max {y.max()}")
    rows = []
    for c in nums:
        x = tr[c].values.astype(float); xt = te[c].values.astype(float); m = ~np.isnan(x)
        rows.append(dict(feature=c, nan_tr=int((~m).sum()), nan_te=int(np.isnan(xt).sum()), min=np.nanmin(x),
                         max=np.nanmax(x), skew=float(pd.Series(x).skew()), r=np.corrcoef(x[m], y[m])[0, 1],
                         r_log=np.corrcoef(np.log1p(np.clip(x[m], 0, None)), y[m])[0, 1], ks_shift=ks_stat(x, xt)))
    prof = pd.DataFrame(rows).sort_values("r", key=abs, ascending=False)
    prof.to_csv(OUT / "reg_feature_profile.csv", index=False)
    lines.append("[R] numeric features by |r| with target:\n" + prof[["feature", "r", "r_log", "nan_tr", "skew", "ks_shift"]].to_string(index=False))
    for c in cats:
        s = tr.groupby(tr[c].fillna("NaN"))["target"].agg(["size", "mean", "std"]).sort_values("mean")
        lines.append(f"[R] target by {c}:\n{s.round(2).to_string()}")
        lines.append(f"[R] {c} test counts: {te[c].fillna('NaN').value_counts().to_dict()}")
    lv = tr["level_liga"]
    lines.append(f"[R] level_liga rounded counts train {lv.round().value_counts().to_dict()} test {te['level_liga'].round().value_counts().to_dict()}")
    lines.append(f"[R] level_liga max |x-round(x)|: {np.nanmax(np.abs(lv - lv.round())):.4f}")
    lines.append("[R] target by rounded level_liga:\n" + tr.groupby(lv.round())["target"].agg(["size", "mean"]).round(2).to_string())
    # kiper vs non-kiper correlations
    gk = tr["posisi_utama"] == "Kiper"
    gk_proxy = tr[["kiper_menyelam", "kiper_menangkap", "kiper_refleks"]].mean(axis=1) > 40
    lines.append(f"[R] Kiper rows {gk.sum()}, gk-attr proxy>40 rows {gk_proxy.sum()}, agree {(gk == gk_proxy)[tr['posisi_utama'].notna()].mean():.4f}")
    lines.append(f"[R] posisi NaN rows with gk proxy: {(gk_proxy & tr['posisi_utama'].isna()).sum()}")
    for name, mask in [("GK", gk_proxy), ("outfield", ~gk_proxy)]:
        sub = tr[mask]
        rr = {c: np.corrcoef(sub[c].fillna(sub[c].median()), sub["target"])[0, 1] for c in nums}
        top = sorted(rr.items(), key=lambda kv: -abs(kv[1]))[:12]
        lines.append(f"[R] {name} n={mask.sum()} top r: " + ", ".join(f"{k}:{v:.2f}" for k, v in top))
    # residual-from-reaksi structure: target - reaksi
    lines.append(f"[R] corr(potensi-target, usia): {np.corrcoef((tr['potensi']-tr['target']), tr['usia'])[0,1]:.3f}; target==potensi share {(tr['potensi']==tr['target']).mean():.3f}; target<=potensi share {(tr['target']<=tr['potensi']).mean():.3f}")
    lines.append(f"[R] money zeros: nilai_pasar {(tr.nilai_pasar==0).sum()}, gaji {(tr.gaji==0).sum()}, klausul {(tr.klausul_pelepasan==0).sum()}")
    lines.append(f"[R] duplicates (features): {tr.drop(columns=['id','target']).duplicated().sum()}")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, c in zip(axes.ravel(), ["reaksi", "potensi", "ketenangan", "nilai_pasar", "gaji", "klausul_pelepasan", "usia", "level_liga"]):
        x = tr[c].astype(float)
        if c in ("nilai_pasar", "gaji", "klausul_pelepasan"):
            x = np.log1p(x); c = f"log1p({c})"
        ax.scatter(x, y, s=2, alpha=.25, c=np.where(gk_proxy, "#F97316", "#2563EB"))
        ax.set_title(c); ax.set_ylabel("target")
    fig.suptitle("Regression: target vs key features (orange = goalkeeper by GK attributes)")
    fig.tight_layout(); fig.savefig(OUT / "reg_key_scatter.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y, bins=np.arange(46.5, 92.5), color="#2563EB"); ax.set_title("Regression target distribution"); ax.set_xlabel("rating")
    fig.tight_layout(); fig.savefig(OUT / "reg_target_hist.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    # file output only; set here and not at import, so a notebook that imports ks_stat keeps its inline plots
    matplotlib.use("Agg")
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    classification(lines)
    regression(lines)
    (OUT / "eda_summary.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print("\n\n".join(lines))
