"""Round 5 EDA: sentinel, jitter, and range audit of both datasets (train and test are only described, nothing fitted).

Run: python -m src.kaggle.eda5_noise
Writes output/eda/r5_noise_<task>.csv (one row per column) and r5_noise.png (fractional parts of jittered columns),
and prints the findings that feed the preprocessing decisions in the round 5 logs.
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.kaggle.cv import DATA, ROOT

OUT = ROOT / "output" / "eda"


def profile(tr, te):
    rows = []
    for c in tr.columns:
        if c in ("id", "target") or not pd.api.types.is_numeric_dtype(tr[c]):
            continue
        v, w = tr[c].dropna().values, te[c].dropna().values
        frac = np.abs(v - np.round(v))
        nonint = frac > 1e-9
        rows.append(dict(
            col=c, nunique=len(np.unique(v)), nan_tr=int(tr[c].isna().sum()), nan_te=int(te[c].isna().sum()),
            min=v.min(), max=v.max(), te_min=w.min(), te_max=w.max(),
            share_nonint=nonint.mean(),
            # jitter: a value within 0.05 of an integer but not equal to it
            share_near_int=((frac > 1e-9) & (frac < 0.05)).mean(),
            mode_share=pd.Series(v).value_counts(normalize=True).iloc[0], mode=pd.Series(v).mode().iloc[0],
            neg1_tr=int((v == -1).sum()), neg1_te=int((w == -1).sum()), zero_tr=int((v == 0).sum()),
            over1_ratio=int(((v > 1) & c.startswith("rasio")).sum()),
        ))
    return pd.DataFrame(rows)


def main():
    lines, figs = [], []
    for task in ("cls", "reg"):
        tr = pd.read_csv(DATA[task] / "train.csv", dtype={"id": str})
        te = pd.read_csv(DATA[task] / "test.csv", dtype={"id": str})
        P = profile(tr, te)
        P.to_csv(OUT / f"r5_noise_{task}.csv", index=False)
        lines.append(f"[{task}] columns with non-integer values: {int((P.share_nonint > 0).sum())} of {len(P)}")
        jit = P[(P.share_near_int > 0.01) & (P.share_nonint < 0.9)]
        lines.append(f"[{task}] jitter candidates (>1% of values within 0.05 of an integer but not on it, mostly integer):")
        for _, r in jit.iterrows():
            lines.append(f"   {r.col}: nonint {r.share_nonint:.3f}, near-int {r.share_near_int:.3f}, range {r['min']:.4g}..{r['max']:.4g}")
            figs.append((task, r.col, tr[r.col].dropna().values))
        rat = P[P.over1_ratio > 0]
        for _, r in rat.iterrows():
            lines.append(f"[{task}] ratio column above 1: {r.col} {r.over1_ratio} rows, max {r['max']:.4f}")
        spikes = P[(P.mode_share > 0.3) & (P["nunique"] > 2)]
        lines.append(f"[{task}] value spikes (mode > 30% of rows, non-binary): "
                     + ", ".join(f"{r.col}={r['mode']:g} ({r.mode_share:.2f})" for _, r in spikes.iterrows()))
        rng = P[(P.te_min < P["min"]) | (P.te_max > P["max"])]
        lines.append(f"[{task}] test values outside the train range: "
                     + ", ".join(f"{r.col} [{r.te_min:.4g},{r.te_max:.4g}] vs [{r['min']:.4g},{r['max']:.4g}]" for _, r in rng.iterrows()))
        if task == "cls":
            # ratio columns: share of exact 0 and 1, and rows where the internal + external hyperlink shares do not sum to 1
            s = tr["rasio_hyperlink_internal"] + tr["rasio_hyperlink_eksternal"]
            lines.append(f"[cls] internal + external hyperlink share: = 1 in {np.isclose(s, 1).mean():.3f}, "
                         f"= 0 in {np.isclose(s, 0).mean():.3f}, other {(~np.isclose(s, 1) & ~np.isclose(s, 0)).mean():.3f}")
            hl0 = tr["jumlah_hyperlink"] == 0
            lines.append(f"[cls] jumlah_hyperlink = 0: {int(hl0.sum())} rows, phishing rate {tr.target[hl0].mean():.3f} "
                         f"(else {tr.target[~hl0].mean():.3f})")
            # columns that are functions of others: url length vs word lengths
            d = tr["panjang_url"] - tr["panjang_kata_mentah"]
            lines.append(f"[cls] panjang_url - panjang_kata_mentah: min {d.min():.0f}, median {d.median():.0f}, negative {int((d < 0).sum())}")
        else:
            y = tr["target"].values
            lines.append(f"[reg] target integer: {np.all(y == np.round(y))}; potensi >= target in {(tr.potensi >= y).mean():.4f} of rows; "
                         f"potensi < target rows: {int((tr.potensi < y).sum())}")
            gk = tr["posisi_utama"] == "Kiper"
            att = ["reaksi", "ketenangan", "kiper_refleks", "kiper_menyelam"]
            lines.append("[reg] mean attribute GK / non-GK: " + ", ".join(
                f"{a} {tr.loc[gk, a].mean():.1f}/{tr.loc[~gk & tr.posisi_utama.notna(), a].mean():.1f}" for a in att))
            ll = tr["level_liga"].dropna()
            lines.append(f"[reg] level_liga distance to nearest integer: median {np.median(np.abs(ll - ll.round())):.4f}, "
                         f"max {np.abs(ll - ll.round()).max():.4f}")
            for m in ("nilai_pasar", "gaji", "klausul_pelepasan"):
                v = tr[m].dropna()
                lines.append(f"[reg] {m}: share multiple of 1000 {(v % 1000 == 0).mean():.3f}, of 5000 {(v % 5000 == 0).mean():.3f}")
            # release clause / market value ratio (a fixed multiplier per league in the original game data)
            r = (tr["klausul_pelepasan"] / tr["nilai_pasar"]).replace([np.inf, -np.inf], np.nan).dropna()
            lines.append(f"[reg] release clause / market value: quantiles 5/25/50/75/95% "
                         + " ".join(f"{q:.3f}" for q in np.quantile(r, [.05, .25, .5, .75, .95])))
    n = len(figs)
    if n:
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 3))
        for ax, (task, col, v) in zip(np.atleast_1d(axes), figs):
            ax.hist(v - np.round(v), bins=80, color="#4C72B0")
            ax.set_title(f"{task}: {col}", fontsize=9)
            ax.set_xlabel("value - nearest integer")
        fig.tight_layout()
        fig.savefig(OUT / "r5_noise.png", dpi=120)
    (OUT / "r5_noise.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
