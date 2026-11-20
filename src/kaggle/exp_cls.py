"""Classification experiments. Run: python -m src.kaggle.exp_cls <group> [<group> ...]
Each run appends to output/experiments/classification_results.jsonl. The narrative log is
output/experiments/classification_log.md."""
import sys

import numpy as np
import pandas as pd

from src.kaggle.cv import DATA, log_result, repeated_cv
from src.kaggle.models import C45Tree, LogisticRegressionGD, NaiveBayes
from src.kaggle.prep import ClsPrep

MODELS = {"lr": LogisticRegressionGD, "nb": NaiveBayes, "c45": C45Tree}
TREE_PREP = dict(impute="none", log=False, scale=False, nan_ind=False)
NB_BIN_PREP = dict(impute="none", nan_ind=False, bins_only=True, bins_mode="ordinal")


def load():
    tr = pd.read_csv(DATA["cls"] / "train.csv", dtype={"id": str})
    return tr.drop(columns=["target"]), tr["target"].values


def drop_conflicts(df, y):
    """Drop training rows whose URL-structure block (first 37 features) repeats with different labels."""
    feats = [c for c in df.columns if c != "id"][:37]
    key = df[feats].fillna(-999).round(6).astype(str).agg("|".join, axis=1).values
    g = pd.Series(y).groupby(key).transform("nunique").values
    keep = g == 1
    return df[keep], y[keep]


def make_fp(prep_cfg, model, kw, clean=False):
    def fp(dtr, ytr, dfs):
        if clean:
            dtr, ytr = drop_conflicts(dtr, ytr)
        prep = ClsPrep(**prep_cfg).fit(dtr, ytr)
        mkw = dict(kw)
        Xtr = prep.transform(dtr)
        if mkw.get("categorical_features") == "all":
            mkw["categorical_features"] = list(range(Xtr.shape[1]))
        if "block_l1" in mkw:
            # elastic net with an L1 share per block ({'pair': 0.5}), every other block stays pure L2
            share = mkw.pop("block_l1")
            mkw.update(penalty="elasticnet", l1_ratio=np.array([share.get(k, 0.0) for k in prep.kinds_]))
        m = MODELS[model](**mkw).fit(Xtr, ytr)
        return [m.predict_proba(prep.transform(d))[:, 1] for d in dfs]
    return fp


def run(exps):
    df, y = load()
    out = []
    for name, hyp, prep_cfg, model, kw, *opt in exps:
        res = repeated_cv("cls", df, y, make_fp(prep_cfg, model, kw, *opt))
        log_result("cls", name, hyp, dict(prep=prep_cfg, model=model, kw=kw), res)
        out.append((name, res))
    return out


BEST_CLS = dict(bins=32, bins_mode="thermo", pairs_topk=15)
LR = lambda **kw: dict(penalty="l2", alpha=1e-4, n_iter=3000, **kw)
TH10 = dict(bins=32, bins_mode="thermo", bins_min_unique=10)  # round 2 base: thermometer incl. low-cardinality columns
SPA = dict(TH10, split_by="indeks_google", split_what="thermo")  # round 2 best: additive + index-specific shapes
B3 = dict(SPA, impute="pattern", pairs_score=30, block_scale={"pair": 0.35})  # round 3 best
L2C = lambda a, **kw: dict(penalty="l2", alpha=a, n_iter=20000, **kw)  # converged L2 LR (round 2)
P150 = dict(B3, pairs2_pool="thr", pairs2_k=150, block_scale={"pair": 0.35, "pair2": 0.35})  # round 4 best
PA5 = dict(P150, pairs_alpha=5e-3)  # + smoother residuals (alpha 5e-3) for both score-test stages
PB = dict(PA5, pairs2_k=200)  # + 200 bit x column products (real once the residuals are smoother)

GROUPS = {
    "baseline": [
        ("lr_raw_scaled", "plain scaled LR baseline, no log", dict(log=False), "lr", LR()),
        ("lr_log", "log1p of skewed cols helps LR", dict(), "lr", LR()),
        ("nb_gauss_raw", "Gaussian NB baseline", dict(log=False, nan_ind=False, impute="none", scale=False), "nb", {}),
        ("nb_gauss_log", "log makes features more Gaussian", dict(nan_ind=False, impute="none"), "nb", {}),
        ("nb_bins10", "discretized NB, 10 quantile bins", dict(NB_BIN_PREP, bins=10), "nb", {"categorical_features": "all"}),
        ("c45_default", "C4.5 pruned cf=.25 laplace", TREE_PREP, "c45", {}),
        ("c45_unpruned", "C4.4: no pruning + laplace ranks better", TREE_PREP, "c45", dict(pruning=False)),
    ],
    "lr1": [
        ("lr_alpha1e-3", "stronger L2", dict(), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_alpha1e-5", "weaker L2", dict(), "lr", {**LR(), "alpha": 1e-5}),
        ("lr_nopen", "no penalty", dict(), "lr", {**LR(), "penalty": None}),
        ("lr_no_nanind", "NaN indicators carry no signal (EDA rates equal)", dict(nan_ind=False), "lr", LR()),
        ("lr_sentinel_keep", "-1 as value instead of NaN", dict(sentinel="keep"), "lr", LR()),
        ("lr_clip001", "winsorize 0.1%/99.9% after log", dict(clip=0.001), "lr", LR()),
        ("lr_logskew0.5", "log more columns", dict(log_skew=0.5), "lr", LR()),
        ("lr_bins5", "GAM-like: raw + 5 quantile-bin one-hots", dict(bins=5), "lr", LR()),
        ("lr_bins10", "GAM-like: raw + 10 bins", dict(bins=10), "lr", LR()),
        ("lr_bins10_a1e-3", "10 bins, more L2 for the extra params", dict(bins=10), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_bins20_a1e-3", "20 bins", dict(bins=20), "lr", {**LR(), "alpha": 1e-3}),
    ],
    "lr2": [
        ("lr_bins10_a3e-3", "bins10 more L2", dict(bins=10), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_bins10_a1e-2", "bins10 much more L2", dict(bins=10), "lr", {**LR(), "alpha": 1e-2}),
        ("lr_bins7_a1e-3", "7 bins", dict(bins=7), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_bins15_a3e-3", "15 bins + more L2", dict(bins=15), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_bins10_only_a1e-3", "bins without raw columns", dict(bins=10, bins_only=True, nan_ind=True), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_bins10_en", "elastic net on bins10", dict(bins=10), "lr", {**LR(), "penalty": "elasticnet", "alpha": 1e-3, "l1_ratio": 0.5}),
        ("lr_bins10_l1", "L1 on bins10", dict(bins=10), "lr", {**LR(), "penalty": "l1", "alpha": 3e-4}),
        ("lr_spl5_a1e-3", "cubic splines 5 knots", dict(spline=5), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_spl8_a1e-3", "cubic splines 8 knots", dict(spline=8), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_spl8_a3e-3", "cubic splines 8 knots more L2", dict(spline=8), "lr", {**LR(), "alpha": 3e-3}),
    ],
    "lr3": [
        ("lr_thermo10_a1e-3", "thermometer 10 bins: L2 = smoothness prior", dict(bins=10, bins_mode="thermo"), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_thermo20_a1e-3", "thermometer 20 bins", dict(bins=20, bins_mode="thermo"), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_thermo20_a3e-3", "thermometer 20 bins more L2", dict(bins=20, bins_mode="thermo"), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_thermo32_a3e-3", "thermometer 32 bins", dict(bins=32, bins_mode="thermo"), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_thermo20_a1e-2", "thermometer 20 bins strong L2", dict(bins=20, bins_mode="thermo"), "lr", {**LR(), "alpha": 1e-2}),
        ("lr_thermo20_en", "thermometer 20 + elastic net (L1 on jumps = piecewise const)", dict(bins=20, bins_mode="thermo"), "lr", {**LR(), "penalty": "elasticnet", "alpha": 2e-3, "l1_ratio": 0.5}),
    ],
    "lr4": [
        ("lr_bins10_pairs8", "GAM + pairwise products of top-8 features", dict(bins=10, pairs_topk=8), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_bins10_pairs15", "GAM + pairs of top-15", dict(bins=10, pairs_topk=15), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_bins10_pairs25_a3e-3", "GAM + pairs of top-25, more L2", dict(bins=10, pairs_topk=25), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_pairs15", "raw + pairs top-15 (no bins)", dict(pairs_topk=15), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_bins10_pca50", "PCA 50 comps on GAM matrix", dict(bins=10, pca=50), "lr", {**LR(), "alpha": 1e-3}),
        ("lr_pca20", "PCA 20 on raw", dict(pca=20), "lr", {**LR(), "alpha": 1e-4}),
        ("lr_pca0.99", "PCA 99% var on raw", dict(pca=0.99), "lr", {**LR(), "alpha": 1e-4}),
    ],
    "lr5": [(f"lr_thermo{b}_a{a:g}", f"thermo grid bins={b} alpha={a:g}", dict(bins=b, bins_mode="thermo"), "lr", {**LR(), "alpha": a})
            for b in (24, 32, 48) for a in (2e-3, 5e-3)] + [
        ("lr_thermo32_pairs15_a3e-3", "thermo32 + pairs top15", dict(bins=32, bins_mode="thermo", pairs_topk=15), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_thermo32_pairs25_a5e-3", "thermo32 + pairs top25 more L2", dict(bins=32, bins_mode="thermo", pairs_topk=25), "lr", {**LR(), "alpha": 5e-3}),
    ],
    "lr6": [(f"lr_thermo32_pairs{k}_a{a:g}", f"pairs grid k={k} alpha={a:g}", dict(bins=32, bins_mode="thermo", pairs_topk=k), "lr", {**LR(), "alpha": a})
            for k in (10, 15, 20) for a in (2e-3, 5e-3)],
    "lr7": [
        ("lr_T32P15_split_google", "indeks_google x all raw: separate slopes for indexed sites", dict(BEST_CLS, split_by="indeks_google"), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_T32P15_sel60", "keep top-60 features (fold-internal univariate AUC)", dict(BEST_CLS, select_topk=60), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_T32P15_sel40", "keep top-40 features", dict(BEST_CLS, select_topk=40), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_T32P15_clean", "drop conflicting near-duplicate rows from training folds", BEST_CLS, "lr", {**LR(), "alpha": 3e-3}, True),
        ("lr_T32P15_no_nanind", "no NaN indicators in the best setting", dict(BEST_CLS, nan_ind=False), "lr", {**LR(), "alpha": 3e-3}),
        ("lr_T32P15_nolog", "log is irrelevant for thermo, check raw part", dict(BEST_CLS, log=False), "lr", {**LR(), "alpha": 3e-3}),
    ],
    "tree_nb": [
        ("c45_leaf5", "larger leaves reduce variance", TREE_PREP, "c45", dict(min_samples_leaf=5, min_samples_split=10)),
        ("c45_leaf10", "leaves >= 10", TREE_PREP, "c45", dict(min_samples_leaf=10, min_samples_split=20)),
        ("c45_leaf20", "leaves >= 20", TREE_PREP, "c45", dict(min_samples_leaf=20, min_samples_split=40)),
        ("c45_cf0.1", "stronger pruning cf=0.10", TREE_PREP, "c45", dict(cf=0.10)),
        ("c45_cf0.5_leaf5", "lighter pruning cf=0.5, leaf 5", TREE_PREP, "c45", dict(cf=0.5, min_samples_leaf=5, min_samples_split=10)),
        ("c45_depth8", "depth limit 8", TREE_PREP, "c45", dict(max_depth=8)),
        ("c45_nomdl", "no MDL threshold correction", TREE_PREP, "c45", dict(mdl_correction=False)),
        ("c45_nolaplace", "raw leaf frequencies", TREE_PREP, "c45", dict(laplace=False)),
        ("c45_sentinel_keep", "-1 kept as value for the tree", dict(TREE_PREP, sentinel="keep"), "c45", {}),
        ("nb_bins5", "NB 5 bins", dict(NB_BIN_PREP, bins=5), "nb", {"categorical_features": "all"}),
        ("nb_bins20", "NB 20 bins", dict(NB_BIN_PREP, bins=20), "nb", {"categorical_features": "all"}),
        ("nb_bins10_a5", "NB 10 bins, Laplace alpha 5", dict(NB_BIN_PREP, bins=10), "nb", {"categorical_features": "all", "alpha": 5.0}),
        ("nb_bins10_sel40", "NB on top-40 features (fewer correlated votes)", dict(NB_BIN_PREP, bins=10, select_topk=40), "nb", {"categorical_features": "all"}),
        ("nb_bins10_sel20", "NB on top-20 features", dict(NB_BIN_PREP, bins=10, select_topk=20), "nb", {"categorical_features": "all"}),
        ("nb_gauss_log_sel20", "Gaussian NB log, top-20", dict(nan_ind=False, impute="none", select_topk=20), "nb", {}),
    ],
    "final": [
        ("final_cls_1", "submission 1, converged (n_iter 20000)", BEST_CLS, "lr", {**LR(), "alpha": 3e-3, "n_iter": 20000}),
        ("final_cls_2", "submission 2, converged (n_iter 20000)", dict(bins=32, bins_mode="thermo"), "lr", {**LR(), "alpha": 2e-3, "n_iter": 20000}),
    ],
    # Round 2: references final_cls_1 (thermo32 + pairs15, a3e-3) and final_cls_2 (thermo32, a2e-3)
    "r2_card": [
        ("r2_thp15_mu2", "thermometer also for low-cardinality columns (3..32 distinct values had no shape)",
         dict(BEST_CLS, bins_min_unique=2), "lr", L2C(3e-3)),
        ("r2_thp15_mu10", "same, only columns with more than 10 distinct values", dict(BEST_CLS, bins_min_unique=10), "lr", L2C(3e-3)),
        ("r2_th_mu2", "additive thermometer + low-cardinality shapes (submission 2 family)",
         dict(bins=32, bins_mode="thermo", bins_min_unique=2), "lr", L2C(2e-3)),
    ],
    "r2_score": [
        ("r2_sc30", "30 pairs ranked by a score test on base-model residuals (GA2M FAST)", dict(TH10, pairs_score=30), "lr", L2C(3e-3)),
        ("r2_sc60", "60 score-test pairs", dict(TH10, pairs_score=60), "lr", L2C(3e-3)),
        ("r2_sc105", "105 score-test pairs (same count as top-15 pairs)", dict(TH10, pairs_score=105), "lr", L2C(3e-3)),
        ("r2_sc200", "200 score-test pairs", dict(TH10, pairs_score=200), "lr", L2C(5e-3)),
    ],
    "r2_split": [
        ("r2_split_thermo", "indeks_google x thermometer block: a separate shape per index group (bin x flag)",
         dict(TH10, pairs_topk=15, split_by="indeks_google", split_what="thermo"), "lr", L2C(3e-3)),
        ("r2_split_thermo_a1e-2", "same with more L2 (twice the shape parameters)",
         dict(TH10, pairs_topk=15, split_by="indeks_google", split_what="thermo"), "lr", L2C(1e-2)),
        ("r2_split_nan", "indeks_google x NaN indicators", dict(TH10, pairs_topk=15, split_by="indeks_google", split_what="nan"), "lr", L2C(3e-3)),
        ("r2_thadd_mu10", "additive thermometer on the mu10 base, alpha 3e-3", TH10, "lr", L2C(3e-3)),
    ],
    "r2_split2": [
        ("r2_split_thermo_a2e-3", "confirm bin x flag: less L2", dict(TH10, pairs_topk=15, split_by="indeks_google", split_what="thermo"), "lr", L2C(2e-3)),
        ("r2_split_thermo_a5e-3", "confirm bin x flag: more L2", dict(TH10, pairs_topk=15, split_by="indeks_google", split_what="thermo"), "lr", L2C(5e-3)),
    ],
    "r2_split3": [
        ("r2_split_add_a5e-3", "additive (no pairs) + flag x thermometer: submission 2 family",
         dict(TH10, split_by="indeks_google", split_what="thermo"), "lr", L2C(5e-3)),
        ("r2_split_thermo_a7e-3", "flag x thermometer, alpha 7e-3", dict(TH10, pairs_topk=15, split_by="indeks_google", split_what="thermo"), "lr", L2C(7e-3)),
    ],
    "r2_split4": [
        ("r2_split_add_a3e-3", "additive + flag x thermometer, alpha 3e-3", dict(TH10, split_by="indeks_google", split_what="thermo"), "lr", L2C(3e-3)),
        ("r2_split_add_a1e-2", "additive + flag x thermometer, alpha 1e-2", dict(TH10, split_by="indeks_google", split_what="thermo"), "lr", L2C(1e-2)),
        ("r2_split2f_add", "second flag domain_di_judul also gets its own shapes",
         dict(TH10, split_by=("indeks_google", "domain_di_judul"), split_what="thermo"), "lr", L2C(5e-3)),
    ],
    "r2_plateau": [
        ("r2_spa_sc30", "best + 30 score-test pairs on top", dict(SPA, pairs_score=30, pairs_alpha=3e-3), "lr", L2C(3e-3)),
        ("r2_spa_mu2", "best, bins for every non-binary column", dict(SPA, bins_min_unique=2), "lr", L2C(3e-3)),
        ("r2_spa_48", "best, 48 bins", dict(SPA, bins=48), "lr", L2C(3e-3)),
        ("r2_spa_ip", "split by alamat_ip instead of indeks_google (control)", dict(SPA, split_by="alamat_ip"), "lr", L2C(3e-3)),
        ("r2_spa_en", "best, elastic net l1_ratio 0.2", SPA, "lr", dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.2, n_iter=20000)),
        ("r2_spa_nolog", "best without log1p on the raw part (thermometer carries the shape)", dict(SPA, log=False), "lr", L2C(3e-3)),
    ],
    "r2_spa_sc": [
        ("r2_spa_sc20", "confirm score pairs on the best base: 20 pairs", dict(SPA, pairs_score=20), "lr", L2C(3e-3)),
        ("r2_spa_sc45", "confirm score pairs on the best base: 45 pairs, alpha 4e-3", dict(SPA, pairs_score=45), "lr", L2C(4e-3)),
    ],
    "r2_tune": [
        ("r2_thp15_mu10_a2e-3", "less L2 on the new base", dict(TH10, pairs_topk=15), "lr", L2C(2e-3)),
        ("r2_thp15_mu10_a5e-3", "more L2 on the new base", dict(TH10, pairs_topk=15), "lr", L2C(5e-3)),
        ("r2_th24p15_mu10", "24 bins", dict(TH10, bins=24, pairs_topk=15), "lr", L2C(3e-3)),
        ("r2_th48p15_mu10", "48 bins", dict(TH10, bins=48, pairs_topk=15), "lr", L2C(3e-3)),
        ("r2_thp20_mu10", "top-20 pairs on the new base", dict(TH10, pairs_topk=20), "lr", L2C(4e-3)),
        ("r2_thp15_mu10_uni", "uniform-width edges instead of quantiles", dict(TH10, pairs_topk=15, bins_edges="uniform"), "lr", L2C(3e-3)),
        ("r2_thp15_mu10_en", "elastic net (l1_ratio 0.2): sparse jumps in the thermometer", dict(TH10, pairs_topk=15), "lr",
         dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.2, n_iter=20000)),
    ],
    # Round 3: reference r2_split_add_a3e-3 (SPA, L2 3e-3) = round 2 submission 1
    "r3_block": [
        ("r3_bs_split0.7", "index-specific copy gets twice the L2 (column scale 0.71)", dict(SPA, block_scale={"split": 0.707}), "lr", L2C(3e-3)),
        ("r3_bs_split1.4", "index-specific copy gets half the L2", dict(SPA, block_scale={"split": 1.414}), "lr", L2C(3e-3)),
        ("r3_bs_thr0.7", "shared thermometer gets twice the L2", dict(SPA, block_scale={"thr": 0.707}), "lr", L2C(3e-3)),
        ("r3_bs_thr1.4", "shared thermometer gets half the L2", dict(SPA, block_scale={"thr": 1.414}), "lr", L2C(3e-3)),
        ("r3_bs_raw3", "linear terms get 1/9 of the L2 (slopes should not be shrunk like jumps)", dict(SPA, block_scale={"raw": 3.0}), "lr", L2C(3e-3)),
    ],
    "r3_pairs": [
        ("r3_sc30_ps0.5", "30 score-test pairs with 4x the L2 on the pair block (shrink unstable pairs)",
         dict(SPA, pairs_score=30, block_scale={"pair": 0.5}), "lr", L2C(3e-3)),
        ("r3_sc30_seg", "30 score-test pairs, each candidate restricted to one indeks_google group",
         dict(SPA, pairs_score=30, pairs_seg="indeks_google"), "lr", L2C(3e-3)),
        ("r3_sc30_stable", "30 pairs ranked by selection frequency over 20 half-samples (stability selection)",
         dict(SPA, pairs_score=30, pairs_stable=20), "lr", L2C(3e-3)),
    ],
    "r3_pairs2": [
        ("r3_sc30_ps0.35", "30 pairs, 8x the L2 on the pair block", dict(SPA, pairs_score=30, block_scale={"pair": 0.35}), "lr", L2C(3e-3)),
        ("r3_sc60_ps0.5", "60 pairs, 4x the L2 on the pair block", dict(SPA, pairs_score=60, block_scale={"pair": 0.5}), "lr", L2C(3e-3)),
        ("r3_sc60_ps0.35", "60 pairs, 8x the L2 on the pair block", dict(SPA, pairs_score=60, block_scale={"pair": 0.35}), "lr", L2C(3e-3)),
        ("r3_sc100_ps0.35", "100 pairs, 8x the L2 on the pair block", dict(SPA, pairs_score=100, block_scale={"pair": 0.35}), "lr", L2C(3e-3)),
    ],
    "r3_sp3": [
        ("r3_sp3_raw", "best (30 pairs, pair L2 x8) + the indeks_google group also gets its own linear slopes",
         dict(SPA, split_what="thermo_raw", pairs_score=30, block_scale={"pair": 0.35}), "lr", L2C(3e-3)),
        ("r3_sp3_imp", "best + pattern imputation of the NaN columns", dict(SPA, impute="pattern", pairs_score=30, block_scale={"pair": 0.35}), "lr", L2C(3e-3)),
        ("r3_sp3_a4e-3", "best, alpha 4e-3", dict(SPA, pairs_score=30, block_scale={"pair": 0.35}), "lr", L2C(4e-3)),
        ("r3_sp3_pa5e-3", "best, score-test base model with alpha 5e-3 (smoother residuals for the ranking)",
         dict(SPA, pairs_score=30, pairs_alpha=5e-3, block_scale={"pair": 0.35}), "lr", L2C(3e-3)),
    ],
    "r3_pairs3": [
        ("r3_b3_ps0.25", "round 3 base (pattern imputation + 30 pairs) with 16x the L2 on the pair block", dict(B3, block_scale={"pair": 0.25}), "lr", L2C(3e-3)),
        ("r3_b3_sc60", "round 3 base with 60 pairs", dict(B3, pairs_score=60), "lr", L2C(3e-3)),
    ],
    "r3_rank": [
        ("r3_rank_raw", "round 3 base + raw part of counts as their training ECDF (rank) instead of log1p z-score",
         dict(B3, rank_raw=True), "lr", L2C(3e-3)),
    ],
    "r3_b3plat": [
        ("r3_b3_judul", "round 3 base + judul_kosong also gets its own shapes", dict(B3, split_by=("indeks_google", "judul_kosong")), "lr", L2C(3e-3)),
        ("r3_b3_48", "round 3 base, 48 bins", dict(B3, bins=48), "lr", L2C(3e-3)),
        ("r3_b3_a2e-3", "round 3 base, alpha 2e-3", B3, "lr", L2C(2e-3)),
        ("r3_b3_lin", "round 3 base with single-regression (linear) imputation instead of per pattern", dict(B3, impute="linear"), "lr", L2C(3e-3)),
        ("r3_b3_mu5", "round 3 base, thermometer for columns with more than 5 distinct values", dict(B3, bins_min_unique=5), "lr", L2C(3e-3)),
        ("r3_b3_pa2e-3", "round 3 base, score-test base model alpha 2e-3", dict(B3, pairs_alpha=2e-3), "lr", L2C(3e-3)),
    ],
    "r3_imp": [
        ("r3_imp_linear", "regression imputation from the complete columns (panjang_url R2 0.90, rasio_digit_url 0.71) instead of the median",
         dict(SPA, impute="linear"), "lr", L2C(3e-3)),
        ("r3_imp_pattern", "one imputation regression per missingness pattern", dict(SPA, impute="pattern"), "lr", L2C(3e-3)),
    ],
    # Round 4: reference r3_sp3_imp (B3, L2 3e-3) = round 3 submission 1
    "r4_a": [
        ("r4_p2_thr30", "B3 + 30 products (thermometer bit of a) x (column b), scored on the residuals of B3: the slope of b changes above a cut of a",
         dict(B3, pairs2_pool="thr", pairs2_k=30, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
        ("r4_p2_nan10", "B3 + 10 products (NaN indicator of a) x (column b): imputed rows get their own slope for b",
         dict(B3, pairs2_pool="nan", pairs2_k=10, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
        ("r4_thrimp", "B3 + rows with an imputed value get their own thermometer correction for that column",
         dict(B3, thr_imp=True), "lr", L2C(3e-3)),
        ("r4_l1pair", "B3 with half of the pair-block penalty as L1 (sparse pairs), the rest stays L2",
         B3, "lr", dict(L2C(3e-3), block_l1={"pair": 0.5})),
    ],
    "r4_b": [
        ("r4_en_whole", "B3 with elastic net on the whole model, l1_ratio 0.05 (sparse shapes and slopes)",
         B3, "lr", dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05, n_iter=20000)),
        ("r4_l1pair_sc100", "100 score-test pairs with an L1-only pair block: L1 picks the pairs instead of the top-30 cut",
         dict(B3, pairs_score=100), "lr", dict(L2C(3e-3), block_l1={"pair": 1.0})),
        ("r4_p2_thr60", "confirm the bit x column pool: 60 products", dict(B3, pairs2_pool="thr", pairs2_k=60, block_scale={"pair": 0.35, "pair2": 0.35}),
         "lr", L2C(3e-3)),
        ("r4_p2_thr2_30", "B3 + 30 quadrant products (bit of a) x (bit of b), the best cut pair per column pair (two tree-like splits)",
         dict(B3, pairs2_pool="thr2", pairs2_k=30, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
        ("r4_p2_thr30_s0.25","confirm the bit x column pool: 30 products with 16x the L2", dict(B3, pairs2_pool="thr", pairs2_k=30, block_scale={"pair": 0.35, "pair2": 0.25}),
         "lr", L2C(3e-3)),
    ],
    "r4_c": [
        ("r4_splitpair", "B3 + the same 30 pairs get their own weights in the indeks_google = 1 group (selection stays global)",
         dict(B3, split_what="thermo_pair", block_scale={"pair": 0.35, "splitpair": 0.35}), "lr", L2C(3e-3)),
    ],
    "r4_d": [
        ("r4_p2_thr100", "bit x column pool, 100 products (30 -> 60 added +0.00008)",
         dict(B3, pairs2_pool="thr", pairs2_k=100, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
        ("r4_p2_thr60_s0.25", "bit x column pool, 60 products with 16x the L2",
         dict(B3, pairs2_pool="thr", pairs2_k=60, block_scale={"pair": 0.35, "pair2": 0.25}), "lr", L2C(3e-3)),
        ("r4_p2_best60", "60 products, only the best cut of a per column pair (no near-copies of one interaction)",
         dict(B3, pairs2_pool="thr_best", pairs2_k=60, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
    ],
    "r4_e": [
        ("r4_p2_thr150", "bit x column pool, 150 products (60 -> 100 added +0.00008)",
         dict(B3, pairs2_pool="thr", pairs2_k=150, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
        ("r4_p2_thr200", "bit x column pool, 200 products",
         dict(B3, pairs2_pool="thr", pairs2_k=200, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
        ("r4_p2_thr100_en", "100 bit x column products + elastic net l1_ratio 0.05 on the whole model (smaller gap in cycle 2)",
         dict(B3, pairs2_pool="thr", pairs2_k=100, block_scale={"pair": 0.35, "pair2": 0.35}), "lr",
         dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05, n_iter=20000)),
    ],
    "r4_f": [
        ("r4_p2_thr300", "bit x column pool, 300 products",
         dict(B3, pairs2_pool="thr", pairs2_k=300, block_scale={"pair": 0.35, "pair2": 0.35}), "lr", L2C(3e-3)),
        ("r4_p2_thr300_s0.25", "bit x column pool, 300 products with 16x the L2",
         dict(B3, pairs2_pool="thr", pairs2_k=300, block_scale={"pair": 0.35, "pair2": 0.25}), "lr", L2C(3e-3)),
    ],
    # reference from here on: r4_p2_thr150 (P150)
    "r4_g": [
        ("r4_p150_en", "P150 + elastic net l1_ratio 0.05 on the whole model (smaller gap on B3)", P150, "lr",
         dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05, n_iter=20000)),
        ("r4_p150_s0.25", "P150, 16x the L2 on the bit x column block", dict(P150, block_scale={"pair": 0.35, "pair2": 0.25}), "lr", L2C(3e-3)),
        ("r4_p150_a4e-3", "P150, alpha 4e-3 (more columns, more shrinkage)", P150, "lr", L2C(4e-3)),
        ("r4_p150_nopairs", "P150 without the 30 first-stage pairs (does the bit x column pool cover them?)",
         dict(P150, pairs_score=0), "lr", L2C(3e-3)),
        ("r4_p150_best", "150 products, best cut of a per column pair only", dict(P150, pairs2_pool="thr_best"), "lr", L2C(3e-3)),
        ("r4_p2_thr300", "bit x column pool, 300 products", dict(P150, pairs2_k=300), "lr", L2C(3e-3)),
        ("r4_p150_s0.5", "P150, 4x the L2 on the bit x column block", dict(P150, block_scale={"pair": 0.35, "pair2": 0.5}), "lr", L2C(3e-3)),
        ("r4_p150_a2e-3", "P150, alpha 2e-3", P150, "lr", L2C(2e-3)),
        ("r4_p150_pa5e-3", "P150, score-test base models with alpha 5e-3 (smoother residuals for both pair stages)",
         dict(P150, pairs_alpha=5e-3), "lr", L2C(3e-3)),
    ],
    # reference from here on: r4_p150_pa5e-3 (PA5)
    "r4_h": [
        ("r4_pa5_en", "PA5 + elastic net l1_ratio 0.05 on the whole model (equal CV, smaller gap on P150)", PA5, "lr",
         dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05, n_iter=20000)),
        ("r4_pa1e-2", "P150 with score-test base models at alpha 1e-2 (smoother still)", dict(P150, pairs_alpha=1e-2), "lr", L2C(3e-3)),
        ("r4_pa5_200", "PA5 with 200 bit x column products", dict(PA5, pairs2_k=200), "lr", L2C(3e-3)),
        ("r4_pa5_a4e-3", "PA5, alpha 4e-3", PA5, "lr", L2C(4e-3)),
        ("r4_pa5_best", "PA5, best cut of a per column pair only", dict(PA5, pairs2_pool="thr_best"), "lr", L2C(3e-3)),
    ],
    # reference from here on: r4_pa5_200 (PB)
    "r4_i": [
        ("r4_pb_en", "PB + elastic net l1_ratio 0.05 on the whole model", PB, "lr", dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05, n_iter=20000)),
        ("r4_pb_300", "PA5 with 300 bit x column products", dict(PA5, pairs2_k=300), "lr", L2C(3e-3)),
        ("r4_pb_en0.1", "PB, elastic net l1_ratio 0.1", PB, "lr", dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.1, n_iter=20000)),
        ("r4_pb_en_a4e-3", "PB, elastic net l1_ratio 0.05 at alpha 4e-3", PB, "lr",
         dict(penalty="elasticnet", alpha=4e-3, l1_ratio=0.05, n_iter=20000)),
        ("r4_pb_sc45", "PB with 45 first-stage pairs (the smoother residuals may carry more raw pairs)", dict(PB, pairs_score=45), "lr", L2C(3e-3)),
        ("r4_pb_med", "PB with median imputation (round 3 hedge axis)", dict(PB, impute="median"), "lr", L2C(3e-3)),
        ("r4_pb_48", "PB, 48 bins", dict(PB, bins=48), "lr", L2C(3e-3)),
        ("r4_pb_pa1e-2", "PB with score-test base models at alpha 1e-2 (+0.00005 on P150)", dict(PB, pairs_alpha=1e-2), "lr", L2C(3e-3)),
    ],
    "r3_flag": [
        ("r3_flag_login", "formulir_login = 1 (highest loss segment after the index split) gets its own shapes too",
         dict(SPA, split_by=("indeks_google", "formulir_login")), "lr", L2C(3e-3)),
        ("r3_flag_judul", "judul_kosong = 1 gets its own shapes too", dict(SPA, split_by=("indeks_google", "judul_kosong")), "lr", L2C(3e-3)),
    ],
}


if __name__ == "__main__":
    for g in sys.argv[1:]:
        print(f"== {g}")
        run(GROUPS[g])
