"""Regression experiments. Run: python -m src.kaggle.exp_reg <group> [<group> ...]
Each run appends to output/experiments/regression_results.jsonl. Narrative log: regression_log.md."""
import sys

import numpy as np
import pandas as pd

from src.kaggle.cv import DATA, log_result, repeated_cv
from src.kaggle.models import LinearRegressionGD
from src.kaggle.prep import RegPrep

Y_MIN, Y_MAX = 47, 91


def load():
    tr = pd.read_csv(DATA["reg"] / "train.csv", dtype={"id": str})
    return tr.drop(columns=["target"]), tr["target"].values.astype(float)


def make_fp(prep_cfg, kw, clip=True, rnd=False):
    kw = dict(kw)
    seg = kw.pop("sigma_seg", None)  # round 5: own rounding sigma for goalkeepers and rows without a position

    def sig(d):
        if seg is None:
            return None
        m = ((d["posisi_utama"] == "Kiper") | d["posisi_utama"].isna()).values
        return np.where(m, seg, kw["round_sigma"])

    def fp(dtr, ytr, dfs):
        prep = RegPrep(**prep_cfg).fit(dtr, ytr)
        m = LinearRegressionGD(**kw).fit(prep.transform(dtr), ytr)
        out = [m.predict(prep.transform(d), round_sigma=sig(d)) for d in dfs]
        out = [np.clip(p, Y_MIN, Y_MAX) for p in out] if clip else out
        return [np.round(p) for p in out] if rnd else out
    return fp


def run(exps):
    df, y = load()
    for name, hyp, prep_cfg, kw, *opt in exps:
        res = repeated_cv("reg", df, y, make_fp(prep_cfg, kw, *opt))
        log_result("reg", name, hyp, dict(prep=prep_cfg, kw=kw), res)


L2 = lambda a=1e-4, **kw: dict(penalty="l2", alpha=a, n_iter=20000, tol=1e-7, **kw)
MIN = dict(round_level=False, log_money=False, nan_ind=False, body_split=False, pos_impute="none")

G = dict(inter="pos", pos_mode="group")

G2 = dict(G, final_scale=True, impute="linear", pos_impute="soft")

G3 = dict(G2, inter_cols="attrs")
SQ = (("reaksi", "reaksi"), ("potensi", "potensi"), ("ketenangan", "ketenangan"), ("potensi", "usia"), ("usia", "usia"))
L1 = lambda a: dict(penalty="l1", alpha=a, n_iter=20000, tol=1e-7)

G4 = dict(G3, poly=SQ, rep_onehot=True, age_mode="onehot")
MA = tuple((m, "usia") for m in ("nilai_pasar", "gaji", "klausul_pelepasan"))
ML = tuple((m, "level_liga") for m in ("nilai_pasar", "gaji", "klausul_pelepasan"))
MS = tuple((m, m) for m in ("nilai_pasar", "gaji", "klausul_pelepasan"))

G5 = dict(G4, poly=SQ + MA + ML + MS)
MONEY = ("nilai_pasar", "gaji", "klausul_pelepasan")
MP = tuple((m, "potensi") for m in MONEY)

G6 = dict(G5, poly=G5["poly"] + MP)

G7 = dict(G6, poly=G6["poly"] + (("nilai_pasar", "gaji"), ("nilai_pasar", "klausul_pelepasan"), ("gaji", "klausul_pelepasan")))

# Round 2: reference is b6_money_cross (G7 + L1 1e-4, tol 1e-7), same configuration as final_reg_1
SM = dict(G7, pos_clf="scratch")
TK = ("reaksi", "potensi", "ketenangan", "usia") + MONEY
T16 = dict(SM, thermo=TK, thermo_bins=16, money_nan_x=True)  # round 2 combination base
TP = dict(T16, pos_feats="attrs_cat")  # round 2 best
PT = dict(TP, impute_chain="pattern")  # round 3: one imputation regression per missingness pattern
PGS = dict(PT, impute_gk=True, pos_feats="attrs_sq_cat")  # round 3 combination
PGSTA = dict(PGS, thermo_top=(0.97, 0.99), age_hi=38)  # + top edges + age one-hot to 38
PA = dict(PGSTA, pos_feats="all_sq_cat")  # classifier with squares on every numeric column
PAT = dict(PA, block_scale={"thr_": 0.5})  # + 2x L1 on the thermometer block
Z0 = dict(PAT, money_zero_nan=True)  # round 4: zero money as missing
TX = dict(Z0, thermo_x=(("potensi", "usia"), ("reaksi", "usia")))  # + the age slope varies with potential and reactions
TXA = dict(TX, thermo_x=TX["thermo_x"] + (("usia", "potensi"), ("usia", "reaksi"), ("potensi", "reaksi"), ("reaksi", "potensi"),
                                         ("nilai_pasar", "usia"), ("gaji", "usia")))  # every real varying-coefficient pair
L1R4 = dict(penalty="l1", alpha=2e-4, n_iter=20000, tol=1e-7)  # round 4 best penalty (r4_k4_l1_2e-4)
TK4 = dict(TXA, thermo_x_k=4)  # + 4 pairs chosen by a score test inside the training fold

GROUPS = {
    "base": [
        ("lin_minimal", "plain linear model, median impute, one-hot cats", MIN, L2()),
        ("lin_round_level", "rounded level_liga", {**MIN, "round_level": True}, L2()),
        ("lin_log_money", "log1p money columns", {**MIN, "log_money": True}, L2()),
        ("lin_nan_ind", "missing indicators", {**MIN, "nan_ind": True}, L2()),
        ("lin_body_split", "split tipe_badan", {**MIN, "body_split": True}, L2()),
        ("lin_pos_gk", "NaN position with GK attributes -> Kiper", {**MIN, "pos_impute": "gk"}, L2()),
        ("lin_all_clean", "all cleaning steps", {}, L2()),
        ("lin_level_onehot", "level as one-hot", {"level_mode": "onehot"}, L2()),
        ("lin_inter_gk", "GK x all numeric: separate slopes for keepers", {"inter": "gk"}, L2()),
        ("lin_inter_pos", "position x all numeric: per-position slopes", {"inter": "pos"}, L2()),
        ("lin_inter_group", "position group x all numeric", {"inter": "pos", "pos_mode": "group"}, L2()),
    ],
    "reg2": [
        ("grp_fs_a1e-4", "final standardization of all columns (conditioning, fair L2)", dict(G, final_scale=True), L2(1e-4)),
        ("grp_fs_a1e-5", "less L2", dict(G, final_scale=True), L2(1e-5)),
        ("grp_fs_a1e-3", "more L2", dict(G, final_scale=True), L2(1e-3)),
        ("grp_fs_centroid", "impute NaN position by nearest train centroid", dict(G, final_scale=True, pos_impute="centroid"), L2(1e-4)),
        ("pos_fs_centroid", "12 positions + centroid imputation", dict(G, final_scale=True, pos_impute="centroid", pos_mode="pos"), L2(1e-4)),
        ("grp_fs_poly_age", "potensi x usia, usia^2, reaksi^2 (potential-rating gap depends on age)", dict(G, final_scale=True, poly=(("potensi", "usia"), ("usia", "usia"), ("reaksi", "reaksi"))), L2(1e-4)),
    ],
    "reg3": [
        ("grp_fs_linimp", "linear imputation from complete columns (GK attrs, money)", dict(G2, pos_impute="gk"), L2(1e-4)),
        ("grp_fs_linimp_clf", "+ position classifier, hard label", dict(G2, pos_impute="clf"), L2(1e-4)),
        ("grp_fs_linimp_soft", "+ position classifier, soft probabilities", G2, L2(1e-4)),
        ("pos_fs_linimp_soft", "12 positions, soft", dict(G2, pos_mode="pos"), L2(1e-4)),
        ("grp_fs_linimp_soft_rep", "+ reputation one-hot", dict(G2, rep_onehot=True), L2(1e-4)),
    ],
    "reg4": [
        ("soft_a1e-5", "less L2", G2, L2(1e-5)),
        ("soft_nopen", "no penalty", G2, {**L2(), "penalty": None}),
        ("soft_l1_1e-4", "L1: per-position formulas use few attributes", G2, dict(penalty="l1", alpha=1e-4, n_iter=20000, tol=1e-7)),
        ("soft_l1_1e-3", "stronger L1", G2, dict(penalty="l1", alpha=1e-3, n_iter=20000, tol=1e-7)),
        ("soft_drop_money", "money is a noisy derived signal", dict(G2, drop=["nilai_pasar", "gaji", "klausul_pelepasan"]), L2(1e-5)),
        ("soft_inter_attrs", "interact only skill attributes with position", dict(G2, inter_cols="attrs"), L2(1e-5)),
        ("soft_poly_sq", "squares of top attributes + age x potential", dict(G2, poly=(("reaksi", "reaksi"), ("potensi", "potensi"), ("ketenangan", "ketenangan"), ("potensi", "usia"), ("usia", "usia"))), L2(1e-5)),
        ("soft_noclip", "no clipping to 47..91 (check clip is harmless)", G2, L2(1e-5), False),
    ],
    "reg5": [
        ("attrs_poly", "attrs interactions + squares", dict(G3, poly=SQ), L2(1e-5)),
        ("attrs_l1_1e-4", "attrs interactions + L1", G3, L1(1e-4)),
        ("attrs_l1_3e-5", "attrs + weaker L1", G3, L1(3e-5)),
        ("attrs_poly_l1_1e-4", "attrs + squares + L1", dict(G3, poly=SQ), L1(1e-4)),
        ("attrs_poly_l1_3e-4", "attrs + squares + stronger L1", dict(G3, poly=SQ), L1(3e-4)),
        ("attrs_poly_rep_l1", "+ reputation one-hot", dict(G3, poly=SQ, rep_onehot=True), L1(1e-4)),
    ],
    "reg6": [
        ("attrs_age_oh", "age one-hot main effects", dict(G3, age_mode="onehot"), L2(1e-5)),
        ("attrs_age_ohpot", "age one-hot + potensi x age (age-specific potential slope)", dict(G3, age_mode="onehot_pot"), L2(1e-5)),
        ("attrs_age_ohpot_wide", "same, ages 16..38", dict(G3, age_mode="onehot_pot", age_lo=16, age_hi=38), L2(1e-5)),
        ("attrs_age_ohpot_l1", "age-specific slope + L1", dict(G3, age_mode="onehot_pot"), L1(1e-4)),
    ],
    "reg7": [
        ("best_combo_l1", "attrs + squares + rep + age one-hot, L1 1e-4", G4, L1(1e-4)),
        ("best_combo_l2", "same with L2 1e-5", G4, L2(1e-5)),
        ("combo_money_age", "+ log money x age (value-for-rating depends on age)", dict(G4, poly=SQ + MA), L1(1e-4)),
        ("combo_money_lvl", "+ log money x league level", dict(G4, poly=SQ + ML), L1(1e-4)),
        ("combo_money_all", "+ money x age, money x level, money squares", dict(G4, poly=SQ + MA + ML + MS), L1(1e-4)),
    ],
    "reg8": [
        ("m_pot", "+ money x potensi (value depends on potential)", dict(G5, poly=G5["poly"] + MP), L1(1e-4)),
        ("m_agex", "+ age-specific money slopes", dict(G5, age_x=MONEY), L1(1e-4)),
        ("m_pos", "+ money x position group", dict(G5, inter_cols="attrs_money"), L1(1e-4)),
        ("m_pot_agex_pos", "all three", dict(G5, poly=G5["poly"] + MP, age_x=MONEY, inter_cols="attrs_money"), L1(1e-4)),
    ],
    "reg9": [
        ("b6_l1_3e-5", "weaker L1", G6, L1(3e-5)),
        ("b6_l1_3e-4", "stronger L1", G6, L1(3e-4)),
        ("b6_l2_1e-5", "L2 instead of L1", G6, L2(1e-5)),
        ("b6_money_cross", "+ products between money columns", dict(G6, poly=G6["poly"] + (("nilai_pasar", "gaji"), ("nilai_pasar", "klausul_pelepasan"), ("gaji", "klausul_pelepasan"))), L1(1e-4)),
        ("b6_pos12", "12 positions instead of 9 groups", dict(G6, pos_mode="pos"), L1(1e-4)),
        ("b6_no_age_oh", "drop age one-hot (money x age may cover it)", dict(G6, age_mode="none"), L1(1e-4)),
        ("b6_no_rep", "drop reputation one-hot", dict(G6, rep_onehot=False), L1(1e-4)),
        ("b6_level_oh", "level as one-hot", dict(G6, level_mode="onehot"), L1(1e-4)),
    ],
    "reg10": [
        ("b6_pca0.99", "PCA keeping 99% variance of the final matrix", dict(G6, pca=0.99), L2(1e-5)),
        ("b6_pca100", "PCA 100 components", dict(G6, pca=100), L2(1e-5)),
        ("plain_pca20", "PCA 20 on the plain cleaned matrix (no interactions)", dict(final_scale=True, impute="linear", pos_impute="soft", pca=20), L2(1e-5)),
    ],
    "reg11": [
        ("mc_l1_5e-5", "L1 5e-5 on the money-cross base", G7, L1(5e-5)),
        ("mc_l1_2e-4", "L1 2e-4 on the money-cross base", G7, L1(2e-4)),
        ("final_reg_1", "submission 1: money-cross base, L1 1e-4, converged (tol 1e-9)", G7, dict(penalty="l1", alpha=1e-4, n_iter=60000, tol=1e-9)),
        ("final_reg_2", "submission 2: same features, L2 1e-5, converged (tol 1e-9)", G7, dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9)),
    ],
    "r2_pos": [
        ("r2_sm_C1", "from-scratch softmax position imputer instead of sklearn (Q-04), same C", SM, L1(1e-4)),
        ("r2_sm_C0.3", "stronger classifier L2: smoother position probabilities", dict(SM, pos_C=0.3), L1(1e-4)),
        ("r2_sm_C3", "weaker classifier L2", dict(SM, pos_C=3.0), L1(1e-4)),
        ("r2_sm_C10", "much weaker classifier L2", dict(SM, pos_C=10.0), L1(1e-4)),
    ],
    # reference from here on: r2_sm_C1 (from-scratch imputer is mandatory)
    "r2_posfeat": [
        ("r2_pf_attrs_cat", "position classifier + left foot and body build (screen: NaN-row RMSE 0.598 -> 0.594)",
         dict(SM, pos_feats="attrs_cat"), L1(1e-4)),
        ("r2_pf_all", "position classifier on every numeric column incl. money and level", dict(SM, pos_feats="all"), L1(1e-4)),
        ("r2_pf_all_cat", "every numeric column + foot + build", dict(SM, pos_feats="all_cat"), L1(1e-4)),
    ],
    "r2_comb": [
        ("r2_t16_nanx", "thermometer 16 on key columns + imputed-money slopes", T16, L1(1e-4)),
        ("r2_t8_nanx", "8 bins", dict(T16, thermo_bins=8), L1(1e-4)),
        ("r2_t32_nanx", "32 bins", dict(T16, thermo_bins=32), L1(1e-4)),
        ("r2_t16all_nanx", "thermometer 16 on every numeric column", dict(T16, thermo=None), L1(1e-4)),
        ("r2_t16_nanx_l1_3e-4", "more L1 (more thermometer columns to shrink)", T16, L1(3e-4)),
    ],
    "r2_comb2": [
        ("r2_t16_nanx_pf", "+ position classifier with foot and build", dict(T16, pos_feats="attrs_cat"), L1(1e-4)),
        ("r2_t16_nanall", "imputed-value slopes for every imputed column (GK attributes, size, pace too)", dict(T16, money_nan_x="all"), L1(1e-4)),
        ("r2_t12_nanx", "12 bins", dict(T16, thermo_bins=12), L1(1e-4)),
        ("r2_t16plus_nanx", "thermometer also on the top skill attributes", dict(T16, thermo=TK + ("umpan_pendek", "kontrol_bola", "skill_dribel", "visi", "posisi_mental")), L1(1e-4)),
    ],
    "r2_tp": [
        ("r2_tp_l2_1e-5", "best features with L2 1e-5 (submission 2 family)", TP, L2(1e-5)),
        ("r2_tp_l1_5e-5", "weaker L1", TP, L1(5e-5)),
        ("r2_tp_rep", "reputation x potensi and x reaksi: the reputation bonus depends on the base rating",
         dict(TP, poly=TP["poly"] + (("reputasi_internasional", "potensi"), ("reputasi_internasional", "reaksi"))), L1(1e-4)),
        ("r2_tp_noage", "drop age one-hot (age thermometer covers it)", dict(TP, age_mode="none"), L1(1e-4)),
        ("r2_tp_nanthr", "imputed money also gets its own thermometer weights", dict(TP, nan_x_thr=True), L1(1e-4)),
    ],
    "r2_tp2": [
        ("r2_tp_nomoneythr", "ablation: thermometer without the money columns", dict(TP, thermo=("reaksi", "potensi", "ketenangan", "usia")), L1(1e-4)),
        ("r2_tp_l1_2e-4", "L1 2e-4", TP, L1(2e-4)),
        ("r2_tp_gkthr", "goalkeepers get their own thermometer shapes (separate keeper curve)", dict(TP, gk_x=("thr_",)), L1(1e-4)),
    ],
    "r2_final": [
        ("r2_final_reg_1", "round 2 submission 1: TP, L1 1e-4, converged (n_iter 60000, tol 1e-9)", TP,
         dict(penalty="l1", alpha=1e-4, n_iter=60000, tol=1e-9)),
        ("r2_final_reg_2", "round 2 submission 2: TP, L2 1e-5, converged (n_iter 60000, tol 1e-9)", TP,
         dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9)),
    ],
    "r2_feat": [
        ("r2_money_nanx", "separate slopes for imputed money (indicator x money terms): imputed money is a weak proxy",
         dict(SM, money_nan_x=True), L1(1e-4)),
        ("r2_thermo_key16", "thermometer 16 on reaksi, potensi, ketenangan, usia, money (top-end underprediction)",
         dict(SM, thermo=("reaksi", "potensi", "ketenangan", "usia") + MONEY, thermo_bins=16), L1(1e-4)),
        ("r2_gk_full", "goalkeepers get their own age, money and square terms (separate keeper formula)",
         dict(SM, gk_x=("age=",) + tuple(f"{m}*" for m in MONEY) + ("reaksi*", "potensi*", "ketenangan*", "usia*")), L1(1e-4)),
        ("r2_round", "round predictions to the integer target", SM, L1(1e-4), True, True),
    ],
    # Round 3: reference r2_t16_nanx_pf (TP, L1 1e-4, tol 1e-7) = round 2 submission 1 features
    "r3_imp": [
        ("r3_chain", "missing money predicted from the other money column too (log clause ~ log value, r 0.99)",
         dict(TP, impute_chain=True), L1(1e-4)),
        ("r3_impgk", "separate imputation regressions for goalkeepers (GK rows with NaN GK attrs: RMSE 0.66-0.79)",
         dict(TP, impute_gk=True), L1(1e-4)),
        ("r3_chain_gk", "both", dict(TP, impute_chain=True, impute_gk=True), L1(1e-4)),
    ],
    "r3_imp2": [
        ("r3_pattern", "one imputation regression per missingness pattern (every observed column is a predictor)",
         dict(TP, impute_chain="pattern"), L1(1e-4)),
        ("r3_pattern_gk", "pattern imputation, separate for goalkeepers", dict(TP, impute_chain="pattern", impute_gk=True), L1(1e-4)),
        ("r3_chain_sq", "chain + squares in the position classifier (screen: NaN-row RMSE 0.584 -> 0.567)",
         dict(TP, impute_chain=True, pos_feats="attrs_sq_cat"), L1(1e-4)),
    ],
    # reference from here on: r3_pattern (PT)
    "r3_pat": [
        ("r3_pat_split", "rows with both money columns missing get their own imputed-money slopes (128 rows went 0.53 -> 0.72 with the chain)",
         dict(PT, money_nan_x="split"), L1(1e-4)),
        ("r3_pat_gk_split", "pattern + goalkeeper imputation + split slopes", dict(PT, impute_gk=True, money_nan_x="split"), L1(1e-4)),
        ("r3_pat_sq", "pattern + squares in the position classifier", dict(PT, pos_feats="attrs_sq_cat"), L1(1e-4)),
        ("r3_pat_nonanx", "no imputed-money slopes (imputation is now close to the observed value)", dict(PT, money_nan_x=False), L1(1e-4)),
        ("r3_pat_nanthr", "imputed money also gets its own thermometer weights", dict(PT, nan_x_thr=True), L1(1e-4)),
    ],
    "r3_top": [
        ("r3_pat_top", "extra thermometer edges at the 97th and 99th percentiles (y >= 85 is under-predicted by 0.32)",
         dict(PT, thermo_top=(0.97, 0.99)), L1(1e-4)),
        ("r3_pat_age38", "age one-hot up to 38 (age 35+ rows: RMSE 0.45, bias +0.045)", dict(PT, age_hi=38), L1(1e-4)),
    ],
    "r3_combo": [
        ("r3_pgs", "pattern + goalkeeper imputation + squares in the position classifier", PGS, L1(1e-4)),
        ("r3_pgs_split", "+ split imputed-money slopes", dict(PGS, money_nan_x="split"), L1(1e-4)),
        ("r3_pgs_C0.3", "position classifier with squares, stronger L2 (C 0.3)", dict(PGS, pos_C=0.3), L1(1e-4)),
        ("r3_pgs_C3", "position classifier with squares, weaker L2 (C 3)", dict(PGS, pos_C=3.0), L1(1e-4)),
    ],
    "r3_combo2": [
        ("r3_pgsta", "pattern + goalkeeper imputation + squares + top edges + age one-hot to 38", PGSTA, L1(1e-4)),
        ("r3_pgsta_age40", "age one-hot 16..40", dict(PGSTA, age_lo=16, age_hi=40), L1(1e-4)),
        ("r3_pgsta_top3", "top edges at 95/98/99.5 percentiles", dict(PGSTA, thermo_top=(0.95, 0.98, 0.995)), L1(1e-4)),
        ("r3_pgsta_l1_2e-4", "L1 2e-4", PGSTA, L1(2e-4)),
        ("r3_pgsta_l1_5e-5", "L1 5e-5", PGSTA, L1(5e-5)),
        ("r3_pgsta_l2", "L2 1e-5 (submission 2 family)", PGSTA, L2(1e-5)),
    ],
    "r3_plat": [
        ("r3_gk_s0.5", "goalkeeper x attribute block gets twice the L1 (keeper formula from few keepers)",
         dict(PGSTA, block_scale={"GK*": 0.5}), L1(1e-4)),
        ("r3_gk_s2", "goalkeeper x attribute block gets half the L1", dict(PGSTA, block_scale={"GK*": 2.0}), L1(1e-4)),
        ("r3_rep_money", "reputation x log money (a reputation premium in value and wage, rep 3-5 RMSE 0.50-0.52)",
         dict(PGSTA, poly=PGSTA["poly"] + tuple(("reputasi_internasional", m) for m in MONEY)), L1(1e-4)),
        ("r3_thr_s0.5", "thermometer block gets twice the L1", dict(PGSTA, block_scale={"thr_": 0.5}), L1(1e-4)),
        ("r3_pf_all_sq", "position classifier with squares on every numeric column (money and level too)",
         dict(PGSTA, pos_feats="all_sq_cat"), L1(1e-4)),
        ("r3_t20", "thermometer 20 bins on the new base", dict(PGSTA, thermo_bins=20), L1(1e-4)),
    ],
    "r3_more": [
        ("r3_pt", "classifier on every numeric column with squares + 2x L1 on the thermometer block", PAT, L1(1e-4)),
        ("r3_pa_thr0.35", "same with 3x L1 on the thermometer block", dict(PA, block_scale={"thr_": 0.35}), L1(1e-4)),
        ("r3_pa_C3", "classifier on every numeric column with squares, C 3", dict(PA, pos_C=3.0), L1(1e-4)),
        ("r3_pa_C0.3", "classifier on every numeric column with squares, C 0.3", dict(PA, pos_C=0.3), L1(1e-4)),
    ],
    "r3_plat2": [
        ("r3_pt_l1_2e-4", "PAT, L1 2e-4", PAT, L1(2e-4)),
        ("r3_pt_top3", "PAT, top edges 95/98/99.5", dict(PAT, thermo_top=(0.95, 0.98, 0.995)), L1(1e-4)),
        ("r3_pt_gk2", "PAT, goalkeeper block half the L1", dict(PAT, block_scale={"thr_": 0.5, "GK*": 2.0}), L1(1e-4)),
        ("r3_pt_split", "PAT, split imputed-money slopes", dict(PAT, money_nan_x="split"), L1(1e-4)),
        ("r3_pt_t20", "PAT, 20 bins", dict(PAT, thermo_bins=20), L1(1e-4)),
        ("r3_pt_nanthr", "PAT, imputed money gets its own thermometer weights", dict(PAT, nan_x_thr=True), L1(1e-4)),
    ],
    "r3_plat3": [
        ("r3_pt_age40", "PAT, age one-hot 16..40", dict(PAT, age_lo=16, age_hi=40), L1(1e-4)),
        ("r3_pt_rep", "PAT + reputation x log money", dict(PAT, poly=PAT["poly"] + tuple(("reputasi_internasional", m) for m in MONEY)), L1(1e-4)),
    ],
    # Round 4: reference r3_pt (PAT, L1 1e-4, tol 1e-7) = round 3 submission 1 features
    "r4_zero": [
        ("r4_zero", "zero market value or wage as missing (77 no-club rows, OOF 0.45 -> 0.67 when zero is used as a value)",
         dict(PAT, money_zero_nan=True), L1(1e-4)),
    ],
    # reference from here on: r4_zero (Z0)
    "r4_z": [
        ("r4_z_both", "own intercept for rows missing both market value and release clause (128 rows, OOF bias +0.16, 1.25% of test vs 0.99%)",
         dict(Z0, nan_both=True), L1(1e-4)),
        ("r4_z_l2", "Z0 with L2 1e-5 (submission 2 family)", Z0, L2(1e-5)),
    ],
    # re-checks of money-shape ideas that were noise while the zero rows bent the money terms
    "r4_z2": [
        ("r4_z_nanthr", "re-check on Z0: imputed money gets its own thermometer weights", dict(Z0, nan_x_thr=True), L1(1e-4)),
        ("r4_z_t20", "re-check on Z0: thermometer 20 bins", dict(Z0, thermo_bins=20), L1(1e-4)),
        ("r4_z_l1_2e-4", "Z0, L1 2e-4", Z0, L1(2e-4)),
    ],
    "r4_z3": [
        ("r4_z_tx", "age slope varies with the potential and reactions level (pred > 78: residual corr -0.20 with age, -0.17 reactions)",
         dict(Z0, thermo_x=(("potensi", "usia"), ("reaksi", "usia"))), L1(1e-4)),
        ("r4_z_bot", "extra thermometer edges at the 1st and 3rd percentiles (pred <= 50: bias +0.11)",
         dict(Z0, thermo_top=(0.01, 0.03, 0.97, 0.99)), L1(1e-4)),
    ],
    # reference from here on: r4_z_tx (TX)
    "r4_tx": [
        ("r4_tx_rev", "TX + the potential and reactions slopes vary with age (age bits x potensi, age bits x reaksi)",
         dict(TX, thermo_x=TX["thermo_x"] + (("usia", "potensi"), ("usia", "reaksi"))), L1(1e-4)),
        ("r4_tx_pr", "TX + reactions slope varies with potential and potential slope with reactions",
         dict(TX, thermo_x=TX["thermo_x"] + (("potensi", "reaksi"), ("reaksi", "potensi"))), L1(1e-4)),
        ("r4_tx_rep", "TX + reputation slope varies with potential and reactions (the reputation bonus depends on the level)",
         dict(TX, thermo_x=TX["thermo_x"] + (("potensi", "reputasi_internasional"), ("reaksi", "reputasi_internasional"))), L1(1e-4)),
        ("r4_tx_money", "TX + age slope varies with market value and wage level",
         dict(TX, thermo_x=TX["thermo_x"] + (("nilai_pasar", "usia"), ("gaji", "usia"))), L1(1e-4)),
    ],
    "r4_txc": [
        ("r4_txall", "TX + every real extension: age bits x potensi/reaksi, potensi/reaksi bits x each other, money bits x age",
         dict(TX, thermo_x=TX["thermo_x"] + (("usia", "potensi"), ("usia", "reaksi"), ("potensi", "reaksi"), ("reaksi", "potensi"),
                                             ("nilai_pasar", "usia"), ("gaji", "usia"))), L1(1e-4)),
        ("r4_txc", "TX + both real extensions: age bits x potensi/reaksi and potensi/reaksi bits x each other",
         dict(TX, thermo_x=TX["thermo_x"] + (("usia", "potensi"), ("usia", "reaksi"), ("potensi", "reaksi"), ("reaksi", "potensi"))), L1(1e-4)),
    ],
    # reference from here on: r4_txall (TXA)
    "r4_txk": [
        ("r4_txk4", "TXA + 4 more (a, b) pairs chosen in the training fold by a score test on ridge residuals",
         dict(TXA, thermo_x_k=4), L1(1e-4)),
        ("r4_txk8", "TXA + 8 more score-test pairs", dict(TXA, thermo_x_k=8), L1(1e-4)),
    ],
    "r4_txa": [
        ("r4_txa_l1_2e-4", "TXA, L1 2e-4 (the gap grew with the new pairs)", TXA, L1(2e-4)),
        ("r4_txa_l2", "TXA, L2 1e-5 (submission 2 family)", TXA, L2(1e-5)),
        ("r4_txa_moneyrev", "TXA + age bits x market value and x wage (the money slopes vary with age)",
         dict(TXA, thermo_x=TXA["thermo_x"] + (("usia", "nilai_pasar"), ("usia", "gaji"))), L1(1e-4)),
    ],
    # reference from here on: r4_txk4 (TK4)
    "r4_k4": [
        ("r4_txk8", "TXA + 8 more score-test pairs", dict(TXA, thermo_x_k=8), L1(1e-4)),
        ("r4_k4_l1_2e-4", "TK4, L1 2e-4 (the gap grew to -0.024)", TK4, L1(2e-4)),
        ("r4_k4_l2", "TK4, L2 1e-5 (submission 2 family)", TK4, L2(1e-5)),
        ("r4_k4_thr0.35", "TK4, 3x L1 on the thermometer and varying-coefficient block", dict(TK4, block_scale={"thr_": 0.35}), L1(1e-4)),
        ("r4_k4_moneyrev", "TK4 + age bits x market value and x wage (the money slopes vary with age)",
         dict(TK4, thermo_x=TK4["thermo_x"] + (("usia", "nilai_pasar"), ("usia", "gaji"))), L1(1e-4)),
        ("r4_k4_l1_5e-5", "TK4, L1 5e-5", TK4, L1(5e-5)),
    ],
    # reference from here on: r4_k4_l1_2e-4 (TK4, L1 2e-4)
    "r4_k4b": [
        ("r4_k4_l1_3e-4", "TK4, L1 3e-4 (2e-4 beat 1e-4 and shrank the gap)", TK4, L1(3e-4)),
        ("r4_k4_l2_3e-5", "TK4, L2 3e-5 (stronger L2 hedge for the larger matrix)", TK4, L2(3e-5)),
        ("r4_k4_l1_2e-4_k6", "TK4 with 6 score-test pairs at L1 2e-4 (more L1 may carry more pairs)", dict(TK4, thermo_x_k=6), L1(2e-4)),
    ],
    "r4_k4c": [
        ("r4_k4_both", "re-check on the final base: own intercept for rows missing both money columns", dict(TK4, nan_both=True), L1(2e-4)),
        ("r4_k4_notop", "ablation: no extra thermometer edges at the 97th and 99th percentiles (fragile round 3 gain?)",
         dict(TK4, thermo_top=()), L1(2e-4)),
        ("r4_k4_pfsq", "ablation: position classifier back to attributes + squares (round 3 gain of 0.0005 with money inputs)",
         dict(TK4, pos_feats="attrs_sq_cat"), L1(2e-4)),
        ("r4_k4_l2_1e-4", "TK4, L2 1e-4 (1e-5 and 3e-5 both leave a -0.027 gap)", TK4, L2(1e-4)),
    ],
    "r4_final": [
        ("r4_final_reg_1", "round 4 submission 1: TK4, L1 2e-4, converged (n_iter 60000, tol 1e-9)", TK4,
         dict(penalty="l1", alpha=2e-4, n_iter=60000, tol=1e-9)),
        ("r4_final_reg_2", "round 4 submission 2: TK4, L2 1e-5, converged (n_iter 60000, tol 1e-9)", TK4,
         dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9)),
    ],
    "r3_final2": [
        ("r3_final2_reg_1", "round 3 submission 1: PAT, L1 1e-4, converged (n_iter 60000, tol 1e-9)", PAT,
         dict(penalty="l1", alpha=1e-4, n_iter=60000, tol=1e-9)),
        ("r3_final2_reg_2", "round 3 submission 2: PAT, L2 1e-5, converged (n_iter 60000, tol 1e-9)", PAT,
         dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9)),
    ],
    "r3_final": [
        ("r3_final_reg_1", "round 3 submission 1: PGSTA, L1 1e-4, converged (n_iter 60000, tol 1e-9)", PGSTA,
         dict(penalty="l1", alpha=1e-4, n_iter=60000, tol=1e-9)),
        ("r3_final_reg_2", "round 3 submission 2: PGSTA, L2 1e-5, converged (n_iter 60000, tol 1e-9)", PGSTA,
         dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9)),
    ],
    # round 5: the target is a rounded latent rating; predict E[round(f)], f ~ N(Xw + b, sigma^2) (eda5_errors.py)
    "r5_link": [
        (f"r5_link_s{s}", f"TK4 L1 2e-4 + rounded-mean prediction, sigma {s}", TK4, dict(L1R4, round_sigma=s))
        for s in (0.2, 0.22)
    ],
    "r5_link_a": [
        (f"r5_link_s0.22_l1_{a:g}", f"TK4 + rounded-mean sigma 0.22, L1 {a:g}", TK4, dict(L1R4, alpha=a, round_sigma=0.22))
        for a in (1e-4, 3e-4)
    ] + [("r5_link_s0.22_l2_1e-5", "TK4 + rounded-mean sigma 0.22, L2 1e-5 (penalty hedge)", TK4,
          dict(penalty="l2", alpha=1e-5, n_iter=20000, tol=1e-7, round_sigma=0.22))],
    # round 5 plateau runs on the segment-sigma link (r5_final_regression_1)
    "r5_seg": [
        (f"r5_seg_{nm}", hyp, cfg, dict(L1R4, round_sigma=0.21, sigma_seg=0.26, **kw))
        for nm, hyp, cfg, kw in [
            ("l1_3e-4", "segment-sigma link, L1 3e-4", TK4, dict(alpha=3e-4)),
            ("l1_1.5e-4", "segment-sigma link, L1 1.5e-4", TK4, dict(alpha=1.5e-4)),
            ("k6", "segment-sigma link, 6 score-test varying-coefficient pairs", dict(TK4, thermo_x_k=6), {}),
            ("both", "segment-sigma link, own intercept for rows missing both money columns", dict(TK4, nan_both=True), {}),
            ("bins20", "segment-sigma link, thermometer 20 bins", dict(TK4, thermo_bins=20), {}),
        ]
    ],
}

if __name__ == "__main__":
    for g in sys.argv[1:]:
        print(f"== {g}")
        run(GROUPS[g])
