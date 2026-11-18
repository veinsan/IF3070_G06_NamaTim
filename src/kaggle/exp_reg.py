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
    def fp(dtr, ytr, dfs):
        prep = RegPrep(**prep_cfg).fit(dtr, ytr)
        m = LinearRegressionGD(**kw).fit(prep.transform(dtr), ytr)
        out = [m.predict(prep.transform(d)) for d in dfs]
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
}

if __name__ == "__main__":
    for g in sys.argv[1:]:
        print(f"== {g}")
        run(GROUPS[g])
