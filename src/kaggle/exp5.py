"""Round 5 experiments (K-04): kernel SVM / SVR, KNN, and trees on cached fold matrices (src/kaggle/foldcache.py).

Run: python -m src.kaggle.exp5 <group> [<group> ...]
Full runs (15 folds) append to output/experiments/<task>_results.jsonl like every earlier round, so cv.paired() and
summary.py compare them with the round 4 references. Screens on the 5 seed-0 folds go to r5_screen.jsonl.
"""
import json
import sys

import numpy as np

from src.kaggle.cv import ROOT, load_results, log_result
from src.kaggle.foldcache import cached_cv
from src.kaggle.knn import KNN, RegressionTree
from src.kaggle.svm import SVC, SVR

REF = {"cls": "r4_pb_en", "reg": "r4_k4_l1_2e-4"}  # printed paired reference; logs compare against the round 5 bests
SCREEN = ROOT / "output" / "experiments" / "r5_screen.jsonl"
S0 = range(5)  # seed 0 folds


def _stack(blocks, X):
    keys = list(dict.fromkeys(k for k, _ in blocks))
    offs, o = {}, 0
    for k in keys:
        offs[k] = np.arange(o, o + X[k].shape[1]); o += X[k].shape[1]
    return keys, offs


def _cols(blocks, offs, meta):
    """Column index of each block in the stacked matrix; 'sel' keeps only the columns of one ClsPrep block kind
    (for example 'raw' drops the NaN indicators of the z space)."""
    out = []
    for k, b in blocks:
        b = dict(b)
        sel = b.pop("sel", None)
        if sel is None:
            cols = offs[k]
        elif isinstance(sel, str):
            cols = offs[k][meta[k]["kinds"] == sel]
        else:  # a list of column names (a feature group)
            cols = offs[k][np.isin(meta[k]["names"], list(sel))]
        out.append(dict(b, cols=cols))
    return out


def svc(blocks, C, eps=1e-3, dtype=np.float32, **svc_kw):
    """blocks: [(cache key, kernel block dict)]; the matrices of the keys are stacked and each block sees its key.
    svc_kw: loss / edit options of SVC."""
    def fn(Xtr, ytr, Xva, meta):
        keys, offs = _stack(blocks, Xtr)
        A = np.hstack([Xtr[k] for k in keys]).astype(float)
        B = np.hstack([Xva[k] for k in keys]).astype(float)
        m = SVC(C=C, blocks=_cols(blocks, offs, meta), eps=eps, dtype=dtype, platt=False, **svc_kw).fit(A, ytr)
        th = [b.get("theta") for b in m.blocks_ if b.get("theta") is not None]
        info = dict(n_sv=m.n_sv_, n_bound=m.n_bound_, iters=m.n_iter_, theta=[t.round(4).tolist() for t in th],
                    removed=m.n_removed_)
        return m.decision_function(A), m.decision_function(B), info
    return fn


def svr(blocks, C, epsilon, eps=1e-3, dtype=np.float32, clip=(47, 91)):
    def fn(Xtr, ytr, Xva, meta):
        keys, offs = _stack(blocks, Xtr)
        A = np.hstack([Xtr[k] for k in keys]).astype(float)
        B = np.hstack([Xva[k] for k in keys]).astype(float)
        m = SVR(C=C, epsilon=epsilon, blocks=_cols(blocks, offs, meta), eps=eps, dtype=dtype).fit(A, ytr)
        return np.clip(m.predict(A), *clip), np.clip(m.predict(B), *clip), dict(n_sv=m.n_sv_, iters=m.n_iter_)
    return fn


def plain(make, key, sel=None, clip=None):
    """Any from-scratch model on one cached matrix. sel: 'raw' keeps the ClsPrep raw block; 'num' keeps the plain
    numeric columns of the regression map (no one-hot, interaction, thermometer, or indicator columns)."""
    def fn(Xtr, ytr, Xva, meta):
        A, B = Xtr[key].astype(float), Xva[key].astype(float)
        if sel == "raw":
            c = meta[key]["kinds"] == "raw"
        elif sel == "num":
            c = np.array([not any(t in n for t in ("=", "*", "thr_", "nan_", "rep_")) for n in meta[key]["names"]])
        else:
            c = slice(None)
        m = make().fit(A[:, c], ytr)
        f = (lambda X: m.predict_proba(X)[:, 1]) if hasattr(m, "predict_proba") else m.predict
        pa, pb = f(A[:, c]), f(B[:, c])
        if clip:
            pa, pb = np.clip(pa, *clip), np.clip(pb, *clip)
        return pa, pb, dict(iters=0, n_sv=0)
    return fn


def run(task, name, hyp, keys, fn, cfg, ks=None, n_jobs=15):
    res = cached_cv(task, keys, fn, ks=ks, n_jobs=n_jobs)
    info = res.pop("info")
    ks_ = res.pop("ks")
    ref = load_results(task)[REF[task]]
    d = np.array(res["folds"]) - np.array(ref["folds"])[ks_]
    sgn = 1 if task == "cls" else -1
    pm, se = float(d.mean()), float(2 * d.std(ddof=1) / np.sqrt(len(d)))
    tag = "*" if sgn * pm > se else ""
    it = [i.get("iters") for i in info]
    nsv = [i.get("n_sv") for i in info]
    print(f"{name:34s} cv={res['cv']:.5f} gap={res['gap']:+.5f} vs {REF[task]} {pm:+.5f} ± {se:.5f}{tag} "
          f"iters~{int(np.median(it))} nsv~{int(np.median(nsv))} ({res['secs']}s)", flush=True)
    if ks is None:
        log_result(task, name, hyp, cfg, res)
    else:
        with open(SCREEN, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(task=task, name=name, hypothesis=hyp, cfg=cfg, ks=ks_, paired=[pm, se], **res),
                               default=str) + "\n")
    return res, info


def rbf(g, w=1.0):
    return dict(kind="rbf", gamma=g, weight=w)


GROUPS = {
    # screen: plain RBF SVM on the raw space (log1p, pattern imputation, z-score, NaN indicators), seed 0 folds
    "s_rbf": [(f"r5s_rbf_g{g}_C{C}", "RBF SVM on the raw z space", ["z"], [("z", rbf(g))], C)
              for g in (0.003, 0.01, 0.03) for C in (1.0, 3.0, 10.0)],
    # screen: linear kernel on the round 4 feature map (C ~ 1 / (n alpha) = 0.05 matches the LR penalty)
    "s_lin": [(f"r5s_lin_pb_C{C}", "linear SVM on the round 4 LR feature map", ["pb"], [("pb", dict(kind="linear"))], C)
              for C in (0.003, 0.005, 0.01, 0.03, 0.1)],
    # screen: one SVM with the combined kernel K = K_lin(pb) + w K_rbf(z)
    "s_mix": [(f"r5s_mix_C{C}_w{w}_g{g}", "linear(pb) + w rbf(z)", ["pb", "z"], [("pb", dict(kind="linear")), ("z", rbf(g, w))], C)
              for C in (0.005, 0.01) for w in (10.0, 50.0, 200.0) for g in (0.003, 0.01)],
    # full 15-fold grid of the combined kernel (fast: one fit is a few seconds on the cached matrices)
    "mix": [(f"r5_mix_C{C}_w{w:g}_g{g}", "one SVM, kernel K_lin(pb) + w K_rbf(z)", ["pb", "z"],
             [("pb", dict(kind="linear")), ("z", rbf(g, w))], C)
            for C in (0.005, 0.01, 0.02) for w in (200.0, 500.0, 1000.0, 2000.0) for g in (0.01, 0.02, 0.04)],
    "mix2": [(f"r5_mix_C{C}_w{w:g}_g{g}", "one SVM, kernel K_lin(pb) + w K_rbf(z), more local RBF", ["pb", "z"],
              [("pb", dict(kind="linear")), ("z", rbf(g, w))], C)
             for C in (0.005, 0.01, 0.02) for w in (100.0, 200.0, 300.0) for g in (0.06, 0.1, 0.2)],
}

M_REF = "r5_mix_C0.01_w200_g0.06"
GROUPS["mixv"] = [
    ("r5_mixv_raw", "M_REF with the RBF on the raw columns only (no NaN indicators)", ["pb", "z"],
     [("pb", dict(kind="linear")), ("z", dict(rbf(0.06, 200.0), sel="raw"))], 0.01),
    ("r5_mixv_zm", "M_REF with the RBF on the median-imputed z space", ["pb", "zm"],
     [("pb", dict(kind="linear")), ("zm", rbf(0.06, 200.0))], 0.01),
    ("r5_mixv_b3", "M_REF with the round 3 linear map (30 pairs, no bit x column products)", ["b3", "z"],
     [("b3", dict(kind="linear")), ("z", rbf(0.06, 200.0))], 0.01),
    ("r5_mixv_spa", "M_REF with the round 2 additive linear map (no pairs)", ["spa", "z"],
     [("spa", dict(kind="linear")), ("z", rbf(0.06, 200.0))], 0.01),
    ("r5_mixv_g0.05_w300", "finer grid", ["pb", "z"], [("pb", dict(kind="linear")), ("z", rbf(0.05, 300.0))], 0.01),
    ("r5_mixv_g0.08_w300", "finer grid", ["pb", "z"], [("pb", dict(kind="linear")), ("z", rbf(0.08, 300.0))], 0.01),
    ("r5_mixv_g0.06_w400", "finer grid", ["pb", "z"], [("pb", dict(kind="linear")), ("z", rbf(0.06, 400.0))], 0.01),
]

def nca(g, w, it, n_sub=3000, **kw):
    """ARD-RBF block whose relative feature weights come from diagonal NCA on the training fold (bandwidth g)."""
    return dict(kind="ard", gamma=g, weight=w, learn="nca", norm=True, sel="raw",
                learn_kw=dict(n_iter=it, n_sub=n_sub), **kw)


GROUPS["nca"] = [(f"r5_nca{it}_g0.06_w200", f"M_REF with NCA feature weights ({it} iterations) in the RBF block",
                  ["pb", "z"], [("pb", dict(kind="linear")), ("z", nca(0.06, 200.0, it))], 0.01) for it in (60, 100, 150)]

N_REF = "r5_nca60_g0.06_w200"
GROUPS["nca2"] = [
    (f"r5_nca60_g{g}_w{w:g}_C{C}", "tuning around the NCA kernel", ["pb", "z"],
     [("pb", dict(kind="linear")), ("z", nca(g, w, 60))], C)
    for g, w, C in ((0.04, 200.0, 0.01), (0.08, 200.0, 0.01), (0.1, 200.0, 0.01), (0.06, 100.0, 0.01),
                    (0.06, 400.0, 0.01), (0.06, 200.0, 0.005), (0.06, 200.0, 0.02))
] + [("r5_nca60_sub5000", "NCA on 5,000 training rows instead of 3,000", ["pb", "z"],
      [("pb", dict(kind="linear")), ("z", nca(0.06, 200.0, 60, n_sub=5000))], 0.01)]

def final_fp(task, cfg):
    """fit_predict for cv.repeated_cv with the exact submission pipeline of submit.FINAL (float64 preprocessing)."""
    from src.kaggle.models import LinearRegressionGD
    from src.kaggle.prep import RegPrep
    from src.kaggle.submit import Y_MAX, Y_MIN, sigma_rows, support_rows, svc_matrices

    def fp(dtr, ytr, dfs):
        if task == "cls":
            _, blocks, Xtr, Xs = svc_matrices(cfg, dtr, ytr, dfs)
            m = SVC(C=cfg["C"], blocks=blocks, dtype=np.float32).fit(Xtr, ytr)
            return [m.predict_proba(X)[:, 1] for X in Xs]
        prep = RegPrep(**cfg["prep"]).fit(dtr, ytr)
        m = LinearRegressionGD(**cfg["model"]).fit(prep.transform(dtr), ytr)
        return [np.clip(m.predict(prep.transform(d), round_sigma=sigma_rows(cfg, d), support=support_rows(cfg, d)), Y_MIN, Y_MAX)
                for d in dfs]
    return fp


def run_final(names):
    from src.kaggle import exp_cls, exp_reg
    from src.kaggle.cv import repeated_cv
    from src.kaggle.submit import FINAL
    for name in names:
        task = "cls" if name.startswith("classification") else "reg"
        df, y = (exp_cls if task == "cls" else exp_reg).load()
        # the NCA kernel needs about 2 GB per worker, so classification runs 6 folds at a time
        res = repeated_cv(task, df, y, final_fp(task, FINAL[name]), n_jobs=6 if task == "cls" else -1)
        log_result(task, f"r5_final_{name}", f"round 5 {name}, exact submission pipeline", FINAL[name], res)


# KNN and tree runs (K-04): (name, hypothesis, task, cache key, model factory, column selection)
OTHER = {
    "knn": [
        (f"r5_knn_k{k}_{lw or 'plain'}", f"KNN k={k}, distance-weighted, Euclidean, weights {lw}", "cls", "z",
         (lambda k=k, lw=lw: KNN(k=k, learn=lw, nca_kw=dict(n_iter=60))), "raw")
        for k in (15, 30) for lw in (None, "nca")
    ] + [
        (f"r5_knnreg_k{k}_{lw or 'plain'}", f"KNN regression k={k}, distance-weighted, weights {lw}", "reg", "tk4",
         (lambda k=k, lw=lw: KNN(k=k, learn=lw, task="reg")), "num")
        for k in (10, 20) for lw in (None, "corr")
    ] + [
        (f"r5_tree_d{d}_l{l}", f"CART regression tree depth {d}, min leaf {l}", "reg", "tk4",
         (lambda d=d, l=l: RegressionTree(max_depth=d, min_samples_leaf=l)), "num")
        for d, l in ((10, 10), (14, 5))
    ],
}

GROUPS["nca3"] = [
    ("r5_nca60_suball", "NCA on every training row of the fold (no subsample)", ["pb", "z"],
     [("pb", dict(kind="linear")), ("z", nca(0.06, 200.0, 60, n_sub=10 ** 6))], 0.01, dict(n_jobs=6)),
]

NSUB = 5000  # plateau runs use the 5,000-row NCA (r5_nca60_sub5000, same CV as every row, a third of the memory)
LIN = ("pb", dict(kind="linear"))
GROUPS["nca4"] = [(f"r5_p_{nm}", hyp, keys, blocks, C, dict(n_jobs=10)) for nm, hyp, keys, blocks, C in [
    ("g0.04", "plateau: bandwidth 0.04", ["pb", "z"], [LIN, ("z", nca(0.04, 200.0, 60, n_sub=NSUB))], 0.01),
    ("w300", "plateau: RBF weight 300", ["pb", "z"], [LIN, ("z", nca(0.06, 300.0, 60, n_sub=NSUB))], 0.01),
    ("C0.02", "plateau: C 0.02", ["pb", "z"], [LIN, ("z", nca(0.06, 200.0, 60, n_sub=NSUB))], 0.02),
    ("it100", "plateau: 100 NCA iterations", ["pb", "z"], [LIN, ("z", nca(0.06, 200.0, 100, n_sub=NSUB))], 0.01),
    ("zm", "plateau: RBF block on the median-imputed z space", ["pb", "zm"], [LIN, ("zm", nca(0.06, 200.0, 60, n_sub=NSUB))], 0.01),
    ("nanind", "plateau: NaN indicators kept in the NCA / RBF block", ["pb", "z"],
     [LIN, ("z", dict(nca(0.06, 200.0, 60, n_sub=NSUB), sel=None))], 0.01),
    ("poly2", "plateau: + a degree-2 polynomial block on z (global pairwise interactions)", ["pb", "z"],
     [LIN, ("z", nca(0.06, 200.0, 60, n_sub=NSUB)), ("z", dict(kind="poly", degree=2, gamma=0.01, coef0=1.0, weight=1.0, sel="raw"))], 0.01),
    ("b3", "plateau: round 3 linear map (no bit x column products) with the NCA RBF block", ["b3", "z"],
     [("b3", dict(kind="linear")), ("z", nca(0.06, 200.0, 60, n_sub=NSUB))], 0.01),
]]

# plateau runs on the new best r5_p_w300 (NCA on 5,000 rows, w 300)
GROUPS["nca5"] = [(f"r5_q_{nm}", hyp, ["pb", "z"], [LIN, ("z", nca(g, w, it, n_sub=NSUB))], C, dict(n_jobs=10))
                  for nm, hyp, g, w, it, C in [
                      ("w400", "plateau on w300: w 400", 0.06, 400.0, 60, 0.01),
                      ("w500", "plateau on w300: w 500", 0.06, 500.0, 60, 0.01),
                      ("g0.05", "plateau on w300: gamma 0.05", 0.05, 300.0, 60, 0.01),
                      ("g0.04_w400", "plateau on w300: gamma 0.04, w 400", 0.04, 400.0, 60, 0.01),
                      ("it100", "plateau on w300: 100 NCA iterations", 0.06, 300.0, 100, 0.01),
                      ("C0.005", "plateau on w300: C 0.005", 0.06, 300.0, 60, 0.005),
                  ]]

# plateau runs on the new best r5_q_g0.05 (NCA on 5,000 rows, gamma 0.05, w 300)
GROUPS["nca6"] = [(f"r5_s_{nm}", hyp, ["pb", "z"], [LIN, ("z", nca(g, w, it, n_sub=NSUB))], C, dict(n_jobs=10))
                  for nm, hyp, g, w, it, C in [
                      ("g0.045", "plateau on g0.05: gamma 0.045", 0.045, 300.0, 60, 0.01),
                      ("g0.055", "plateau on g0.05: gamma 0.055", 0.055, 300.0, 60, 0.01),
                      ("w250", "plateau on g0.05: w 250", 0.05, 250.0, 60, 0.01),
                      ("w400", "plateau on g0.05: w 400", 0.05, 400.0, 60, 0.01),
                      ("C0.02", "plateau on g0.05: C 0.02", 0.05, 300.0, 60, 0.02),
                      ("C0.007", "plateau on g0.05: C 0.007", 0.05, 300.0, 60, 0.007),
                      ("it40", "plateau on g0.05: 40 NCA iterations", 0.05, 300.0, 40, 0.01),
                  ]]

# round 5b: label-noise handling and loss variants on the best kernel (r5_q_g0.05, NCA on 5,000 rows)
BEST_BLOCKS = [LIN, ("z", nca(0.05, 300.0, 60, n_sub=NSUB))]
GROUPS["noise"] = [(f"r5b_{nm}", hyp, ["pb", "z"], BEST_BLOCKS, C, dict(n_jobs=6, **kw)) for nm, hyp, C, kw in [
    ("enn10_0.9", "ENN editing in the NCA space, k 10, drop when >= 90% of neighbours disagree", 0.01, dict(edit=dict(k=10, frac=0.9))),
    ("enn10_0.8", "ENN editing, k 10, >= 80% disagree", 0.01, dict(edit=dict(k=10, frac=0.8))),
    ("enn20_0.85", "ENN editing, k 20, >= 85% disagree", 0.01, dict(edit=dict(k=20, frac=0.85))),
    ("l2_C0.01", "squared hinge (L2-SVM), C 0.01", 0.01, dict(loss="l2")),
    ("l2_C0.003", "squared hinge (L2-SVM), C 0.003", 0.003, dict(loss="l2")),
]]

# feature groups of the data dictionary (docs/KAGGLE.md section 5)
_C = [c for c in open(__import__("src.kaggle.cv", fromlist=["DATA"]).DATA["cls"] / "train.csv", encoding="utf-8").readline().strip().split(",")
      if c not in ("id", "target")]
FG = {
    "url": _C[:_C.index("jumlah_redirect_eksternal") + 1] + ["rasio_digit_url", "rasio_digit_host"],
    "text": _C[_C.index("panjang_kata_mentah"):_C.index("laporan_statistik") + 1] + ["rata_kata_mentah", "rata_kata_host", "rata_kata_path"],
    "page": _C[_C.index("jumlah_hyperlink"):_C.index("domain_dengan_copyright") + 1] + _C[_C.index("rasio_hyperlink_internal"):],
    "ext": _C[_C.index("domain_terdaftar_whois"):_C.index("peringkat_halaman") + 1],
}
assert sum(len(v) for v in FG.values()) == len(_C) and len(set(sum(FG.values(), []))) == len(_C)
GRP = lambda w, g=0.05: [("z", dict(nca(g, w, 60, n_sub=NSUB), sel=FG[k])) for k in FG]
FULL = lambda g, w, it=30: ("z", dict(nca(g, w, 60, n_sub=NSUB), learn="nca_full", full_kw=dict(n_sub=3000, n_iter=it)))
GROUPS["kern"] = [(f"r5b_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=6)) for nm, hyp, blocks in [
    ("grp_w75", "+ one NCA-RBF block per feature group (4 x w 75) next to the full NCA block", BEST_BLOCKS + GRP(75.0)),
    ("grp_only_w100", "linear + one NCA-RBF block per feature group (4 x w 100), no full block", [LIN] + GRP(100.0)),
    ("full_it30", "full NCA projection (refined from the diagonal, 30 iterations)", [LIN, FULL(0.05, 300.0)]),
    ("full_it80", "full NCA projection, 80 iterations", [LIN, FULL(0.05, 300.0, 80)]),
]]

GROUPS["ramp"] = [(f"r5b_ramp_s{s_}", f"ramp loss by CCCP, s {s_} (rows with margin below s stop pulling the boundary)",
                   ["pb", "z"], BEST_BLOCKS, 0.01, dict(n_jobs=6, ramp=dict(s=s_))) for s_ in (-1.0, -0.5, 0.0)]

GROUPS["multi"] = [(f"r5b_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=8)) for nm, hyp, blocks in [
    ("ms_local", "+ a second, very local NCA-RBF block (gamma 0.2, w 100)", BEST_BLOCKS + [("z", nca(0.2, 100.0, 60, n_sub=NSUB))]),
    ("ms_broad", "+ a second, broad NCA-RBF block (gamma 0.015, w 300)", BEST_BLOCKS + [("z", nca(0.015, 300.0, 60, n_sub=NSUB))]),
    ("rbf_pb", "+ an RBF block on the round 4 feature map itself (gamma 0.002, w 100)", BEST_BLOCKS + [("pb", rbf(0.002, 100.0))]),
]]

NLOG = lambda g, w, it: ("z", dict(nca(g, w, it, n_sub=NSUB), learn_kw=dict(n_iter=it, n_sub=NSUB, obj="log")))
GROUPS["ncalog"] = [(f"r5b_ncalog_it{it}_g{g}", f"NCA with the log-likelihood objective, {it} iterations, gamma {g}", ["pb", "z"],
                     [LIN, NLOG(g, 300.0, it)], 0.01, dict(n_jobs=8)) for it, g in ((60, 0.05), (30, 0.05), (60, 0.04))]

# around the new best r5b_rbf_pb (BEST_BLOCKS + RBF on the round 4 map, gamma 0.002, w 100)
GROUPS["rbfpb"] = [(f"r5c_pb_g{g}_w{w:g}", f"RBF block on the round 4 map, gamma {g}, w {w:g}", ["pb", "z"],
                    BEST_BLOCKS + [("pb", rbf(g, w))], 0.01, dict(n_jobs=8))
                   for g, w in ((0.001, 100.0), (0.004, 100.0), (0.002, 50.0), (0.002, 200.0))]

GROUPS["rbfpb2"] = [(f"r5c_pb_g{g}_w{w:g}", f"RBF block on the round 4 map, gamma {g}, w {w:g}", ["pb", "z"],
                     BEST_BLOCKS + [("pb", rbf(g, w))], 0.01, dict(n_jobs=8))
                    for g, w in ((0.008, 100.0), (0.016, 100.0), (0.004, 200.0), (0.008, 200.0))]

# plateau runs on the new best r5c_pb_g0.004_w100 (linear + NCA-RBF on z + RBF on the round 4 map)
PB3 = BEST_BLOCKS + [("pb", rbf(0.004, 100.0))]
GROUPS["pbplat"] = [(f"r5c_p_{nm}", hyp, ["pb", "z"], blocks, C, dict(n_jobs=8)) for nm, hyp, blocks, C in [
    ("C0.02", "3-block kernel, C 0.02", PB3, 0.02),
    ("C0.005", "3-block kernel, C 0.005", PB3, 0.005),
    ("zw200", "3-block kernel, NCA-RBF weight 200", [LIN, ("z", nca(0.05, 200.0, 60, n_sub=NSUB)), ("pb", rbf(0.004, 100.0))], 0.01),
    ("zg0.06", "3-block kernel, NCA-RBF gamma 0.06", [LIN, ("z", nca(0.06, 300.0, 60, n_sub=NSUB)), ("pb", rbf(0.004, 100.0))], 0.01),
    ("no_z", "linear + RBF on the round 4 map only (no NCA-RBF block)", [LIN, ("pb", rbf(0.004, 300.0))], 0.01),
]]

# round 5c: AGOP feature weights (Recursive Feature Machine) and a weighted Laplacian kernel, on the 3-block best
PBB = ("pb", rbf(0.004, 100.0))
AG = lambda g, w, p=0.5, r=2: ("z", dict(kind="ard", gamma=g, weight=w, learn="agop", norm=True, sel="raw",
                                         learn_kw=dict(n_sub=3000, rounds=r, power=p)))
LAP = lambda g, w, learn="nca": ("z", dict(kind="lap", gamma=g, weight=w, learn=learn, norm=True, sel="raw",
                                            learn_kw=dict(n_iter=60, n_sub=NSUB) if learn == "nca" else dict(n_sub=3000)))
GROUPS["agop"] = [(f"r5d_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=8)) for nm, hyp, blocks in [
    ("agop_p0.5_r2", "AGOP feature weights (power 0.5, 2 rounds) instead of NCA in the RBF block", [LIN, AG(0.05, 300.0), PBB]),
    ("agop_p1_r2", "AGOP feature weights, power 1", [LIN, AG(0.05, 300.0, 1.0), PBB]),
    ("agop_p0.5_r1", "AGOP feature weights, 1 round", [LIN, AG(0.05, 300.0, 0.5, 1), PBB]),
    ("lap_nca_g0.02", "weighted Laplacian (L1) kernel with NCA weights instead of the NCA-RBF, gamma 0.02", [LIN, LAP(0.02, 300.0), PBB]),
    ("lap_nca_g0.05", "weighted Laplacian kernel with NCA weights, gamma 0.05", [LIN, LAP(0.05, 300.0), PBB]),
    ("lap_agop_g0.03", "weighted Laplacian kernel with AGOP weights, gamma 0.03", [LIN, LAP(0.03, 300.0, "agop"), PBB]),
]]

GROUPS["lap2"] = [(f"r5d_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=8)) for nm, hyp, blocks in [
    ("lap_nca_g0.08", "weighted Laplacian kernel with NCA weights, gamma 0.08", [LIN, LAP(0.08, 300.0), PBB]),
    ("lap_nca_g0.12", "weighted Laplacian kernel with NCA weights, gamma 0.12", [LIN, LAP(0.12, 300.0), PBB]),
    ("rbf_plus_lap", "3-block best + a Laplacian NCA block (gamma 0.05, w 100)", BEST_BLOCKS + [PBB, LAP(0.05, 100.0)]),
]]

# around the new best r5d_rbf_plus_lap (linear + NCA-RBF on z + RBF on the map + NCA-Laplacian on z)
GROUPS["lap3"] = [(f"r5e_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=8)) for nm, hyp, blocks in [
    ("lap_w200", "4-block, Laplacian w 200", BEST_BLOCKS + [PBB, LAP(0.05, 200.0)]),
    ("lap_w50", "4-block, Laplacian w 50", BEST_BLOCKS + [PBB, LAP(0.05, 50.0)]),
    ("lap_g0.08", "4-block, Laplacian gamma 0.08", BEST_BLOCKS + [PBB, LAP(0.08, 100.0)]),
    ("lap_g0.03", "4-block, Laplacian gamma 0.03", BEST_BLOCKS + [PBB, LAP(0.03, 100.0)]),
    ("lap_w200_g0.08", "4-block, Laplacian w 200, gamma 0.08", BEST_BLOCKS + [PBB, LAP(0.08, 200.0)]),
]]

GROUPS["lap4"] = [(f"r5e_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=8)) for nm, hyp, blocks in [
    ("lap_w300", "4-block, Laplacian w 300", BEST_BLOCKS + [PBB, LAP(0.05, 300.0)]),
    ("lap_w400", "4-block, Laplacian w 400", BEST_BLOCKS + [PBB, LAP(0.05, 400.0)]),
    ("lap_w300_rbf200", "4-block, Laplacian w 300, NCA-RBF w 200", [LIN, ("z", nca(0.05, 200.0, 60, n_sub=NSUB)), PBB, LAP(0.05, 300.0)]),
]]

GROUPS["lap5"] = [(f"r5e_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=8)) for nm, hyp, blocks in [
    ("lap_w500", "4-block, Laplacian w 500", BEST_BLOCKS + [PBB, LAP(0.05, 500.0)]),
    ("lap_w700", "4-block, Laplacian w 700", BEST_BLOCKS + [PBB, LAP(0.05, 700.0)]),
]]

# round 5e: a degree-2 polynomial kernel on the thermometer map = every product of two threshold bits (all quadrant
# interactions, the kernel form of depth-2 trees summed with an L2 penalty), as one more block of the same SVM
B4 = BEST_BLOCKS + [PBB, LAP(0.05, 300.0)]
POLYPB = lambda w, g: ("pb", dict(kind="poly", degree=2, gamma=g, coef0=0.0, weight=w))
GROUPS["polypb"] = [(f"r5f_{nm}", hyp, ["pb", "z"], blocks, 0.01, dict(n_jobs=8)) for nm, hyp, blocks in [
    ("poly2pb_w20_g1e-3", "4-block + poly-2 on the map (gamma 1e-3, w 20)", B4 + [POLYPB(20.0, 1e-3)]),
    ("poly2pb_w100_g1e-3", "4-block + poly-2 on the map (gamma 1e-3, w 100)", B4 + [POLYPB(100.0, 1e-3)]),
    ("poly2pb_w400_g1e-3", "4-block + poly-2 on the map (gamma 1e-3, w 400)", B4 + [POLYPB(400.0, 1e-3)]),
]]

GROUPS["b4plat"] = [(f"r5f_p_{nm}", hyp, ["pb", "z"], blocks, C, dict(n_jobs=8)) for nm, hyp, blocks, C in [
    ("C0.02", "4-block, C 0.02", B4, 0.02),
    ("ncag0.06", "4-block, NCA-RBF gamma 0.06", [LIN, ("z", nca(0.06, 300.0, 60, n_sub=NSUB)), PBB, LAP(0.05, 300.0)], 0.01),
    ("lapg0.04", "4-block, Laplacian gamma 0.04", BEST_BLOCKS + [PBB, LAP(0.04, 300.0)], 0.01),
    ("pbg0.008", "4-block, map RBF gamma 0.008", BEST_BLOCKS + [("pb", rbf(0.008, 100.0)), LAP(0.05, 300.0)], 0.01),
]]

if __name__ == "__main__":
    if sys.argv[1] == "final":
        run_final(sys.argv[2:])
        sys.exit()
    for grp in [g for g in sys.argv[1:] if g in OTHER]:
        for name, hyp, task, key, make, sel in OTHER[grp]:
            run(task, name, hyp, [key], plain(make, key, sel, clip=(47, 91) if task == "reg" else None),
                dict(key=key, model=hyp, sel=sel))
    for grp in [g for g in sys.argv[1:] if g not in OTHER]:
        for name, hyp, keys, blocks, C, *opt in GROUPS[grp]:
            kw = opt[0] if opt else {}
            task = kw.pop("task", "cls")
            ks = kw.pop("ks", S0 if name.startswith("r5s_") else None)
            nj = kw.pop("n_jobs", 15)
            fn = svc(blocks, C, **kw) if task == "cls" else svr(blocks, C, **kw)
            run(task, name, hyp, keys, fn, dict(keys=keys, blocks=blocks, C=C, **kw), ks=ks, n_jobs=nj)
