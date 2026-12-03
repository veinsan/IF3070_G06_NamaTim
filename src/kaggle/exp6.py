"""Round 6 classification harness: cache the current best single-SVM kernel per fold, then screen extra blocks.

The first reference is the uploaded supervised-interval SVM (`exp_cls_intervals`, setting 'interval', CV 0.993228):
domain-sharp kernel (NCA power 1.5) + 150 x histogram block + 150 x interval block, one SMO fit, C 0.01.
Every statistic (NCA weights, bins, intervals) comes from the training fold only. Each variant that passed 2 SE was
promoted into the cache, in this order: reweight ncalap=450, segment_nca w=150, group_scale kind=6 m=0.5, which gives
the kernel of `final_cls.FinalSVM` (CV 0.993322 on the cached folds).

    python -m src.kaggle.exp6 cache            # build data/cache_r6/cls_best_<k>.npy and output/eda/oof_r6_cls.npz
    python -m src.kaggle.exp6 run <variant>... # paired 15-fold comparison against the cached reference
    python -m src.kaggle.exp6 promote <variant> --opt k=v  # make a variant the new cached reference
"""
import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.kaggle.cv import ROOT, make_splits
from scipy.spatial.distance import cdist

from src.kaggle.final_cls import adaptive_bins, domain_profile, map_features
from src.kaggle.foldcache import load_fold
from src.kaggle.submit import read
from src.kaggle.svm import smo

# ---- reference-kernel helpers of the uploaded interval SVM (copied from the archived experiment scripts) ----


def domain_svm_kernel(query, train, theta, metric_power=1.):
    if metric_power != 1.:
        theta = theta**metric_power
        theta *= .05 / theta.mean()
    pb, raw, dom, present = query
    base, ref, centers, available = train
    lap = np.sqrt(theta)
    lap *= .05 / lap.mean()
    sq = (base**2).sum(1)
    result = np.empty((len(pb), len(base)), dtype=np.float32)
    for start in range(0, len(pb), 350):
        part = slice(start, start + 350)
        linear = pb[part] @ base.T
        dist = np.maximum((pb[part]**2).sum(1)[:, None] + sq - 2 * linear, 0)
        rbf = cdist(raw[part]*np.sqrt(theta), ref*np.sqrt(theta), "sqeuclidean")
        taxi = cdist(raw[part]*lap, ref*lap, "cityblock")
        result[part] = linear + 100*np.exp(-.004*dist) + 300*np.exp(-rbf) + 300*np.exp(-taxi)
        proximity = np.exp(-.5*cdist(dom[part], centers, "sqeuclidean"))
        result[part] += 200*(proximity * present[part,None] * available).astype(np.float32)
    return result


def domain_data(pb,raw,frame):
    return (np.vstack([pb["Xtr"],pb["Xva"]]),np.vstack([raw["Xtr"],raw["Xva"]])[:,raw["kinds"]=="raw"],*domain_profile(frame))


def hist_add(gram, query, ref, weights):
    for start in range(0,len(query),320):
        sl=slice(start,start+320)
        d=np.zeros((len(query[sl]),len(ref)),dtype=np.float32)
        for j,w in enumerate(weights):
            d+=np.float32(w)*(query[sl,j,None]!=ref[:,j])
        gram[sl]+=150*np.exp(-4*d)


def interval_blocks(frame,rows,y,n):
    b,r,w=adaptive_bins(frame,rows,y,6)
    plain=np.empty((len(rows),n),np.float32);idf=np.empty_like(plain)
    energy=(r*r)@w
    for start in range(0,len(rows),250):
        sl=slice(start,start+250)
        match=np.zeros((len(b[sl]),n),np.float32);common=np.zeros_like(match)
        for i,weight in enumerate(w):
            same=(b[sl,i,None]==b[:n,i])*weight
            match+=same
            common+=same*r[sl,i,None]*r[:n,i]
        plain[sl]=np.exp(-4*(1-match))
        idf[sl]=np.exp(-4*(1-common/np.sqrt(energy[sl,None]*energy[:n])))
    return plain,idf


CACHE = ROOT / "data" / "cache_r6"
OOF = ROOT / "output" / "eda" / "oof_r6_cls.npz"
LOG = ROOT / "output" / "experiments" / "classification_results.jsonl"
C = .01


def best_gram(train, y, tr, va, fold, theta):
    """Reference kernel rows (train fold + validation fold) x train fold, float32."""
    n = len(tr)
    rows = train.iloc[np.r_[tr, va]]
    x = domain_data(load_fold("cls", "pb", fold), load_fold("cls", "z", fold), rows)
    k = domain_svm_kernel(x, tuple(a[:n] for a in x), theta.astype(float), 1.5)
    _, bins, _, w = map_features(train.iloc[tr], rows, y[tr])
    hist_add(k, bins, bins[:n], w)
    k += 150 * interval_blocks(train.iloc[tr], rows, y[tr], n)[0]
    return k


def fit_decision(gram, ytr):
    n = len(ytr)
    signed = 2. * ytr - 1
    alpha, _, rho, it = smo(gram[:n], signed, -np.ones(n), C)
    coef = alpha * signed
    return gram[n:] @ coef - rho, gram[:n] @ coef - rho, alpha, rho, it


def _cache_fold(fold, tr, va):
    with threadpool_limits(limits=2):
        t0 = time.time()
        train, y, _, _ = read("cls")
        with np.load(ROOT / "output/eda/oof_r5_cls.npz", allow_pickle=True) as saved:
            theta = saved["theta"][fold]
        gram = best_gram(train, y, tr, va, fold, theta)
        np.save(CACHE / f"cls_best_{fold}.npy", gram)
        dec_va, dec_tr, alpha, rho, it = fit_decision(gram, y[tr])
        return fold, dec_va, dec_tr, alpha, rho, it, round(time.time() - t0)


def cache(n_jobs):
    CACHE.mkdir(parents=True, exist_ok=True)
    train, y, _, _ = read("cls")
    splits = make_splits("cls", train, y)
    out = Parallel(n_jobs=n_jobs)(delayed(_cache_fold)(k, tr, va) for k, (tr, va) in enumerate(splits))
    oof = np.full((len(y), 3), np.nan)
    alphas, aucs = [], []
    for fold, dec_va, dec_tr, alpha, rho, it, secs in sorted(out, key=lambda r: r[0]):
        va = splits[fold][1]
        oof[va, fold // 5] = dec_va
        alphas.append(alpha.astype(np.float32))
        aucs.append(roc_auc_score(y[va], dec_va))
        print(fold, round(aucs[-1], 6), "iters", it, "secs", secs, flush=True)
    np.savez(OOF, id=train.id.to_numpy(), y=y, oof=oof, folds=np.array(aucs),
             alpha=np.array(alphas, dtype=object), allow_pickle=True)
    print("reference CV", np.mean(aucs), "by seed", np.array(aucs).reshape(3, 5).mean(1))


# ---- candidate blocks: each returns an extra (rows x train-fold) float32 matrix, or a replacement gram ----
VARIANTS = {}


def variant(fn):
    VARIANTS[fn.__name__] = fn
    return fn


def fold_parts(train, tr, va, fold, power=1.5):
    """Raw matrices of the reference kernel: LR feature map, NCA-scaled raw space, domain profile."""
    rows = train.iloc[np.r_[tr, va]]
    pb, raw, dom, present = domain_data(load_fold("cls", "pb", fold), load_fold("cls", "z", fold), rows)
    with np.load(ROOT / "output/eda/oof_r5_cls.npz", allow_pickle=True) as saved:
        theta = saved["theta"][fold].astype(float) ** power
    theta *= .05 / theta.mean()
    lap = np.sqrt(theta)
    lap *= .05 / lap.mean()
    return pb, raw, dom, present, theta, lap


def block(train, y, tr, va, fold, which):
    """One reference block with unit weight, rows (train fold + validation fold) x train fold."""
    from scipy.spatial.distance import cdist
    n = len(tr)
    pb, raw, dom, present, theta, lap = fold_parts(train, tr, va, fold)
    if which == "linear":
        return pb @ pb[:n].T
    if which == "maprbf":
        sq = (pb ** 2).sum(1)
        return np.exp(-.004 * np.maximum(sq[:, None] + sq[:n] - 2 * (pb @ pb[:n].T), 0)).astype(np.float32)
    if which == "ncarbf":
        s = np.sqrt(theta)
        return np.exp(-cdist(raw * s, raw[:n] * s, "sqeuclidean")).astype(np.float32)
    if which == "ncalap":
        return np.exp(-cdist(raw * lap, raw[:n] * lap, "cityblock")).astype(np.float32)
    if which == "domain":
        return (np.exp(-.5 * cdist(dom, dom[:n], "sqeuclidean")) * present[:, None] * present[:n]).astype(np.float32)
    rows = train.iloc[np.r_[tr, va]]
    if which == "hist":
        _, bins, _, w = map_features(train.iloc[tr], rows, y[tr])
        out = np.zeros((len(rows), n), np.float32)
        hist_add(out, bins, bins[:n], w)
        return out / 150
    if which == "interval":
        return interval_blocks(train.iloc[tr], rows, y[tr], n)[0]
    if which == "segment":
        return segment_block(train, y, tr, va, fold)
    raise ValueError(which)


# weights of the cached reference: always the current final model (promote a variant, then update final_cls.WEIGHTS)
from src.kaggle.final_cls import WEIGHTS as REF_WEIGHTS  # noqa: E402


@variant
def c_scale(gram, train, y, test, tr, va, fold, m=1.):
    """Scaling the kernel by m is the same SVM as multiplying C by m."""
    return gram * np.float32(m)


@variant
def reweight(gram, train, y, test, tr, va, fold, **w):
    """Change the weight of reference blocks, e.g. --opt hist=250 interval=100."""
    for which, weight in w.items():
        gram += np.float32(weight - REF_WEIGHTS[which]) * block(train, y, tr, va, fold, which)
    return gram


@variant
def power(gram, train, y, test, tr, va, fold, p=2.):
    """Replace both NCA blocks by the same blocks with the NCA weights raised to p instead of 1.5."""
    for which in ("ncarbf", "ncalap"):
        gram -= np.float32(REF_WEIGHTS[which]) * block(train, y, tr, va, fold, which)
    from scipy.spatial.distance import cdist
    n = len(tr)
    _, raw, _, _, theta, lap = fold_parts(train, tr, va, fold, power=p)
    gram += np.float32(REF_WEIGHTS["ncarbf"]) * np.exp(-cdist(raw * np.sqrt(theta), raw[:n] * np.sqrt(theta), "sqeuclidean")).astype(np.float32)
    gram += np.float32(REF_WEIGHTS["ncalap"]) * np.exp(-cdist(raw * lap, raw[:n] * lap, "cityblock")).astype(np.float32)
    return gram


@variant
def product(gram, train, y, test, tr, va, fold, w=100., a="domain", b="ncarbf"):
    """Product of two blocks (a product of kernels is a kernel): high only when two rows agree in both views."""
    names = {1.: "domain", 2.: "ncarbf", 3.: "ncalap", 4.: "hist", 5.: "interval", 6.: "maprbf"}
    a, b = names.get(a, a), names.get(b, b)
    gram += np.float32(w) * block(train, y, tr, va, fold, a) * block(train, y, tr, va, fold, b)
    return gram


@variant
def domain_cond(gram, train, y, test, tr, va, fold, w=200., idx=1., pr=0., host=0.):
    """Domain block only between rows that also agree on indeks_google (idx), and softly on PageRank (pr) and
    hostname length (host): a product of the domain kernel with indicator kernels, so still PSD."""
    dom = block(train, y, tr, va, fold, "domain")
    rows = train.iloc[np.r_[tr, va]]
    factor = np.ones_like(dom)
    for col, strength in (("indeks_google", idx), ("peringkat_halaman", pr), ("panjang_hostname", host)):
        if strength:
            v = rows[col].to_numpy()
            factor *= np.float32(1 - strength) + np.float32(strength) * (v[:, None] == v[None, :len(tr)])
    gram -= np.float32(REF_WEIGHTS["domain"]) * dom
    gram += np.float32(w) * dom * factor
    return gram


@variant
def domain_signed(gram, train, y, test, tr, va, fold, b=200., col=1.):
    """+ b * dom(a, b') * s(a) s(b') with s = +1 / -1 by a binary column (default indeks_google): same-domain rows
    with the same flag become more similar, with a different flag less similar or anti-similar. dom (x) s s^T is a
    product of PSD kernels, so the sum stays PSD for b >= 0 (round 6 EDA: same-domain pairs agree on the label in
    97.5% of cases with the same Google index and in 35.4% with a different one)."""
    columns = {1.: "indeks_google", 2.: "domain_terdaftar_whois", 3.: "catatan_dns", 4.: "tld_mencurigakan"}
    rows = train.iloc[np.r_[tr, va]]
    s = (2. * rows[columns[col]].to_numpy() - 1).astype(np.float32)
    dom = block(train, y, tr, va, fold, "domain")
    gram += np.float32(b) * dom * s[:, None] * s[None, :len(tr)]
    return gram


@variant
def interval_pen(gram, train, y, test, tr, va, fold, p=6.):
    """Interval block with another log-likelihood penalty per extra interval (6 was set on the seed-0 folds)."""
    n = len(tr)
    rows = train.iloc[np.r_[tr, va]]
    b, _, w = adaptive_bins(train.iloc[tr], rows, y[tr], p)
    match = np.zeros((len(rows), n), np.float32)
    for i, weight in enumerate(w):
        match += (b[:, i, None] == b[:n, i]) * weight
    gram += np.float32(REF_WEIGHTS["interval"]) * (np.exp(-4 * (1 - match)) - block(train, y, tr, va, fold, "interval"))
    return gram


@variant
def hist_bins(gram, train, y, test, tr, va, fold, k=32., expo=.6):
    """Histogram block with k rank bins per feature and information weights raised to expo (16 and 0.6 so far)."""
    k, n = int(k), len(tr)
    rows = train.iloc[np.r_[tr, va]]
    bins, weights = [], []
    labels = y[tr]
    for col in train.drop(columns="id"):
        a = train.iloc[tr][col].to_numpy(dtype=float)
        x = rows[col].to_numpy(dtype=float)
        if col in ("usia_domain", "durasi_registrasi_domain"):
            a, x = np.where(a < 0, np.nan, a), np.where(x < 0, np.nan, x)
        sorted_a = np.sort(a[np.isfinite(a)])
        if len(sorted_a) < 2 or sorted_a[0] == sorted_a[-1]:
            continue
        def cat(v):
            pct = (np.searchsorted(sorted_a, v, side="left") + np.searchsorted(sorted_a, v, side="right")) / (2 * len(sorted_a))
            return np.where(np.isfinite(v), np.minimum((k * pct).astype(int), k - 1), k)
        cx, ca = cat(x), cat(a)
        count = np.bincount(ca, minlength=k + 1)
        pos = np.bincount(ca, weights=labels, minlength=k + 1)
        prob = (pos + 4 * labels.mean()) / (count + 4)
        prior = labels.mean()
        info = (count * (prob * np.log(prob / prior) + (1 - prob) * np.log((1 - prob) / (1 - prior)))).sum() / len(a)
        bins.append(cx)
        weights.append(max(.002, info))
    w = np.array(weights) ** expo
    w /= w.sum()
    codes = np.column_stack(bins).astype(np.uint16)
    mismatch = np.zeros((len(rows), n), np.float32)
    for j, v in enumerate(w):
        mismatch += np.float32(v) * (codes[:, j, None] != codes[:n, j])
    gram += np.float32(REF_WEIGHTS["hist"]) * (np.exp(-4 * mismatch) - block(train, y, tr, va, fold, "hist"))
    return gram


def self_similarity(train, y, tr, va, fold):
    """k(x, x) of the reference kernel for every row (train fold + validation fold)."""
    pb, _, _, present, _, _ = fold_parts(train, tr, va, fold)
    w = REF_WEIGHTS
    return ((pb.astype(float) ** 2).sum(1) + w["maprbf"] + w["ncarbf"] + w["ncalap"] + w["domain"] * present
            + w["hist"] + w["interval"] + w.get("segment", 0.))


@variant
def normalize(gram, train, y, test, tr, va, fold, t=1.):
    """Kernel normalization k(a, b) / (k(a, a) k(b, b))^(t/2) (t = 1: cosine normalization, every row at unit norm
    in feature space; Graf and Borer 2001, Shawe-Taylor and Cristianini 2004, ch. 5). Only the linear block varies in
    norm, so this mainly removes the length of the round 4 map vector from the score of a row."""
    n = len(tr)
    d = self_similarity(train, y, tr, va, fold)
    assert np.allclose(d[:n], np.diag(gram[:n]), rtol=1e-3), "self-similarity does not match the cached kernel"
    s = (d ** (-t / 2)).astype(np.float32)
    gram *= s[:, None] * s[None, :n] * np.float32(d[:n].mean() ** t)
    return gram


@variant
def indicator(gram, train, y, test, tr, va, fold, w=50., col=1.):
    """+ w [a_col == b_col] (an indicator kernel on a binary column: a separate offset per group)."""
    columns = {1.: "indeks_google", 2.: "domain_terdaftar_whois", 3.: "catatan_dns"}
    v = train.iloc[np.r_[tr, va]][columns[col]].to_numpy()
    gram += np.float32(w) * (v[:, None] == v[None, :len(tr)])
    return gram


def nca_theta(raw, labels, n_sub=3000, n_iter=60, power=1.5, seed=0):
    """Diagonal NCA weights as in FinalSVM (start 0.05, mean 0.05), then raised to power and rescaled to mean 0.05."""
    from src.kaggle.svm import learn_nca_diag
    theta, _ = learn_nca_diag(raw.astype(float), 2. * labels - 1, np.full(raw.shape[1], .05), n_sub=n_sub,
                              n_iter=n_iter, seed=seed)
    theta = (.05 * theta / theta.mean()) ** power
    return theta * .05 / theta.mean()


@variant
def segment_nca(gram, train, y, test, tr, va, fold, w=150., col=1., lap=0.):
    """+ w [s(a) == s(b)] exp(-d_s(a, b)): one NCA metric learned inside each group of a binary column (default
    indeks_google). A block-diagonal sum of kernels, so PSD. Round 4 and 5 error analysis: rows against the
    indeks_google direction carry most of the loss, so the neighbourhoods inside the two groups may need other
    feature weights than the pooled metric. lap = 1 uses the L1 distance with the square-root weights instead."""
    gram += np.float32(w) * segment_block(train, y, tr, va, fold, col, lap)
    return gram


@variant
def segment_power(gram, train, y, test, tr, va, fold, p=1.):
    """The segment block with the per-group NCA weights raised to p instead of 1.5 (replaces the reference block)."""
    gram -= np.float32(REF_WEIGHTS["segment"]) * segment_block(train, y, tr, va, fold)
    gram += np.float32(REF_WEIGHTS["segment"]) * segment_block(train, y, tr, va, fold, power=p)
    return gram


def segment_block(train, y, tr, va, fold, col=1., lap=0., power=1.5):
    """The unit-weight block of segment_nca, cached per fold in data/cache_r6/ (the NCA fits are the slow part)."""
    from scipy.spatial.distance import cdist
    path = CACHE / (f"cls_seg_{fold}_c{col:g}_l{lap:g}.npy" if power == 1.5 else
                    f"cls_seg_{fold}_c{col:g}_l{lap:g}_p{power:g}.npy")
    if path.exists():
        return np.load(path)
    columns = {1.: "indeks_google", 2.: "domain_terdaftar_whois", 3.: "catatan_dns", 4.: "alamat_ip",
               5.: "domain_di_judul"}
    n = len(tr)
    _, raw, _, _, _, _ = fold_parts(train, tr, va, fold)
    seg = train.iloc[np.r_[tr, va]][columns[col]].to_numpy()
    extra = np.zeros((len(seg), n), np.float32)
    for v in np.unique(seg[:n]):
        rows, cols = np.flatnonzero(seg == v), np.flatnonzero(seg[:n] == v)
        theta = nca_theta(raw[cols], y[tr][cols], power=power)
        if lap:
            s = np.sqrt(theta) * .05 / np.sqrt(theta).mean()
            extra[np.ix_(rows, cols)] = np.exp(-cdist(raw[rows] * s, raw[cols] * s, "cityblock"))
        else:
            s = np.sqrt(theta)
            extra[np.ix_(rows, cols)] = np.exp(-cdist(raw[rows] * s, raw[cols] * s, "sqeuclidean"))
    np.save(path, extra)
    return extra


@variant
def cond_block(gram, train, y, test, tr, va, fold, w=150., which=2., col=1.):
    """+ w block(a, b) [a_col == b_col]: a reference block counted again only between rows of the same group of a
    binary column (product with an indicator kernel, PSD). The pooled-metric ablation of segment_nca."""
    names = {1.: "domain", 2.: "ncarbf", 3.: "ncalap", 4.: "hist", 5.: "interval", 6.: "maprbf"}
    columns = {1.: "indeks_google", 2.: "domain_terdaftar_whois", 3.: "catatan_dns"}
    v = train.iloc[np.r_[tr, va]][columns[col]].to_numpy()
    gram += np.float32(w) * block(train, y, tr, va, fold, names[which]) * (v[:, None] == v[None, :len(tr)])
    return gram


@variant
def cond_local(gram, train, y, test, tr, va, fold, s=.5, col=1.):
    """All local blocks (every block but the linear one) scaled by 1 - s between rows of different groups of a binary
    column: k = linear + local (x) (1 - s [a_col != b_col]). The factor is (1 - s) + s [a_col == b_col], a positive
    mix of a constant and an indicator kernel, so the product stays PSD (round 6 EDA: same-domain pairs agree on the
    label in 97.5% of cases with the same Google index and in 35.4% with a different one)."""
    columns = {1.: "indeks_google", 2.: "domain_terdaftar_whois", 3.: "catatan_dns"}
    n = len(tr)
    v = train.iloc[np.r_[tr, va]][columns[col]].to_numpy()
    linear = block(train, y, tr, va, fold, "linear").astype(np.float32)
    gram -= linear
    gram *= np.float32(1 - s) + np.float32(s) * (v[:, None] == v[None, :n])
    gram += linear
    return gram


@variant
def group_scale(gram, train, y, test, tr, va, fold, kind=3., m=2.):
    """Linear block with one column group of the round 4 map scaled by sqrt(m): + (m - 1) phi_g(a) . phi_g(b).
    Groups (foldcache 'kinds'): 1 raw z columns, 2 NaN flags, 3 thermometer bits, 4 score-test pairs,
    5 bit x column products, 6 indeks_google x thermometer bits. Round 3 tuned this per-group scale for the
    Logistic Regression (separate penalty per block); in the hard-margin SVM it changes the margin geometry."""
    kinds = {1.: "raw", 2.: "other", 3.: "thr", 4.: "pair", 5.: "pair2", 6.: "split"}
    pb = load_fold("cls", "pb", fold)
    g = np.vstack([pb["Xtr"], pb["Xva"]])[:, pb["kinds"] == kinds[kind]].astype(np.float32)
    gram += np.float32(m - 1) * (g @ g[:len(tr)].T)
    return gram


def learn_nca_l1(X, y, lam0, n_sub=2000, n_iter=60, lr=.05, seed=0):
    """Diagonal NCA for the L1 distance d(a, b) = sum_d lam_d |a_d - b_d| (the Laplacian kernel's metric): the soft
    nearest-neighbour objective and gradient of Goldberger et al. (NIPS 2004, eq. 5) with |a_d - b_d| in place of
    (a_d - b_d)^2, Adam on log lam, as learn_nca_diag in svm.py."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sub, len(X)), replace=False)
    Xs, ys = X[idx].astype(np.float32), np.asarray(y)[idx]
    same = (ys[:, None] == ys[None, :]).astype(np.float32)
    np.fill_diagonal(same, 0)
    absdiff = Xs[:, None, :] - Xs[None, :, :]  # (m, m, d) float32: 2,000 rows -> 1.3 GB
    np.abs(absdiff, out=absdiff)
    lt = np.log(np.asarray(lam0, float))
    mom, var = np.zeros_like(lt), np.zeros_like(lt)
    best = (-np.inf, lt.copy())
    for t in range(1, n_iter + 1):
        lam = np.exp(lt).astype(np.float32)
        D = absdiff @ lam
        np.fill_diagonal(D, np.inf)
        D -= D.min(1, keepdims=True)
        P = np.exp(-D)
        P /= P.sum(1, keepdims=True)
        pi = (P * same).sum(1)
        if pi.mean() > best[0]:
            best = (pi.mean(), lt.copy())
        M = P * (pi[:, None] - same)
        g = np.einsum("ij,ijd->d", M, absdiff) / len(idx) * np.exp(lt)
        mom = .9 * mom + .1 * g
        var = .999 * var + .001 * g * g
        lt = lt + lr * (mom / (1 - .9 ** t)) / (np.sqrt(var / (1 - .999 ** t)) + 1e-12)
    return np.exp(best[1]), best[0]


@variant
def nca_l1(gram, train, y, test, tr, va, fold, w=-1., n_sub=2000., n_iter=60.):
    """Replace the Laplacian block's weights (square root of the NCA-RBF weights, rescaled) by weights learned for the
    L1 distance itself (learn_nca_l1, started from the reference weights, rescaled to the same mean 0.05).
    w < 0 keeps the reference weight of the block."""
    from scipy.spatial.distance import cdist
    n = len(tr)
    w = REF_WEIGHTS["ncalap"] if w < 0 else w
    _, raw, _, _, _, lap = fold_parts(train, tr, va, fold)
    lam, _ = learn_nca_l1(raw[:n], y[tr], lap, n_sub=int(n_sub), n_iter=int(n_iter))
    lam *= .05 / lam.mean()
    gram -= np.float32(REF_WEIGHTS["ncalap"]) * block(train, y, tr, va, fold, "ncalap")
    gram += np.float32(w) * np.exp(-cdist(raw * lam, raw[:n] * lam, "cityblock")).astype(np.float32)
    return gram


def _promote_fold(name, fold, tr, va, opts):
    with threadpool_limits(limits=2):
        train, y, test, _ = read("cls")
        gram = VARIANTS[name](np.load(CACHE / f"cls_best_{fold}.npy"), train, y, test, tr, va, fold, **opts)
        np.save(CACHE / f"cls_best_{fold}.npy", gram)
        return fold, fit_decision(gram, y[tr])[0]


def promote(name, opts, n_jobs):
    """Make a variant the new cached reference (gram files, OOF decision values and fold AUCs)."""
    train, y, _, _ = read("cls")
    splits = make_splits("cls", train, y)
    out = dict(Parallel(n_jobs=n_jobs)(delayed(_promote_fold)(name, k, *splits[k], opts) for k in range(15)))
    oof = np.full((len(y), 3), np.nan)
    aucs = []
    for k, (_, va) in enumerate(splits):
        oof[va, k // 5] = out[k]
        aucs.append(roc_auc_score(y[va], out[k]))
    np.savez(OOF, id=train.id.to_numpy(), y=y, oof=oof, folds=np.array(aucs))
    print("new reference", name, opts, "CV", np.mean(aucs), flush=True)


def _run_fold(name, fold, tr, va, opts):
    with threadpool_limits(limits=2):
        train, y, test, _ = read("cls")
        gram = np.load(CACHE / f"cls_best_{fold}.npy")
        gram = VARIANTS[name](gram, train, y, test, tr, va, fold, **opts)
        dec_va = fit_decision(gram, y[tr])[0]
        return fold, roc_auc_score(y[va], dec_va), dec_va


def run(name, opts, n_jobs, seeds=(0, 1, 2), note=""):
    train, y, _, _ = read("cls")
    splits = make_splits("cls", train, y)
    ref = np.load(OOF, allow_pickle=True)["folds"]
    ks = [k for k in range(15) if k // 5 in seeds]
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(ks)))(delayed(_run_fold)(name, k, *splits[k], opts) for k in ks)
    out = sorted(out, key=lambda r: r[0])
    folds = np.array([r[1] for r in out])
    diff = folds - ref[ks]
    se2 = 2 * diff.std(ddof=1) / np.sqrt(len(diff))
    run_name = f"r6_{name}" + "".join(f"_{k}{v}" for k, v in opts.items())
    if LOG.exists() and any(json.loads(line).get("name") == run_name for line in LOG.read_text(encoding="utf-8").splitlines()):
        # the same variant run again against a later reference keeps its own row (the notebook reads the log by name)
        run_name += f"_ref{ref[ks].mean():.6f}"
    res = dict(name=run_name, cv=float(folds.mean()),
               ref=float(ref[ks].mean()), gain=float(diff.mean()), two_se=float(se2),
               wins=int((diff > 0).sum()), n=len(ks), folds=folds.round(6).tolist(), secs=round(time.time() - t0),
               passes=bool(diff.mean() > se2), note=note)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(f"{res['name']:45s} cv={res['cv']:.6f} ref={res['ref']:.6f} gain={res['gain']:+.6f} "
          f"2SE={se2:.6f} wins={res['wins']}/{len(ks)} pass={res['passes']} ({res['secs']}s)", flush=True)
    return res, {r[0]: r[2] for r in out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["cache", "run", "promote"])
    parser.add_argument("variants", nargs="*")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--opt", nargs="*", default=[], help="key=value options passed to the variant")
    args = parser.parse_args()
    # call through the package module so loky workers can unpickle the fold functions
    from src.kaggle import exp6
    if args.cmd == "cache":
        exp6.cache(args.jobs)
    elif args.cmd == "promote":
        exp6.promote(args.variants[0], {k: float(v) for k, v in (o.split("=") for o in args.opt)}, args.jobs)
    else:
        opts = {k: float(v) for k, v in (o.split("=") for o in args.opt)}
        for v in args.variants:
            exp6.run(v, opts, args.jobs, tuple(args.seeds))
