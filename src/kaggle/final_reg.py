"""Final regression model (round 6): Linear Regression latent rating x price likelihoods, one formula.

The latent rating comes from the round 4 Linear Regression (gradient descent with L1, `RegPrep` features). The
rating is an integer, so seven integer candidates around the latent value are scored:

    P(r | x) ~ prior(r) * clause(r)^c * tiers(r)^1.5,   prediction = sum_r r P(r | x)

prior: rounded-mean probability of r under a Gaussian latent spread (Heitjan 1989) whose width depends on the
segment, cut by the `potensi` support; clause: release-clause neighbour likelihood (`price_likelihood` below); tiers:
log market value model given (rating, age, potential gap, position group) with age and potential uncertainty
(`fit_tiers` / `tier_likelihood` below), mixed over position groups by a from-scratch softmax regression where the position is
missing. Prior and likelihoods are multiplied in one formula, so this is one model (CONSTRAINT.md Q-11). Every
statistic comes from the training rows only.
"""
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from src.kaggle.models import LinearRegressionGD, SaveLoadMixin
from src.kaggle.prep import RegPrep
from src.kaggle.submit import REG_PREP

NUMERIC_SKIP = ["nilai_pasar", "gaji", "klausul_pelepasan", "level_liga", "target"]


# ---- price likelihoods (round 5g market model and the 2026-12-02 tier model, copied from the scripts now in
# src/kaggle/archive/: audit_reg_market.py and reg_price_tiers.py) ----


PRICE_GROUP = {
    **dict.fromkeys(["Gelandang Kiri", "Gelandang Kanan", "Penyerang Sayap Kiri",
                     "Penyerang Sayap Kanan", "Gelandang Serang", "Gelandang Tengah",
                     "Penyerang Tengah"], "attack"),
    "Gelandang Bertahan": "Bek Tengah", "Bek Kiri": "FB", "Bek Kanan": "FB",
}


def price_likelihood(frame, position, train, valid, candidates, column, bandwidth, n_neighbors=100, scale=1.3, floor=.03):
    """Estimate relative price compatibility for each candidate using fold training rows."""
    values = frame[column].to_numpy()
    usable = np.isfinite(values) & (values > 0)
    train = train[usable[train]]
    observed = usable[valid]
    rows = valid[observed]
    age = frame.usia.to_numpy()
    potential = frame.potensi.to_numpy()
    target = frame.target.to_numpy()

    def coordinates(index, rating):
        gap = np.clip(potential[index] - rating, 0, 12)
        return np.column_stack((age[index] * .45, rating * 1.8, gap * .32, position[index]))

    tree = cKDTree(coordinates(train, target[train]))
    likelihood = np.ones(candidates.shape)
    for j in range(candidates.shape[1]):
        rating = candidates[observed, j, None]
        distance, neighbor_index = tree.query(coordinates(rows, rating[:, 0]), k=n_neighbors)
        neighbors = train[neighbor_index]
        slope = np.where(rating >= 72, .24, .14)
        adjusted = np.log(values[neighbors]) + (rating - target[neighbors]) * slope
        weight = np.exp(-.5 * (distance / scale) ** 2)
        weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-60)
        error = (np.log(values[rows, None]) - adjusted) / bandwidth
        likelihood[observed, j] = floor + (weight * np.exp(-.5 * error**2)).sum(axis=1)
    return likelihood


def price_design(frame, rows, rating, group, n_groups, age_prior=(.20, .60, .20), extra=()):
    age0=frame.usia.to_numpy()[rows]
    pot0=frame.potensi.to_numpy()[rows]
    # A noisy observed age and potential can each correspond to three underlying integer values.
    offsets=np.arange(-1,2)
    age=np.clip((age0[:,None,None]+offsets[None,:,None]+np.zeros((1,1,3),int)).ravel(),16,42)
    pot=(pot0[:,None,None]+offsets[None,None,:]+np.zeros((1,3,1),int)).ravel()
    r=np.repeat(rating,9).astype(int).clip(47,91); g=np.repeat(group[rows],9)
    gap=(pot-r).clip(0,22)
    u=(r-65)/10
    columns=[];values=[]; size=0
    def add(idx, count, value=1):
        nonlocal size
        columns.append(size+idx)
        values.append(np.broadcast_to(value,idx.shape))
        size+=count
    add(r-47,45)
    add(age-16,27)
    add(gap,23)
    add((age-16)*23+gap,27*23)
    add((age-16)*n_groups+g,27*n_groups)
    add((r-47)*n_groups+g,45*n_groups)
    add((age-16),27,u)
    add(gap,23,u)
    add(r-47,45,np.clip(28-age,0,12)/8)
    add(r-47,45,np.minimum(gap,14)/8)
    add(gap*n_groups+g,23*n_groups)
    add((age-16)*n_groups+g,27*n_groups,u)
    # optional full two-way tables: rating x age ('ra') and rating x potential gap ('rg')
    if 'ra' in extra:
        add((r-47)*27+(age-16),45*27)
    if 'rg' in extra:
        add((r-47)*23+gap,45*23)
    # Decreasing growth at older ages. Near retirement potential usually equals current rating.
    age_prior=np.broadcast_to(np.asarray(age_prior,float)[None,:,None],(len(rows),3,3))
    pot_prior=np.where(pot<r,.004,1.)*np.where((age>=29)&(pot>r),.06,1.)
    prior=age_prior.reshape(-1,9)*pot_prior.reshape(-1,9)
    prior=prior/prior.sum(1,keepdims=True)
    ix=np.arange(len(r))
    X=coo_matrix((np.concatenate(values),(np.tile(ix,len(columns)),np.concatenate(columns))),shape=(len(r),size)).tocsr()
    return X,prior


def fit_tiers(frame, train, group, n_groups, column="nilai_pasar", age_prior=(.20, .60, .20), ridge=.45, sigmas=None,
              extra=()):
    """EM fit of the log-price model on the training rows with a positive price."""
    price=frame[column].to_numpy()
    y=frame.target.to_numpy()
    good=(price>0)&np.isfinite(price)
    tr=train[good[train]]
    X,prior=price_design(frame,tr,y[tr],group,n_groups,age_prior,extra)
    logv=np.log(price[tr]); center=np.median(logv); obs=logv-center
    resp=prior.copy()
    for sigma in sigmas or [.16,.12,.09,.07,.055,.045,.04,.035,.035,.035]:
        w=resp.ravel()
        gram=(X.T @ X.multiply(w[:,None])).toarray()
        gram.flat[::len(gram)+1]+=ridge
        beta=solve(gram,X.T@(w*np.repeat(obs,9)),assume_a='pos')
        err=obs[:,None]-(X@beta).reshape(-1,9)
        dens=np.exp(-.5*(err/sigma)**2)
        resp=prior*dens
        resp/=resp.sum(1,keepdims=True)+.004
    return beta, center, tuple(extra)


def tier_likelihood(model, frame, query, candidates, group, n_groups, column="nilai_pasar",
                    age_prior=(.20, .60, .20), final_sigma=.035, floor=.014):
    """Price likelihood of every candidate rating; 1 where the price is missing."""
    beta, center, extra = model
    price=frame[column].to_numpy()
    valid=((price>0)&np.isfinite(price))[query]
    out=np.ones(candidates.shape)
    for j,r in enumerate(candidates[valid].T):
        Xv,pv=price_design(frame,query[valid],r,group,n_groups,age_prior,extra)
        err=np.log(price[query[valid],None])-center-(Xv@beta).reshape(-1,9)
        # final_sigma: a scalar, or one value per query row (heteroscedastic price noise)
        scale=final_sigma[valid,None] if np.ndim(final_sigma) else final_sigma
        out[valid,j]=floor+np.sum(pv*np.exp(-.5*(err/scale)**2),axis=1)
    return out


def tier_prices(frame, train, query, candidates, group, n_groups, column="nilai_pasar", age_prior=(.20, .60, .20),
                final_sigma=.035, floor=.014, ridge=.45, sigmas=None):
    model=fit_tiers(frame,train,group,n_groups,column,age_prior,ridge,sigmas)
    return tier_likelihood(model,frame,query,candidates,group,n_groups,column,age_prior,final_sigma,floor)


# round 6 step 1: 30% wider latent spread where the market value is missing (+0.00081 +- 0.00030, 15/15 folds)
# round 6 step 3: base spreads re-tuned next to the price likelihood, outfield / goalkeeper / missing position
# 0.235 / 0.32 / 0.36 and 25% wider without a market value (+0.00113 +- 0.00038 vs step 2, 15/15 folds)
BEST_SIGMA = dict(a=.25, base=(.235, .32, .36))
# round 6 step 4: the release-clause neighbours share the league level, bandwidth 0.18 -> 0.04 (league 4, bandwidth
# 0.045: +0.00088 +- 0.00025 vs step 3, 15/15 folds)
# round 6 step 5: the neighbours also match the log wage (z-scored on the training rows, x 10), a likely club signal
# (wage x 6: +0.00048 +- 0.00016, x 12: +0.00056 +- 0.00024 vs step 4)
# round 6 step 6: power of the clause likelihood without a market value 0.3 -> 0.5 (+0.00025 +- 0.00013, 13/15)
CLAUSE = dict(league=4., wage=10., bandwidth=.04, power_value=.15, power_missing=.5)
# tier price model: ridge of the log-price regression and optional two-way tables (see price_design)
# round 6 steps 7 to 9: ridge 0.45 -> 0.2 -> 0.1 -> 0.05 (0.05 vs 0.1: +0.00032 +- 0.00028, 11/15; 0.02 is equal;
# full rating x age or rating x gap tables are worse)
# round 6 step 10: likelihood floor 0.014 -> 0.007 (+0.00028 +- 0.00020, 12/15)
TIERS = dict(ridge=.05, extra=(), floor=.007)


def groups_of(frame, train, price_group=None):
    roles = frame.posisi_utama.fillna("?")
    groups = roles.replace(PRICE_GROUP if price_group is None else price_group)
    levels = sorted(groups.iloc[train].unique())
    if "?" not in levels:
        levels.append("?")
    return roles, pd.Categorical(groups.where(groups.isin(levels), "?"), categories=levels), levels


def latent_prior(frame, va, k, latent, sigma, age=29, eps=.06):
    """Rounded-mean prior over the candidates with the `potensi` support: integers above potensi + 1, or below
    potensi - 1 from age `age`, keep a share eps of their probability."""
    prior = ndtr((k + .5 - latent[:, None]) / sigma) - ndtr((k - .5 - latent[:, None]) / sigma)
    pot = frame.potensi.to_numpy()[va, None]
    outside = (k > pot + 1) | ((frame.usia.to_numpy()[va, None] >= age) & (k < pot - 1))
    return prior * np.where(outside, eps, 1.)


def row_sigma(frame, va, a=0., b=0., g=0., base=(.21, .26, .26)):
    """Latent spread per row: base by segment (outfield, goalkeeper, missing position), wider where the latent model
    lost an informative column to a NaN."""
    roles = frame.posisi_utama.fillna("?").iloc[va]
    sigma = np.where(roles.eq("Kiper"), base[1], np.where(roles.eq("?"), base[2], base[0]))
    sigma = sigma * (1 + a * ~frame.nilai_pasar.gt(0).to_numpy()[va])
    sigma = sigma * (1 + b * frame.level_liga.isna().to_numpy()[va])
    gk_gap = roles.eq("Kiper").to_numpy() & frame[["kiper_posisi", "kiper_refleks"]].isna().any(axis=1).to_numpy()[va]
    return (sigma * (1 + g * gk_gap))[:, None]


def position_proba(frame, tr, rows, labels, C=1.):
    """P(price group | attributes) by softmax regression (from scratch) fitted on training rows with a position."""
    from src.kaggle.models import SoftmaxRegressionGD
    num = [c for c in frame.select_dtypes("number").columns if c not in NUMERIC_SKIP]
    F = frame[num].to_numpy(float)
    known = tr[labels[tr] != "?"]
    mu, sd = np.nanmean(F[known], 0), np.nanstd(F[known], 0) + 1e-9
    Z = np.nan_to_num((F - mu) / sd)
    build = frame.tipe_badan.fillna("NaN").str.split(" ").str[0]
    extra = np.column_stack([frame.kaki_dominan.eq("Kiri")] + [build.eq(b) for b in ("Kekar", "Kurus", "Unik")])
    Z = np.column_stack([Z, Z ** 2, extra.astype(float)])
    clf = SoftmaxRegressionGD(alpha=1. / (C * len(known)), n_iter=20000, tol=1e-6).fit(Z[known], labels[known])
    return clf.classes_, clf.predict_proba(Z[rows])


def mixed_tiers(frame, train, query, k, price_group=None, age_prior=(.2, .6, .2), final_sigma=.035, floor=None,
                ridge=None, extra=None):
    """Tier price likelihood; rows without a position mix it over the price groups by P(group | attributes)
    (round 6 step 2: +0.00498 +- 0.00105, 15/15 folds)."""
    _, mapped, levels = groups_of(frame, train, price_group)
    codes = np.asarray(mapped.codes).copy()
    labels = np.asarray(mapped.astype(str))
    floor = TIERS["floor"] if floor is None else floor
    ridge = TIERS["ridge"] if ridge is None else ridge
    extra = TIERS["extra"] if extra is None else extra
    model = fit_tiers(frame, train, codes, len(levels), age_prior=age_prior, ridge=ridge, extra=extra)
    lik = dict(age_prior=age_prior, final_sigma=final_sigma, floor=floor)
    t = tier_likelihood(model, frame, query, k, codes, len(levels), **lik)
    miss = labels[query] == "?"
    if miss.any():
        classes, proba = position_proba(frame, train, query[miss], labels)
        mix = np.zeros((miss.sum(), k.shape[1]))
        for g, p in zip(classes, proba.T):
            codes_g = codes.copy()
            codes_g[query[miss]] = levels.index(g)
            sub = dict(lik, final_sigma=final_sigma[miss]) if np.ndim(final_sigma) else lik
            mix += p[:, None] * tier_likelihood(model, frame, query[miss], k[miss], codes_g, len(levels), **sub)
        t[miss] = mix
    return t


def components(frame, train, query, latent, sigma=None):
    """Candidates, latent prior with the `potensi` support, clause neighbour likelihood, tier likelihood."""
    k = np.round(latent[:, None]) + np.arange(-3, 4)
    prior = latent_prior(frame, query, k, latent, row_sigma(frame, query, **(BEST_SIGMA if sigma is None else sigma)))
    clause = price_likelihood(frame, neighbour_coords(frame, train, CLAUSE["league"], CLAUSE["wage"]), train, query, k,
                              "klausul_pelepasan", CLAUSE["bandwidth"])
    tiers = mixed_tiers(frame, train, query, k)
    return k, prior, clause, tiers


def neighbour_coords(frame, train, league=0., wage=0.):
    """Coordinates of the release-clause neighbour search besides age, rating, and potential gap: position one-hot
    (x2), the rounded league level (x league), and the log wage z-scored on the training rows (x wage). Players of
    one club share league, wage level, and the clause / value ratio, so close neighbours are likely club mates."""
    _, mapped, _ = groups_of(frame, train)
    coords = pd.get_dummies(mapped).to_numpy() * 2.
    if league:
        level = frame.level_liga.round().fillna(1).clip(1, 4).astype(int)
        coords = np.column_stack([coords, pd.get_dummies(pd.Categorical(level, categories=[1, 2, 3, 4])).to_numpy() * league])
    if wage:
        log_wage = np.log(frame.gaji.where(frame.gaji > 0))
        z = ((log_wage - log_wage.iloc[train].mean()) / log_wage.iloc[train].std()).fillna(0).to_numpy()
        coords = np.column_stack([coords, z * wage])
    return coords


def reference_weights(frame, query, prior, clause, tiers):
    observed = frame.nilai_pasar.gt(0).to_numpy()[query, None]
    return prior * clause ** np.where(observed, CLAUSE["power_value"], CLAUSE["power_missing"]) * tiers ** 1.5


def posterior_mean(k, weights):
    return np.clip((weights * k).sum(1) / weights.sum(1), 47, 91)

class FinalRegressor(SaveLoadMixin):
    """fit(X, y) on the training rows, predict(X) for new rows. One BLAS thread, so the output is byte-stable."""

    def __init__(self, alpha=2e-4, n_iter=20000, tol=1e-7, sigma=None):
        self.alpha, self.n_iter, self.tol = alpha, n_iter, tol
        self.sigma = dict(BEST_SIGMA if sigma is None else sigma)

    def fit(self, X, y):
        with threadpool_limits(limits=1):
            self.train_ = X.drop(columns="target", errors="ignore").reset_index(drop=True)
            self.y_ = np.asarray(y)
            self.prep_ = RegPrep(**REG_PREP).fit(self.train_, self.y_)
            self.latent_ = LinearRegressionGD(penalty="l1", alpha=self.alpha, n_iter=self.n_iter, tol=self.tol)
            self.latent_.fit(self.prep_.transform(self.train_), self.y_.astype(float))
        return self

    def predict(self, X):
        with threadpool_limits(limits=1):
            X = X.drop(columns="target", errors="ignore").reset_index(drop=True)
            latent = np.clip(self.latent_.predict(self.prep_.transform(X)), 47, 91)
            frame = pd.concat([self.train_.assign(target=self.y_), X], ignore_index=True)
            train, query = np.arange(len(self.train_)), np.arange(len(self.train_), len(frame))
            k, prior, clause, tiers = components(frame, train, query, latent, self.sigma)
            return posterior_mean(k, reference_weights(frame, query, prior, clause, tiers))
