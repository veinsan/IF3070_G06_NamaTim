"""Round 6 regression harness: out-of-fold components of the uploaded tiers model, and paired candidate tests.

Reference at the start: the uploaded tiers model (`archive/submit_reg_tiers.py`, CV 0.27448, public 0.27988). For every fold the seven integer candidates,
the latent prior (with the `potensi` support), the release-clause neighbour likelihood and the tier price likelihood
are saved, so a new factor only needs its own computation. Every fitted statistic uses the training fold only.

    python -m src.kaggle.exp6_reg cache            # output/eda/oof_r6_reg.npz
    python -m src.kaggle.exp6_reg run <variant>... # paired 15-fold comparison against the reference
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from src.kaggle.cv import ROOT, make_splits
from src.kaggle.final_reg import (BEST_SIGMA, price_likelihood, tier_prices, components, groups_of, latent_prior, mixed_tiers,
                                  position_proba, posterior_mean, reference_weights, row_sigma)
from src.kaggle.submit import read

OOF = ROOT / "output" / "eda" / "oof_r6_reg.npz"
LOG = ROOT / "output" / "experiments" / "regression_results.jsonl"


def _frame():
    train, y, _, _ = read("reg")
    return train.assign(target=y), y


def _cache_fold(fold, tr, va):
    with threadpool_limits(limits=1):
        frame, _ = _frame()
        with np.load(ROOT / "output/eda/oof_r4_reg.npz", allow_pickle=True) as saved:
            latent = saved["oof"][:, fold // 5]
        return fold, components(frame, tr, va, latent[va])


def cache(n_jobs):
    frame, y = _frame()
    splits = make_splits("reg", frame, y)
    out = dict(Parallel(n_jobs=n_jobs)(delayed(_cache_fold)(f, tr, va) for f, (tr, va) in enumerate(splits)))
    arrays = {name: np.zeros((len(y), 3, 7)) for name in ("k", "prior", "clause", "tiers")}
    folds = []
    for f, (tr, va) in enumerate(splits):
        for name, value in zip(arrays, out[f]):
            arrays[name][va, f // 5] = value
        k, prior, clause, tiers = out[f]
        pred = posterior_mean(k, reference_weights(frame, va, prior, clause, tiers))
        folds.append(np.sqrt(np.mean((pred - y[va]) ** 2)))
    np.savez(OOF, id=frame.id.to_numpy(), y=y, folds=np.array(folds), **arrays)
    print("reference CV", np.mean(folds), "by seed", np.array(folds).reshape(3, 5).mean(1))


# ---- variants: fn(frame, tr, va, c) -> weights (rows x 7), c = cached components of the fold ----
VARIANTS = {}


def variant(fn):
    VARIANTS[fn.__name__] = fn
    return fn


def _tiers(frame, tr, va, k, **kw):
    _, mapped, levels = groups_of(frame, tr)
    return tier_prices(frame, tr, va, k, mapped.codes, len(levels), **kw)


@variant
def age_uniform(frame, tr, va, c, **o):
    """Observed age jitter assumed uniform on {-1, 0, +1}, as the potensi gap of players aged 31+ shows."""
    t = _tiers(frame, tr, va, c["k"], age_prior=(1 / 3, 1 / 3, 1 / 3))
    return reference_weights(frame, va, c["prior"], c["clause"], t)


@variant
def age_wide(frame, tr, va, c, **o):
    t = _tiers(frame, tr, va, c["k"], age_prior=(.3, .4, .3))
    return reference_weights(frame, va, c["prior"], c["clause"], t)


@variant
def clause_tiers(frame, tr, va, c, sigma=.2, power=1., **o):
    """Tier log-price model on the release clause, used where the market value is missing."""
    t = _tiers(frame, tr, va, c["k"], column="klausul_pelepasan", final_sigma=sigma,
               sigmas=[.4, .3, .25, .22, .2, .2])
    observed = frame.nilai_pasar.gt(0).to_numpy()[va, None]
    w = c["prior"] * c["clause"] ** np.where(observed, .15, 0.) * c["tiers"] ** 1.5
    return w * np.where(observed, 1., t ** power)


@variant
def sigma_rows(frame, tr, va, c, a=0., b=0., g=0., **o):
    with np.load(ROOT / "output/eda/oof_r4_reg.npz", allow_pickle=True) as saved:
        latent = saved["oof"][va, o["fold"] // 5]
    prior = latent_prior(frame, va, c["k"], latent, row_sigma(frame, va, a, b, g))
    return reference_weights(frame, va, prior, c["clause"], c["tiers"])


@variant
def powers(frame, tr, va, c, tp=1.5, cv=None, cn=None, **o):
    """Exponents of the tier likelihood and of the clause likelihood (value observed / missing)."""
    from src.kaggle.final_reg import CLAUSE
    cv = CLAUSE["power_value"] if cv is None else cv
    cn = CLAUSE["power_missing"] if cn is None else cn
    observed = frame.nilai_pasar.gt(0).to_numpy()[va, None]
    return c["prior"] * c["clause"] ** np.where(observed, cv, cn) * c["tiers"] ** tp


@variant
def old_sigma(frame, tr, va, c, age=34., m=2., **o):
    """Wider price noise for old players, whose value falls steeply with a jittered age."""
    old = frame.usia.to_numpy()[va] >= age
    t = _tiers(frame, tr, va, c["k"], final_sigma=.035 * (1 + (m - 1) * old))
    observed = frame.nilai_pasar.gt(0).to_numpy()[va, None]
    return c["prior"] * c["clause"] ** np.where(observed, .15, .3) * t ** 1.5


@variant
def pos_mix(frame, tr, va, c, drop=0., **o):
    """Rows without a position: price likelihood mixed over the price groups, weighted by P(group | attributes)."""
    from src.kaggle.final_reg import fit_tiers, tier_likelihood
    roles, mapped, levels = groups_of(frame, tr)
    codes = np.asarray(mapped.codes).copy()
    labels = np.asarray(mapped.astype(str))
    fit_rows = tr[labels[tr] != "?"] if drop else tr
    model = fit_tiers(frame, fit_rows, codes, len(levels))
    t = c["tiers"].copy() if not drop else tier_likelihood(model, frame, va, c["k"], codes, len(levels))
    miss = labels[va] == "?"
    if miss.any():
        classes, proba = position_proba(frame, tr, va[miss], labels)
        mix = np.zeros((miss.sum(), 7))
        for g, p in zip(classes, proba.T):
            codes_g = codes.copy()
            codes_g[va[miss]] = levels.index(g)
            mix += p[:, None] * tier_likelihood(model, frame, va[miss], c["k"][miss], codes_g, len(levels))
        t[miss] = mix
    observed = frame.nilai_pasar.gt(0).to_numpy()[va, None]
    return c["prior"] * c["clause"] ** np.where(observed, .15, .3) * t ** 1.5


@variant
def fine_groups(frame, tr, va, c, scheme=1., **o):
    """Finer price groups than the uploaded attack / centre-back / full-back / goalkeeper split."""
    schemes = {1: {}, 2: {**dict.fromkeys(["Gelandang Kiri", "Gelandang Kanan", "Penyerang Sayap Kiri",
                                          "Penyerang Sayap Kanan"], "wide"),
                       **dict.fromkeys(["Gelandang Serang", "Gelandang Tengah"], "mid"),
                       "Penyerang Tengah": "ST", "Gelandang Bertahan": "Bek Tengah", "Bek Kiri": "FB",
                       "Bek Kanan": "FB"}}
    t = mixed_tiers(frame, tr, va, c["k"], schemes[int(scheme)])
    observed = frame.nilai_pasar.gt(0).to_numpy()[va, None]
    return c["prior"] * c["clause"] ** np.where(observed, .15, .3) * t ** 1.5


@variant
def tiers_kw(frame, tr, va, c, a0=.2, fs=.035, fl=None, ridge=None, ra=0., rg=0., **o):
    """Retune the tier model: age-offset prior (a0, 1 - 2 a0, a0), final sigma, floor, ridge."""
    extra = tuple(name for name, on in (("ra", ra), ("rg", rg)) if on) or None
    t = mixed_tiers(frame, tr, va, c["k"], age_prior=(a0, 1 - 2 * a0, a0), final_sigma=fs, floor=fl, ridge=ridge,
                    extra=extra)
    # clause powers of the current reference (runs before 2026-12-03 06:00 used 0.15 / 0.3 here)
    return reference_weights(frame, va, c["prior"], c["clause"], t)


@variant
def sigma_base(frame, tr, va, c, s0=.21, sgk=.26, sna=.26, a=.3, **o):
    """Latent spread per segment (outfield / goalkeeper / missing position), re-tuned next to the price likelihood."""
    with np.load(ROOT / "output/eda/oof_r4_reg.npz", allow_pickle=True) as saved:
        latent = saved["oof"][va, o["fold"] // 5]
    roles = frame.posisi_utama.fillna("?").iloc[va].to_numpy()
    sigma = np.where(roles == "Kiper", sgk, np.where(roles == "?", sna, s0))
    sigma = (sigma * (1 + a * ~frame.nilai_pasar.gt(0).to_numpy()[va]))[:, None]
    prior = latent_prior(frame, va, c["k"], latent, sigma)
    return reference_weights(frame, va, prior, c["clause"], c["tiers"])


@variant
def support(frame, tr, va, c, age=29., eps=.06, **o):
    """Re-tune the potensi support next to the price likelihood (age threshold, share kept outside)."""
    with np.load(ROOT / "output/eda/oof_r4_reg.npz", allow_pickle=True) as saved:
        latent = saved["oof"][va, o["fold"] // 5]
    prior = latent_prior(frame, va, c["k"], latent, row_sigma(frame, va, **BEST_SIGMA), age=age, eps=eps)
    return reference_weights(frame, va, prior, c["clause"], c["tiers"])


@variant
def group_sigma(frame, tr, va, c, att=1., cb=1., fb=1., **o):
    """Own latent spread per price group of outfield players, as multipliers of the outfield base."""
    with np.load(ROOT / "output/eda/oof_r4_reg.npz", allow_pickle=True) as saved:
        latent = saved["oof"][va, o["fold"] // 5]
    roles, mapped, _ = groups_of(frame, tr)
    group = np.asarray(mapped.astype(str))[va]
    mult = np.select([group == "attack", group == "Bek Tengah", group == "FB"], [att, cb, fb], 1.)[:, None]
    prior = latent_prior(frame, va, c["k"], latent, row_sigma(frame, va, **BEST_SIGMA) * mult)
    return reference_weights(frame, va, prior, c["clause"], c["tiers"])


def _coords(frame, tr, league=0.):
    """Position one-hot (x2) of the neighbour search, plus the rounded league level (x league) if asked."""
    _, mapped, _ = groups_of(frame, tr)
    position = pd.get_dummies(mapped).to_numpy() * 2.
    if league:
        level = frame.level_liga.round().fillna(1).clip(1, 4).astype(int)
        position = np.column_stack([position, pd.get_dummies(pd.Categorical(level, categories=[1, 2, 3, 4])).to_numpy() * league])
    return position


@variant
def wage(frame, tr, va, c, wp=.3, wv=0., bw=.35, league=2., **o):
    """Wage likelihood from the 100 nearest training players (age, rating, potential gap, position, league)."""
    from src.kaggle.final_reg import price_likelihood
    lik = price_likelihood(frame, _coords(frame, tr, league), tr, va, c["k"], "gaji", bw)
    observed = frame.nilai_pasar.gt(0).to_numpy()[va, None]
    return reference_weights(frame, va, c["prior"], c["clause"], c["tiers"]) * lik ** np.where(observed, wv, wp)


@variant
def clause_league(frame, tr, va, c, league=2., bw=.18, **o):
    """Release-clause likelihood with the league level as an extra neighbour coordinate."""
    from src.kaggle.final_reg import price_likelihood
    clause = price_likelihood(frame, _coords(frame, tr, league), tr, va, c["k"], "klausul_pelepasan", bw)
    return reference_weights(frame, va, c["prior"], clause, c["tiers"])


@variant
def clause_wage(frame, tr, va, c, ws=1., **o):
    """Clause neighbours that also match the log wage (a club signal), on top of position and league."""
    from src.kaggle.final_reg import price_likelihood
    from src.kaggle.final_reg import CLAUSE, neighbour_coords
    wage = np.log(frame.gaji.where(frame.gaji > 0))
    mu, sd = wage.iloc[tr].mean(), wage.iloc[tr].std()
    z = ((wage - mu) / sd).fillna(0).to_numpy()
    coords = np.column_stack([neighbour_coords(frame, tr, CLAUSE["league"]), z * ws])
    clause = price_likelihood(frame, coords, tr, va, c["k"], "klausul_pelepasan", CLAUSE["bandwidth"])
    return reference_weights(frame, va, c["prior"], clause, c["tiers"])


@variant
def clause_cfg(frame, tr, va, c, bw=None, wage=None, league=None, nn=100, scale=1.3, floor=.03, **o):
    """Recompute the clause likelihood with changed neighbour settings (defaults: the current final CLAUSE)."""
    from src.kaggle.final_reg import price_likelihood
    from src.kaggle.final_reg import CLAUSE, neighbour_coords
    bw = CLAUSE["bandwidth"] if bw is None else bw
    wage = CLAUSE["wage"] if wage is None else wage
    league = CLAUSE["league"] if league is None else league
    clause = price_likelihood(frame, neighbour_coords(frame, tr, league, wage), tr, va, c["k"], "klausul_pelepasan", bw,
                              n_neighbors=int(nn), scale=scale, floor=floor)
    return reference_weights(frame, va, c["prior"], clause, c["tiers"])


@variant
def clause_softpos(frame, tr, va, c, **o):
    """Rows without a position search clause neighbours with soft position coordinates P(group | attributes) x 2."""
    from src.kaggle.final_reg import price_likelihood
    from src.kaggle.final_reg import CLAUSE, neighbour_coords
    coords = neighbour_coords(frame, tr, CLAUSE["league"], CLAUSE["wage"])
    _, mapped, levels = groups_of(frame, tr)
    labels = np.asarray(mapped.astype(str))
    miss = va[labels[va] == "?"]
    if len(miss):
        classes, proba = position_proba(frame, tr, miss, labels)
        coords = coords.copy()
        coords[miss, :len(levels)] = 0.
        for g, p in zip(classes, proba.T):
            coords[miss, levels.index(g)] = 2. * p
    clause = price_likelihood(frame, coords, tr, va, c["k"], "klausul_pelepasan", CLAUSE["bandwidth"])
    return reference_weights(frame, va, c["prior"], clause, c["tiers"])


@variant
def gk_price_sigma(frame, tr, va, c, m=1.3, fs=.035, **o):
    """Own final sigma of the market-value likelihood for goalkeepers (m x fs), fs for everyone else."""
    gk = frame.posisi_utama.eq("Kiper").to_numpy()[va]
    t = mixed_tiers(frame, tr, va, c["k"], final_sigma=fs * np.where(gk, m, 1.))
    return reference_weights(frame, va, c["prior"], c["clause"], t)


@variant
def wage_noprice(frame, tr, va, c, wp=.3, bw=.35, league=4., **o):
    """Wage likelihood only for players without a market value and without a release clause."""
    lik = price_likelihood(frame, _coords(frame, tr, league), tr, va, c["k"], "gaji", bw)
    none = ~(frame.nilai_pasar.gt(0) | frame.klausul_pelepasan.gt(0)).to_numpy()[va, None]
    return reference_weights(frame, va, c["prior"], c["clause"], c["tiers"]) * lik ** np.where(none, wp, 0.)


@variant
def prior_tail(frame, tr, va, c, w=.1, k=3., **o):
    """Heavier-tailed latent prior: (1 - w) N(sigma) + w N(k sigma), same rounding and potensi support."""
    with np.load(ROOT / "output/eda/oof_r4_reg.npz", allow_pickle=True) as saved:
        latent = saved["oof"][va, o["fold"] // 5]
    sigma = row_sigma(frame, va, **BEST_SIGMA)
    prior = (1 - w) * latent_prior(frame, va, c["k"], latent, sigma) + w * latent_prior(frame, va, c["k"], latent, k * sigma)
    return reference_weights(frame, va, prior, c["clause"], c["tiers"])


def _run_fold(name, fold, tr, va, opts):
    with threadpool_limits(limits=1):
        frame, y = _frame()
        z = np.load(OOF)
        c = {key: z[key][va, fold // 5] for key in ("k", "prior", "clause", "tiers")}
        w = VARIANTS[name](frame, tr, va, c, fold=fold, **opts)
        pred = posterior_mean(c["k"], w)
        return fold, float(np.sqrt(np.mean((pred - y[va]) ** 2))), pred


def run(name, opts, n_jobs=8, note=""):
    frame, y = _frame()
    splits = make_splits("reg", frame, y)
    ref = np.load(OOF)["folds"]
    out = sorted(Parallel(n_jobs=n_jobs)(delayed(_run_fold)(name, f, tr, va, opts)
                                         for f, (tr, va) in enumerate(splits)), key=lambda r: r[0])
    folds = np.array([r[1] for r in out])
    d = folds - ref
    se2 = 2 * d.std(ddof=1) / np.sqrt(len(d))
    res = dict(name=f"r6_{name}" + "".join(f"_{k}{v}" for k, v in opts.items()), cv=float(folds.mean()),
               ref=float(ref.mean()), gain=float(-d.mean()), two_se=float(se2), wins=int((d < 0).sum()),
               n=len(d), folds=folds.round(6).tolist(), passes=bool(-d.mean() > se2), note=note)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(f"{res['name']:40s} cv={res['cv']:.5f} ref={res['ref']:.5f} gain={res['gain']:+.5f} 2SE={se2:.5f} "
          f"wins={res['wins']}/15 pass={res['passes']}", flush=True)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["cache", "run"])
    parser.add_argument("variants", nargs="*")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--opt", nargs="*", default=[], help="key=value options passed to the variant")
    args = parser.parse_args()
    # call through the package module so loky workers can unpickle the fold functions
    from src.kaggle import exp6_reg
    if args.cmd == "cache":
        exp6_reg.cache(args.jobs)
    else:
        opts = {k: float(v) for k, v in (o.split("=") for o in args.opt)}
        for v in args.variants:
            exp6_reg.run(v, opts, args.jobs)
