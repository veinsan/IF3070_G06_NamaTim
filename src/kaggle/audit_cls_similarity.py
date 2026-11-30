"""Paired train-only ROC-AUC ablations for the cached four-block SVM.
Run python -m src.kaggle.audit_cls_similarity with or without --relative.
The fold matrices and rounded, training-fold NCA weights come from the round 5 cache.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.kaggle.cv import ROOT, DATA, make_splits
from src.kaggle.foldcache import load_fold
from src.kaggle.svm import smo


def scaled_columns(frame, scales):
    columns = []
    for name, scale in scales.items():
        values = frame[name].to_numpy(dtype=float) / scale
        columns.append(np.nan_to_num(values, nan=-1000.0))
    return np.column_stack(columns)


def audit(use_relative_scales=False):
    d = pd.read_csv(DATA["cls"] / "train.csv", dtype={"id": str})
    y = d.target.to_numpy()
    saved = np.load(ROOT / "output/eda/oof_r5_cls.npz", allow_pickle=True)
    assert np.array_equal(d.id, saved["id"]) and np.array_equal(y, saved["y"])
    domain = scaled_columns(d, dict(usia_domain=18, durasi_registrasi_domain=5, panjang_hostname=4,
                                    rata_kata_host=.8, kata_terpanjang_host=2))
    html = scaled_columns(d, dict(jumlah_hyperlink=3, rasio_hyperlink_internal=.05,
                                  rasio_hyperlink_eksternal=.05, tautan_dalam_tag=5,
                                  rasio_media_internal=5, rasio_media_eksternal=5, anchor_aman=5))
    # Set unavailable domain records aside and require evidence of actual links for HTML similarity.
    domain_ok = ((d.usia_domain > 0) & (d.durasi_registrasi_domain > 0)).to_numpy()
    html_ok = (d.jumlah_hyperlink > 0).to_numpy()
    if use_relative_scales:
        # Nearby positive ages, registration durations and traffic counts differ proportionally.
        profile = d[["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web"]]
        domain = np.log1p(profile.clip(lower=0)).fillna(-1).to_numpy() / [.035, .07, .035]
        domain_ok = (profile.gt(0).sum(axis=1) >= 2).to_numpy()
        # The length outside the hostname separates short homepage URLs from longer paths.
        tail = (d.panjang_url - d.panjang_hostname).clip(lower=0)
        html = np.column_stack([
            np.log1p(tail.fillna(0)) / .28,
            np.log1p(d.rata_kata_path.clip(lower=0).fillna(0)) / .5,
            np.log1p(d.panjang_hostname.clip(lower=0)) / .3,
            d.rasio_digit_host.fillna(0) / .07,
            np.log1p(d.jumlah_tanda_hubung.clip(lower=0)) / .8,
            d.indeks_google,
        ])
        html_ok = tail.notna().to_numpy()
    second_block = "URL length and path" if use_relative_scales else "HTML"
    print("AUC columns: baseline, domain, " + second_block + ", both", flush=True)
    scores = []
    for fold, (tr, va) in enumerate(make_splits("cls", d, y)):
        pb, raw = (load_fold("cls", key, fold) for key in ("pb", "z"))
        th = saved["theta"][fold].astype(float)
        lap = np.sqrt(th)
        lap *= .05 / lap.mean()
        idx = np.r_[tr, va]
        feature_map = np.vstack([pb["Xtr"], pb["Xva"]])
        z = np.vstack([raw["Xtr"], raw["Xva"]])[:, raw["kinds"] == "raw"]
        n = len(tr)
        base = np.empty((len(idx), n), dtype=np.float32)
        extra_domain = np.empty_like(base)
        extra_html = np.empty_like(base)
        for start in range(0, len(idx), 350):
            sl = slice(start, start + 350)
            rows = idx[sl]
            linear = feature_map[sl] @ feature_map[:n].T
            dist = np.maximum((feature_map[sl]**2).sum(1)[:,None] + (feature_map[:n]**2).sum(1) - 2 * linear, 0)
            base[sl] = (linear + 100*np.exp(-.004*dist) +
                        300*np.exp(-cdist(z[sl]*np.sqrt(th), z[:n]*np.sqrt(th), "sqeuclidean")) +
                        300*np.exp(-cdist(z[sl]*lap, z[:n]*lap, "cityblock")))
            for out, features, present in [(extra_domain, domain, domain_ok), (extra_html, html, html_ok)]:
                out[sl] = np.exp(-.5*cdist(features[rows], features[tr], "sqeuclidean")) * present[rows,None] * present[tr]
        ztr = 2.*y[tr]-1
        result = []
        for wd, wh in [(0,0),(200,0),(0,200),(200,200)]:
            k = base + wd*extra_domain + wh*extra_html
            alpha, _, rho, _ = smo(k[:n], ztr, -np.ones(n), .01)
            pred = k[n:] @ (alpha*ztr) - rho
            result.append(roc_auc_score(y[va], pred))
        for name, sim, ok in [('domain',extra_domain,domain_ok),(second_block,extra_html,html_ok)]:
            if fold == 0:
                sims = sim[n:]
                close = sims.max(1) > np.exp(-.5)
                print(name,'neighbors within unit radius',int(close.sum()),'label agreement',
                      np.mean(y[va[close]]==y[tr[sims[close].argmax(1)]]),flush=True)
        scores.append(result)
        print(fold, np.round(result,6),flush=True)
    scores = np.array(scores)
    print('means',scores.mean(0),'wins vs base',(scores>scores[:,0,None]).sum(0))
    print('seed means',scores.reshape(3,5,4).mean(1))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--relative", action="store_true", help="use log domain statistics and URL path features")
        audit(parser.parse_args().relative)
