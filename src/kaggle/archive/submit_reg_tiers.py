"""Compare the selected price model with the submitted market model, or export a full fit."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from src.kaggle.audit_reg_market import PRICE_GROUP, ROOT, price_likelihood
from src.kaggle.models import LinearRegressionGD
from src.kaggle.prep import RegPrep
from src.kaggle.reg_price_tiers import tier_prices
from src.kaggle.submit import REG_PREP, read, validate, write


def predict(frame, train, query, latent, compare=False):
    roles = frame.posisi_utama.fillna("?")
    groups = roles.replace(PRICE_GROUP)
    levels = sorted(groups.iloc[train].unique())
    if "?" not in levels:
        levels.append("?")
    mapped = pd.Categorical(groups.where(groups.isin(levels), "?"), categories=levels)
    position = pd.get_dummies(mapped).to_numpy() * 2.
    k = np.round(latent[:, None]) + np.arange(-3, 4)
    sigma = np.where(roles.iloc[query].isin(["?", "Kiper"]), .26, .21)[:, None]
    prior = ndtr((k+.5-latent[:,None])/sigma) - ndtr((k-.5-latent[:,None])/sigma)
    pot = frame.potensi.to_numpy()[query, None]
    outside = (k > pot+1) | ((frame.usia.to_numpy()[query,None] >= 29) & (k < pot-1))
    prior *= np.where(outside, .06, 1.)
    observed = frame.nilai_pasar.gt(0).to_numpy()[query, None]
    clause = price_likelihood(frame,position,train,query,k,"klausul_pelepasan",.18)
    prior *= clause**np.where(observed, .15, .3)

    def mean_rating(likelihood, power):
        weights = prior * likelihood**power
        return np.clip((weights*k).sum(1)/weights.sum(1),47,91)

    tiers = tier_prices(frame,train,query,k,mapped.codes,len(levels))
    result = mean_rating(tiers, 1.5)
    if compare:
        old_price = price_likelihood(frame,position,train,query,k,"nilai_pasar",.04)
        return np.column_stack([mean_rating(old_price, 1.8), result])
    return result


def audit(train, y):
    frame = train.assign(target=y)
    with np.load(ROOT/"output/eda/oof_r4_reg.npz",allow_pickle=True) as saved:
        assert np.array_equal(saved["id"],train.id) and np.array_equal(saved["y"],y)
        latent = saved["oof"]
    scores=[]
    estimates=np.empty((len(y),3,2))
    for seed in range(3):
        for tr,va in KFold(5,shuffle=True,random_state=seed).split(train):
            estimates[va,seed] = predict(frame,tr,va,latent[va,seed],compare=True)
            scores.append(np.sqrt(((estimates[va,seed]-y[va,None])**2).mean(0)))
        print("seed",seed,np.mean(scores[-5:],axis=0),flush=True)
    scores=np.asarray(scores)
    print("mean fold RMSE [submitted, new]",scores.mean(0),"folds improved",sum(scores[:,1]<scores[:,0]))
    for mask in (train.nilai_pasar.gt(0),~train.nilai_pasar.gt(0)):
        print("subgroup", mask.sum(), np.sqrt(((estimates[mask]-y[mask,None,None])**2).mean(axis=(0,1))))


def export(train, y, test, sample):
    prep = RegPrep(**REG_PREP).fit(train,y)
    model = LinearRegressionGD(penalty="l1",alpha=2e-4,n_iter=20000,tol=1e-7)
    model.fit(prep.transform(train),y.astype(float))
    latent=np.clip(model.predict(prep.transform(test)),47,91)
    frame=pd.concat([train.assign(target=y),test],ignore_index=True)
    pred=predict(frame,np.arange(len(train)),np.arange(len(train),len(frame)),latent)
    path,digest=write("regression_market_tiers","reg",pred,test,sample)
    saved=pd.read_csv(path,dtype={"id":str})
    validate(saved,sample,"reg")
    assert saved.id.equals(sample.id)
    print(path,len(saved),digest,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        train,y,test,sample=read("reg")
        if args.export:
            export(train,y,test,sample)
        else:
            audit(train,y)
