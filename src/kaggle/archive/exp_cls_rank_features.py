"""Compare one SVM with train-fitted rank and histogram feature maps on identical folds."""
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from src.kaggle.cv import ROOT, make_splits
from src.kaggle.foldcache import load_fold
from src.kaggle.submit import read, write, validate
from src.kaggle.submit_cls_domain import domain_profile, domain_svm_kernel, prepare_domain_svm, predict_domain_svm

VARIANTS = {"reference": (0,0,0), "rank": (250,0,0), "hist": (0,150,0),
            "evidence": (0,0,180), "rank_evidence": (180,0,120)}


def map_features(train, query, labels):
    ranks=[]; bins=[]; distances=[]; importances=[]
    for col in train.drop(columns="id"):
        a=train[col].to_numpy(dtype=float)
        x=query[col].to_numpy(dtype=float)
        if col in ("usia_domain","durasi_registrasi_domain"):
            a=np.where(a<0,np.nan,a)
            x=np.where(x<0,np.nan,x)
        sorted_a=np.sort(a[np.isfinite(a)])
        if len(sorted_a)<2 or sorted_a[0]==sorted_a[-1]:
            continue
        def midrank(v):
            pct=(np.searchsorted(sorted_a,v,side="left")+np.searchsorted(sorted_a,v,side="right"))/(2*len(sorted_a))
            return np.where(np.isfinite(v),pct,-.25)
        def category(pct):
            return np.where(pct<0,16,np.minimum((16*pct).astype(int),15))
        pct=midrank(x)
        cats=category(pct)
        train_cats=category(midrank(a))
        count=np.bincount(train_cats,minlength=17)
        pos=np.bincount(train_cats,weights=labels,minlength=17)
        p=(pos+4*labels.mean())/(count+4)
        prior=labels.mean()
        information=(count*(p*np.log(p/prior)+(1-p)*np.log((1-p)/(1-prior)))).sum()/len(a)
        importances.append(max(.002,information))
        ranks.append(pct);bins.append(cats)
        distances.append(np.log(p[cats]/(1-p[cats])).clip(-5,5))
    w=np.array(importances)**.6
    w/=w.sum()
    ranks=np.column_stack(ranks)
    return ranks*w, np.column_stack(bins).astype(np.uint8), np.column_stack(distances)*w,w


def components(left, right):
    r1,b1,e1,w=left
    r2,b2,e2,_=right
    rank=np.exp(-8*cdist(r1,r2,"cityblock")).astype(np.float32)
    evidence=np.exp(-1.5*cdist(e1,e2,"cityblock")).astype(np.float32)
    hist=np.zeros((len(b1),len(b2)),dtype=np.float32)
    for j,weight in enumerate(w):
        hist+=(b1[:,j,None]!=b2[:,j])*np.float32(weight)
    return rank,np.exp(-4*hist),evidence


def domain_data(pb,raw,frame):
    return (np.vstack([pb["Xtr"],pb["Xva"]]),np.vstack([raw["Xtr"],raw["Xva"]])[:,raw["kinds"]=="raw"],*domain_profile(frame))


STRUCTURE = {"reference": (0,0), "url": (90,0), "page": (0,90), "both": (45,45), "small": (15,15)}


def structural_components(train,rows,n):
    from src.kaggle.cls_structural_features import feature_map, feature_kernel
    return [feature_kernel(a,a[:n]) for a in feature_map(train,rows)]


def audit(seeds,structural=False):
    variants=STRUCTURE if structural else VARIANTS
    from src.kaggle.svm import smo
    train,y,_,_=read('cls')
    with np.load(ROOT/'output/eda/oof_r5_cls.npz',allow_pickle=True) as cache:
        assert np.array_equal(cache['id'],train.id) and np.array_equal(cache['y'],y)
        theta=cache['theta']
    results=[]
    for fold,(tr,va) in enumerate(make_splits('cls',train,y)):
        if fold//5 not in seeds: continue
        n=len(tr); rows=train.iloc[np.r_[tr,va]]
        data=domain_data(load_fold('cls','pb',fold),load_fold('cls','z',fold),rows)
        base=domain_svm_kernel(data,tuple(x[:n] for x in data),theta[fold].astype(float),1.5)
        if structural:
            parts=structural_components(train.iloc[tr],rows,n)
        else:
            r,b,e,w=map_features(train.iloc[tr],rows,y[tr])
            parts=[np.empty_like(base) for _ in range(3)]
            for start in range(0,len(rows),320):
                sl=slice(start,start+320)
                for output,part in zip(parts,components((r[sl],b[sl],e[sl],w),(r[:n],b[:n],e[:n],w))):
                    output[sl]=part
        row=[]
        signed=2.*y[tr]-1
        for mult in variants.values():
            gram=base.copy()
            for weight,part in zip(mult,parts):
                if weight: gram+=weight*part
            alpha,_,rho,_=smo(gram[:n],signed,-np.ones(n),.01)
            row.append(roc_auc_score(y[va],gram[n:]@(alpha*signed)-rho))
        results.append(row);print(fold,np.round(row,6),flush=True)
    scores=np.array(results)
    print(list(variants),scores.mean(0),(scores>scores[:,:1]).sum(0),scores.reshape(-1,5,len(variants)).mean(1))


def export(name):
    train,y,test,sample=read('cls')
    prepared=prepare_domain_svm(train,y,test)
    all_rows=pd.concat([train,test],ignore_index=True)
    n=len(train)
    if name in STRUCTURE:
        from src.kaggle.cls_structural_features import feature_map, feature_kernel
        blocks=feature_map(train,all_rows)
    else:
        r,b,e,w=map_features(train,all_rows,y)
    def extra(test_rows):
        offset=n if test_rows else 0
        size=len(test) if test_rows else n
        result=np.zeros((size,n),dtype=np.float32)
        for start in range(0,size,320):
            stop=min(start+320,size)
            sl=slice(start+offset,stop+offset)
            if name in STRUCTURE:
                weighted=((weight,feature_kernel(x[sl],x[:n])) for weight,x in zip(STRUCTURE[name],blocks) if weight)
            else:
                weighted=zip(VARIANTS[name],components((r[sl],b[sl],e[sl],w),(r[:n],b[:n],e[:n],w)))
            for weight,part in weighted:
                if weight: result[start:stop]+=weight*part
        return result
    pred=predict_domain_svm(prepared,y,metric_power=1.5,extra=extra)
    path,digest=write('classification_'+name,'cls',pred,test,sample)
    saved=pd.read_csv(path,dtype={'id':str}); validate(saved,sample,'cls'); assert saved.id.equals(sample.id)
    print(path,len(saved),digest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--export',choices=list(VARIANTS)[1:]+list(STRUCTURE)[1:])
    parser.add_argument("--structure",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.export: export(args.export)
        else: audit(args.seeds,args.structure)
