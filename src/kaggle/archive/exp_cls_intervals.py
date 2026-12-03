"""Train-only supervised interval features for the single histogram SVM."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from src.kaggle.cv import ROOT,make_splits
from src.kaggle.exp_cls_landmarks import hist_add
from src.kaggle.exp_cls_rank_features import domain_data,map_features
from src.kaggle.foldcache import load_fold
from src.kaggle.submit import read,write,validate
from src.kaggle.submit_cls_domain import prepare_domain_svm,domain_svm_kernel
from src.kaggle.svm import smo,_platt


def adaptive_bins(train,rows,y,penalty):
    maps=[]; weights=[]; rarity=[]
    for col in train.drop(columns="id"):
        a=train[col].to_numpy(dtype=float); x=rows[col].to_numpy(dtype=float)
        if col in ('usia_domain','durasi_registrasi_domain'):
            a=np.where(a<0,np.nan,a);x=np.where(x<0,np.nan,x)
        keep=np.isfinite(a); values,cnt=np.unique(a[keep],return_counts=True)
        if len(values)<2:continue
        # Isolate common exact values including repeated zeros, then quantize the remaining tail.
        if len(values)>192:
            common=values[cnt>len(y)/60]
            tail=a[keep&~np.isin(a,common)]
            grid=np.r_[common,np.nextafter(common,np.inf),np.quantile(tail,np.linspace(0,1,161)) if len(tail) else []]
            thresholds=np.unique(grid); thresholds=thresholds[(thresholds>values[0])&(thresholds<=values[-1])]
        else:
            thresholds=values[1:]
        b=np.searchsorted(thresholds,a[keep],side='right')
        n=np.r_[0,np.cumsum(np.bincount(b,minlength=len(thresholds)+1))]
        p=np.r_[0,np.cumsum(np.bincount(b,weights=y[keep],minlength=len(thresholds)+1))]
        # Optimal contiguous partition. Each extra interval must pay a log-likelihood penalty.
        best=np.full(len(n),-np.inf); best[0]=0.
        parent=np.zeros(len(n),int)
        for j in range(1,len(n)):
            total=n[j]-n[:j];positive=p[j]-p[:j]
            rate=(positive+1)/(total+2)
            utility=best[:j]+positive*np.log(rate)+(total-positive)*np.log1p(-rate)-penalty
            utility[(total<20)&(np.arange(j)>0)]=-np.inf
            parent[j]=np.argmax(utility);best[j]=utility[parent[j]]
        splits=[];j=len(n)-1
        while parent[j]:
            j=parent[j];splits.append(thresholds[j-1])
        splits=np.array(splits[::-1])
        def assign(v):return np.where(np.isfinite(v),np.searchsorted(splits,v,side='right'),len(splits)+1)
        fit=assign(a); observed=assign(x)
        count=np.bincount(fit,minlength=len(splits)+2)
        positives=np.bincount(fit,weights=y,minlength=len(count))
        frac=(positives+5*y.mean())/(count+5)
        mi=np.sum(count*(frac*np.log(frac/y.mean())+(1-frac)*np.log((1-frac)/(1-y.mean()))))/len(y)
        if mi<=.0005:continue
        maps.append(observed);weights.append(mi**.6)
        rarity.append(np.sqrt(-np.log((count[observed]+1)/(len(y)+len(count)))).clip(.4,2.4))
    weights=np.asarray(weights,dtype=np.float32);weights/=weights.sum()
    return np.column_stack(maps).astype(np.uint16),np.column_stack(rarity).astype(np.float32),weights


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


SETTINGS={'reference':(0,0),'interval':(150,0),'rare_interval':(0,150),'rare_light':(0,55)}


def fit(gram,parts,y,setting):
    k=gram
    for weight,part in zip(setting,parts):
        if weight:k=k+weight*part
    n=len(y);signed=2.*y-1
    a,_,rho,_=smo(k[:n],signed,-np.ones(n),.01)
    return k[n:]@(a*signed)-rho,k[:n]@(a*signed)-rho


def run(args):
    train,y,test,sample=read('cls')
    if args.export:
        ref,q,_,theta=prepare_domain_svm(train,y,test)
        x=tuple(np.concatenate([a,b]) for a,b in zip(ref,q))
        rows=pd.concat([train,test],ignore_index=True);n=len(train)
        k=domain_svm_kernel(x,ref,theta,1.5)
        _,bins,_,w=map_features(train,rows,y);hist_add(k,bins,bins[:n],w)
        parts=interval_blocks(train,rows,y,n)
        val,tr=fit(k,parts,y,SETTINGS[args.export]);a,b=_platt(tr,y)
        assert a<0
        path,digest=write('classification_hist_'+args.export,'cls',1/(1+np.exp(a*val+b)),test,sample)
        saved=pd.read_csv(path,dtype={'id':str});validate(saved,sample,'cls');assert saved.id.equals(sample.id)
        print(path,len(saved),digest)
        return
    with np.load(ROOT/'output/eda/oof_r5_cls.npz',allow_pickle=True) as cache:
        assert np.array_equal(cache['id'],train.id) and np.array_equal(cache['y'],y)
        weights=cache['theta']
    results=[]
    for fold,(tr,va) in enumerate(make_splits('cls',train,y)):
        if fold//5 not in args.seeds:continue
        n=len(tr);rows=train.iloc[np.r_[tr,va]]
        x=domain_data(load_fold('cls','pb',fold),load_fold('cls','z',fold),rows)
        k=domain_svm_kernel(x,tuple(a[:n] for a in x),weights[fold].astype(float),1.5)
        _,bins,_,w=map_features(train.iloc[tr],rows,y[tr]);hist_add(k,bins,bins[:n],w)
        parts=interval_blocks(train.iloc[tr],rows,y[tr],n)
        res=[roc_auc_score(y[va],fit(k,parts,y[tr],SETTINGS[m])[0]) for m in args.models]
        results.append(res);print(fold,np.round(res,6),flush=True)
    a=np.array(results);print(args.models,a.mean(0),(a>a[:,:1]).sum(0),a.reshape(-1,5,len(args.models)).mean(1))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--models',nargs='+',choices=SETTINGS,default=list(SETTINGS))
    parser.add_argument('--export',choices=list(SETTINGS)[1:])
    with threadpool_limits(limits=2):run(parser.parse_args())
