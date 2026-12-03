"""Local Fisher distance for one kernel SVM. Estimate the metric on labelled training rows only."""
import argparse
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from src.kaggle.cv import ROOT, make_splits
from src.kaggle.foldcache import load_fold
from src.kaggle.submit import read,validate,write
from src.kaggle.submit_cls_domain import prepare_domain_svm, predict_domain_svm,domain_svm_kernel
from src.kaggle.exp_cls_rank_features import domain_data
from src.kaggle.svm import smo


def fisher_coordinates(train,all_raw,y,theta):
    weight=theta**1.5
    scale=np.sqrt(weight*.05/weight.mean())
    x=(train*scale).astype(float)
    same=np.zeros((x.shape[1],x.shape[1]))
    other=np.zeros_like(same)
    for start in range(0,len(x),192):
        stop=min(len(x),start+192)
        ix=np.arange(start,stop)
        dist=cdist(x[ix],x,"sqeuclidean")
        dist[np.arange(len(ix)),ix]=np.inf
        for match,scatter in [(True,same),(False,other)]:
            mask=(y[ix,None]==y[None,:])==match
            near=np.argpartition(np.where(mask,dist,np.inf),7,axis=1)[:,:8]
            delta=(x[ix,None,:]-x[near]).reshape(-1,x.shape[1])
            scatter+=delta.T@delta
    same/=len(x)*8;other/=len(x)*8
    ridge=.25*np.trace(same)/len(same)
    vals,vecs=eigh(other+np.eye(len(same))*ridge,same+np.eye(len(same))*ridge)
    # Restrict the weight of near-constant features and noisy covariance directions.
    maps=[]
    for powers in [0.,1.]:
        m=vecs*np.clip(vals,.35,5.)**(powers/2)
        transformed=(x@m)
        # Match the mean squared pair distance of the learned base geometry.
        m*=np.sqrt(x.var(0).sum()/transformed.var(0).sum())
        maps.append(np.ascontiguousarray((all_raw*scale)@m,dtype=np.float32))
    return maps


def rbf(a,b):
    dot=a@b.T
    distance=np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)-2*dot,0)
    return np.exp(-distance)


VARIANTS={'reference':(0,0),'white':(180,0),'fisher':(0,180),'fisher_light':(0,55)}


def audit(seeds):
    train,y,_,_=read('cls')
    with np.load(ROOT/'output/eda/oof_r5_cls.npz',allow_pickle=True) as z:
        assert np.array_equal(z['id'],train.id) and np.array_equal(z['y'],y)
        weights=z['theta']
    results=[]
    for fold,(tr,va) in enumerate(make_splits('cls',train,y)):
        if fold//5 not in seeds:continue
        x=domain_data(load_fold('cls','pb',fold),load_fold('cls','z',fold),train.iloc[np.r_[tr,va]])
        n=len(tr); theta=weights[fold].astype(float)
        coords=fisher_coordinates(x[1][:n],x[1],y[tr],theta)
        base=domain_svm_kernel(x,tuple(a[:n] for a in x),theta,1.5)
        blocks=[rbf(a,a[:n]) for a in coords]
        row=[];signed=2.*y[tr]-1
        for mult in VARIANTS.values():
            gram=base.copy()
            for w,part in zip(mult,blocks):
                if w:gram+=w*part
            alpha,_,rho,_=smo(gram[:n],signed,-np.ones(n),.01)
            row.append(roc_auc_score(y[va],gram[n:]@(alpha*signed)-rho))
        results.append(row);print(fold,np.round(row,6),flush=True)
    a=np.array(results);print(list(VARIANTS),a.mean(0),(a>a[:,:1]).sum(0),a.reshape(-1,5,4).mean(1))


def export(name):
    train,y,test,sample=read('cls')
    prepared=prepare_domain_svm(train,y,test)
    ref,query,_,theta=prepared;n=len(y)
    coords=fisher_coordinates(ref[1],np.vstack([ref[1],query[1]]),y,theta)
    def extra(on_test):
        for weight,part in zip(VARIANTS[name],coords):
            if weight:return weight*rbf(part[n:] if on_test else part[:n],part[:n])
    scores=predict_domain_svm(prepared,y,metric_power=1.5,extra=extra)
    path,hash_value=write('classification_'+name,'cls',scores,test,sample)
    saved=pd.read_csv(path,dtype={'id':str});validate(saved,sample,'cls');assert saved.id.equals(sample.id)
    print(path,hash_value)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--export',choices=list(VARIANTS)[1:])
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.export:export(args.export)
        else:audit(args.seeds)
