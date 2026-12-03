"""Train-fold landmarks and adaptive hinge margins for the single histogram SVM."""
import argparse
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.kaggle.cv import ROOT, make_splits
from src.kaggle.exp_cls_rank_features import map_features,domain_data
from src.kaggle.foldcache import load_fold
from src.kaggle.submit import read,write,validate
from src.kaggle.submit_cls_domain import prepare_domain_svm,domain_svm_kernel
from src.kaggle.svm import smo,_platt

# Fraction of landmark kernel, linear feature norm exponent, local disagreement margin.
CONFIGS={'reference':(0,0,0),'landmark':(.55,0,0),'smooth':(.85,0,0),
         'cosine':(0,.75,0),'hard':(0,0,.6),'soft':(0,0,-.45),
         'hard_light':(0,0,.3),'hard_strong':(0,0,1.2),'hard_double':(0,0,2.)}


def hist_add(gram, query, ref, weights):
    for start in range(0,len(query),320):
        sl=slice(start,start+320)
        d=np.zeros((len(query[sl]),len(ref)),dtype=np.float32)
        for j,w in enumerate(weights):
            d+=np.float32(w)*(query[sl,j,None]!=ref[:,j])
        gram[sl]+=150*np.exp(-4*d)


def landmark_kernel(gram,n):
    selected=np.random.default_rng(137).choice(n,min(n,1200),replace=False)
    anchors=gram[:n][np.ix_(selected,selected)].copy()
    anchors.flat[::len(anchors)+1]+=40
    triangular=cholesky(anchors,lower=True,check_finite=False)
    basis=solve_triangular(triangular,gram[:,selected].T,lower=True,check_finite=False).T
    return basis@basis[:n].T


def linear_change(features,n):
    norm=np.maximum(np.linalg.norm(features,axis=1),1.)
    scale=(np.median(norm[:n])/norm)**.75
    return (features@features[:n].T)*(scale[:,None]*scale[:n]-1)


def disagreement(gram,y):
    # Exclude the query itself from its train-neighbour statistic.
    n=len(y); diag=np.diag(gram[:n])
    all_scores=[]
    for start in range(0,n,320):
        ix=np.arange(start,min(start+320,n))
        dist=diag[ix,None]+diag[None,:]-2*gram[ix]
        dist[np.arange(len(ix)),ix]=np.inf
        nearest=np.argpartition(dist,19,axis=1)[:,:20]
        all_scores.extend((y[nearest]!=y[ix,None]).mean(1))
    scores=np.array(all_scores)
    return scores-scores.mean()


def evaluate(gram,pb,y,options):
    n=len(y)
    landmarks=landmark_kernel(gram,n) if any(c[0] for c in options) else None
    cosine=linear_change(pb,n) if any(c[1] for c in options) else None
    hard=disagreement(gram,y) if any(c[2] for c in options) else None
    signed=2.*y-1
    for fraction,normalization,margin in options:
        k=gram
        if fraction: k=(1-fraction)*gram+fraction*landmarks
        if normalization: k=gram+cosine
        lower=-np.ones(n) if not margin else -(1+margin*hard)
        a,_,rho,_=smo(k[:n],signed,lower,.01)
        coef=a*signed
        yield k[n:]@coef-rho,k[:n]@coef-rho


def main(args):
    train,y,test,sample=read('cls')
    if args.export:
        ref,query,_,theta=prepare_domain_svm(train,y,test)
        x=tuple(np.concatenate([a,b]) for a,b in zip(ref,query))
        joined=pd.concat([train,test],ignore_index=True)
        n=len(y)
        gram=domain_svm_kernel(x,ref,theta,1.5)
        _,bins,_,weights=map_features(train,joined,y)
        hist_add(gram,bins,bins[:n],weights)
        scores,train_scores=next(evaluate(gram,x[0],y,[CONFIGS[args.export]]))
        a,b=_platt(train_scores,y)
        assert a<0
        path,digest=write('classification_hist_'+args.export,'cls',1/(1+np.exp(a*scores+b)),test,sample)
        saved=pd.read_csv(path,dtype={'id':str});validate(saved,sample,'cls');assert saved.id.equals(sample.id)
        print(path,len(saved),digest,flush=True)
        return
    with np.load(ROOT/'output/eda/oof_r5_cls.npz',allow_pickle=True) as archive:
        assert np.array_equal(archive['id'],train.id) and np.array_equal(archive['y'],y)
        theta=archive['theta']
    results=[]
    for fold,(tr,va) in enumerate(make_splits('cls',train,y)):
        if fold//5 not in args.seeds:continue
        rows=train.iloc[np.r_[tr,va]];n=len(tr)
        x=domain_data(load_fold('cls','pb',fold),load_fold('cls','z',fold),rows)
        gram=domain_svm_kernel(x,tuple(a[:n] for a in x),theta[fold].astype(float),1.5)
        _,bins,_,w=map_features(train.iloc[tr],rows,y[tr])
        hist_add(gram,bins,bins[:n],w)
        preds=evaluate(gram,x[0],y[tr],[CONFIGS[key] for key in args.models])
        row=[roc_auc_score(y[va],score) for score,_ in preds]
        print(fold,np.round(row,6),flush=True);results.append(row)
    scores=np.array(results)
    print(args.models,scores.mean(0),(scores>scores[:,:1]).sum(0),scores.reshape(-1,5,len(args.models)).mean(1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--models',nargs='+',choices=CONFIGS,default=list(CONFIGS))
    parser.add_argument('--export',choices=list(CONFIGS)[1:])
    with threadpool_limits(limits=2): main(parser.parse_args())
