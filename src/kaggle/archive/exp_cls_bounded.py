"""Compare bounded feature distances for the single histogram SVM.

Large discrepancies in just one measured feature have bounded influence in this
kernel. A train-only NCA metric sets the individual feature scales.
"""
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


CONFIGS={"reference":(0,0),"bounded":(200,0),"replace":(350,-250),"bounded_light":(65,0)}


def bounded_blocks(query,train,theta):
    weight=theta**1.5
    weight=(.05*weight/weight.mean()).astype(np.float32)
    out=np.empty((len(query),len(train)),dtype=np.float32)
    gaussian=np.empty_like(out)
    # The per-feature penalty u/(1+u) saturates; continuous small differences
    # keep their local squared-distance scale.
    for start in range(0,len(query),128):
        sl=slice(start,start+128)
        damped=np.zeros((len(query[sl]),len(train)),dtype=np.float32)
        square=np.zeros_like(damped)
        for j,w in enumerate(weight):
            delta=query[sl,j,None]-train[None,:,j]
            u=w*delta**2
            square+=u
            damped+=u/(1.+u)
        out[sl]=np.exp(-1.5*damped)
        gaussian[sl]=np.exp(-square)
    return out,gaussian


def scores(gram,blocks,y,config):
    pos,subtract=config
    k=gram.copy() if pos else gram
    if pos:k+=pos*blocks[0]
    if subtract:k+=subtract*blocks[1]
    n=len(y);signed=2.*y-1
    alpha,_,rho,_=smo(k[:n],signed,-np.ones(n),.01)
    return k[n:]@(alpha*signed)-rho,k[:n]@(alpha*signed)-rho


def run(args):
    train,y,test,sample=read('cls')
    if args.export:
        ref,query,_,theta=prepare_domain_svm(train,y,test)
        rows=pd.concat([train,test],ignore_index=True);n=len(train)
        x=tuple(np.concatenate([a,b]) for a,b in zip(ref,query))
        gram=domain_svm_kernel(x,ref,theta,1.5)
        _,bins,_,w=map_features(train,rows,y);hist_add(gram,bins,bins[:n],w)
        blocks=bounded_blocks(x[1],ref[1],theta)
        val,fit=scores(gram,blocks,y,CONFIGS[args.export]);a,b=_platt(fit,y)
        assert a<0
        path,digest=write('classification_hist_'+args.export,'cls',1/(1+np.exp(a*val+b)),test,sample)
        df=pd.read_csv(path,dtype={'id':str});validate(df,sample,'cls');assert df.id.equals(sample.id)
        print(path,len(df),digest)
        return
    with np.load(ROOT/'output/eda/oof_r5_cls.npz',allow_pickle=True) as z:
        assert np.array_equal(z['id'],train.id) and np.array_equal(y,z['y'])
        weights=z['theta']
    results=[]
    for fold,(tr,va) in enumerate(make_splits('cls',train,y)):
        if fold//5 not in args.seeds:continue
        rows=train.iloc[np.r_[tr,va]];n=len(tr)
        x=domain_data(load_fold('cls','pb',fold),load_fold('cls','z',fold),rows)
        theta=weights[fold].astype(float)
        gram=domain_svm_kernel(x,tuple(a[:n] for a in x),theta,1.5)
        _,bins,_,w=map_features(train.iloc[tr],rows,y[tr]);hist_add(gram,bins,bins[:n],w)
        blocks=bounded_blocks(x[1],x[1][:n],theta)
        res=[roc_auc_score(y[va],scores(gram,blocks,y[tr],CONFIGS[c])[0]) for c in args.models]
        print(fold,np.round(res,6),flush=True);results.append(res)
    a=np.array(results); print(args.models,a.mean(0),(a>a[:,:1]).sum(0),a.reshape(-1,5,len(args.models)).mean(1))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--models',nargs='+',choices=CONFIGS,default=list(CONFIGS))
    parser.add_argument('--export',choices=list(CONFIGS)[1:])
    with threadpool_limits(limits=2):run(parser.parse_args())
