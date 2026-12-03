"""Kernel RankSVM with squared hinge over positive-negative pairs and L-BFGS."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular


def pair_loss(scores, positive, negative):
    # Each violating pair contributes (1 - score_pos + score_neg)^2 / 2.
    sp=scores[positive]; sn=scores[negative]
    order=np.argsort(sn)
    sorted_neg=sn[order]
    prefix=np.r_[0.,np.cumsum(sorted_neg)]
    squares=np.r_[0.,np.cumsum(sorted_neg**2)]
    first=np.searchsorted(sorted_neg,sp-1,side="right")
    n=len(sn)-first
    intercept=1-sp
    tail=prefix[-1]-prefix[first]
    loss=.5*(n*intercept**2 + 2*intercept*tail + squares[-1]-squares[first]).sum()
    sorted_pos=np.sort(sp)
    end=np.searchsorted(sorted_pos,sn+1,side="left")
    grad=np.empty(len(scores))
    grad[positive]=-(n*intercept+tail)
    grad[negative]=end*(1+sn)-np.r_[0.,np.cumsum(sorted_pos)][end]
    pairs=len(sp)*len(sn)
    return loss/pairs,grad/pairs


def factor(gram):
    a=np.array(gram,dtype=np.float32,order='F',copy=True)
    a.flat[::len(a)+1]+=.05
    return cholesky(a,lower=True,overwrite_a=True,check_finite=False)


def fit_rank(fact,labels,cost,iterations=110):
    pos=np.flatnonzero(labels==1); neg=np.flatnonzero(labels==0)
    def objective(v):
        scores=(fact@v.astype(np.float32)).astype(float)
        loss,g=pair_loss(scores,pos,neg)
        return .5*(v@v) + cost*loss, v + (fact.T@(cost*g).astype(np.float32)).astype(float)
    w=np.zeros(len(labels)); f,g=objective(w); history=[]
    for _ in range(iterations):
        if np.max(abs(g))<1e-4: break
        q=g.copy()
        alpha=[]
        for step,delta,inv in reversed(history):
            a=inv*(step@q); alpha.append(a); q-=a*delta
        if history:
            step,delta,_=history[-1]; q*= (step@delta)/(delta@delta)
        for (step,delta,inv),a in zip(history,reversed(alpha)):
            q+=step*(a-inv*(delta@q))
        scale=1.; descent=g@q
        for trial in range(30):
            u=w-scale*q
            fu,gu=objective(u)
            if fu<=f-1e-4*scale*descent: break
            scale*=.5
        else: break
        step=u-w; delta=gu-g; curvature=step@delta
        if curvature>1e-12:
            history.append((step,delta,1/curvature));history=history[-10:]
        w,f,g=u,fu,gu
    return solve_triangular(fact.T,w.astype(np.float32),lower=False,check_finite=False)


def audit(seeds):
    from src.kaggle.cv import ROOT,make_splits
    from src.kaggle.foldcache import load_fold
    from src.kaggle.submit import read
    from src.kaggle.exp_cls_rank_features import domain_data
    from src.kaggle.submit_cls_domain import domain_svm_kernel
    from src.kaggle.svm import smo
    from sklearn.metrics import roc_auc_score
    train,y,_,_=read("cls")
    with np.load(ROOT/'output/eda/oof_r5_cls.npz',allow_pickle=True) as z:
        assert np.array_equal(z['id'],train.id) and np.array_equal(z['y'],y)
        theta=z['theta']
    results=[]
    for fold,(tr,va) in enumerate(make_splits("cls",train,y)):
        if fold//5 not in seeds: continue
        data=domain_data(load_fold('cls','pb',fold),load_fold('cls','z',fold),train.iloc[np.r_[tr,va]])
        n=len(tr)
        gram=domain_svm_kernel(data,tuple(x[:n] for x in data),theta[fold].astype(float),1.5)
        signed=2.*y[tr]-1
        alpha,_,rho,_=smo(gram[:n],signed,-np.ones(n),.01)
        row=[roc_auc_score(y[va],gram[n:]@(alpha*signed)-rho)]
        chol=factor(gram[:n])
        for cost in [100,1000,6000]:
            coef=fit_rank(chol,y[tr],cost)
            row.append(roc_auc_score(y[va],gram[n:]@coef))
        results.append(row);print(fold,np.round(row,6),flush=True)
    a=np.array(results);print('AUC',a.mean(0),'wins',(a>a[:,:1]).sum(0))


if __name__=='__main__':
    import argparse
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    with threadpool_limits(limits=2):audit(parser.parse_args().seeds)
