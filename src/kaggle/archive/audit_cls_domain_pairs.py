"""Train-only comparison of domain kernels; export the selected single SVM with --export."""
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.kaggle.cv import ROOT, make_splits
from src.kaggle.foldcache import load_fold
from src.kaggle.submit import read
from src.kaggle.submit_cls_domain import domain_profile, kernel, main as export_domain
from src.kaggle.svm import smo

VARIANTS = {"reference": (0, 0), "host": (200, 0), "cycle": (0, 100), "combined": (200, 100)}


PROFILES = {"reference": (1., 200), "weak": (1., 60), "strong": (1., 600),
            "wide": (3., 200), "tight": (.4, 200)}


def profile_adjust(left, right, name):
    bandwidth, weight = PROFILES[name]
    x, use = domain_profile(left)
    ref, present = domain_profile(right)
    result = np.empty((len(x), len(ref)), dtype=np.float32)
    for start in range(0,len(x),350):
        sl=slice(start,start+350)
        distance=cdist(x[sl], ref, "sqeuclidean")
        diff=weight*np.exp(-.5*distance/bandwidth**2) - 200*np.exp(-.5*distance)
        result[sl]=diff * use[sl,None] * present
    return result


LOCAL = {"reference": (0, 0), "detail": (40, 0), "detail_small": (12, 0),
         "detail_index": (40, 1)}


def local_kernel(left, right, name):
    weight, by_index = LOCAL[name]
    columns = ["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web",
               "panjang_hostname", "jumlah_hyperlink", "panjang_url"]
    widths = [.026, .026, .026, .035, .055, .035]
    def coords(frame):
        return np.log1p(frame[columns].clip(lower=0)).fillna(-2).to_numpy().T
    a,b=coords(left),coords(right)
    comparable_a=left[columns].gt(0).to_numpy().T
    comparable_b=right[columns].gt(0).to_numpy().T
    result=np.empty((len(left),len(right)),dtype=np.float32)
    for start in range(0,len(left),350):
        sl=slice(start,start+350)
        total=np.zeros((len(left.iloc[sl]),len(right)),dtype=np.float32)
        for col,width in enumerate(widths):
            dist=((a[col,sl,None]-b[col,None,:])/width).astype(np.float32)
            total+=np.exp(-.5*dist**2)*comparable_a[col,sl,None]*comparable_b[col,None,:]
        if by_index:
            total*=.5+.5*(left.indeks_google.to_numpy()[sl,None]==right.indeks_google.to_numpy()[None,:])
        result[sl]=weight*total/len(columns)
    return result


def extra_kernel(left, right, variant):
    host_weight, cycle_weight = VARIANTS[variant]
    d1, _ = domain_profile(left)
    d2, _ = domain_profile(right)
    keys = ["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web"]
    def host(frame):
        return frame[["panjang_hostname","rata_kata_host","kata_terpanjang_host","rasio_digit_host"]].fillna(-5).to_numpy() / [3., .65, 2., .035]
    def cycle(frame):
        age = frame.usia_domain
        duration = frame.durasi_registrasi_domain
        phase = (age + duration) * (2 * np.pi / 365.25)
        return np.column_stack([np.cos(phase)/.45, np.sin(phase)/.45,
                                np.log1p(age.clip(lower=0))/.85,
                                np.log1p(duration.clip(lower=0))/.85,
                                np.log1p(frame.lalu_lintas_web.clip(lower=0))/3.5,
                                frame.indeks_google]).astype(float)
    h1,h2 = host(left), host(right)
    c1,c2 = cycle(left), cycle(right)
    ok1,ok2 = left[keys].gt(0).to_numpy(), right[keys].gt(0).to_numpy()
    out = np.empty((len(left), len(right)), dtype=np.float32)
    for start in range(0,len(left),350):
        sl = slice(start,start+350)
        v = np.zeros((len(h1[sl]),len(right)))
        if host_weight:
            proximity = np.exp(-.5*cdist(h1[sl], h2, "sqeuclidean"))
            match = np.zeros_like(v)
            for i,j in [(0,1),(0,2),(1,2)]:
                mask1 = ok1[sl,i] & ok1[sl,j]
                mask2 = ok2[:,i] & ok2[:,j]
                sim = np.exp(-.5*cdist(d1[sl][:,[i,j]],d2[:,[i,j]],"sqeuclidean"))
                match += sim * mask1[:,None] * mask2
            v += host_weight * proximity * match / 3.
        if cycle_weight:
            dist = cdist(c1[sl],c2,"sqeuclidean")
            mask1 = ok1[sl,0] & ok1[sl,1]
            mask2 = ok2[:,0] & ok2[:,1]
            v += cycle_weight * np.nan_to_num(np.exp(-.5*dist)) * mask1[:,None] * mask2
        out[sl] = v
    return out


METRICS = {"reference": (1., 0), "flat": (.65, 0), "sharp": (1.5, 0)}


def audit(profiles=False, local=False, metrics=False):

    variants = METRICS if metrics else LOCAL if local else PROFILES if profiles else VARIANTS
    train,y,_,_ = read("cls")
    with np.load(ROOT / "output/eda/oof_r5_cls.npz",allow_pickle=True) as cache:
        assert np.array_equal(cache["id"],train.id) and np.array_equal(cache["y"],y)
        weights = cache["theta"]
    results=[]
    for fold,(tr,va) in enumerate(make_splits("cls",train,y)):
        subset=train.iloc[np.r_[tr,va]]
        domain,active=domain_profile(subset)
        raw=load_fold("cls","z",fold)
        pb=load_fold("cls","pb",fold)
        data=(np.vstack([pb["Xtr"],pb["Xva"]]),np.vstack([raw["Xtr"],raw["Xva"]])[:,raw["kinds"]=="raw"],domain,active)
        n=len(tr)
        base=kernel(data,tuple(item[:n] for item in data),weights[fold].astype(float))
        if metrics:
            pass
        elif local:
            detail=local_kernel(subset,train.iloc[tr],"detail")
        elif not profiles:
            host=extra_kernel(subset,train.iloc[tr],"host")
            cycle=extra_kernel(subset,train.iloc[tr],"cycle")
        scores=[]
        labels=2.*y[tr]-1
        for name,(hw,cw) in variants.items():
            gram = base if metrics else base.copy()
            if metrics:
                if name != "reference":
                    gram=kernel(data,tuple(item[:n] for item in data),weights[fold].astype(float),hw)
            elif local:
                if name == "detail_index":
                    gram += detail * (.5+.5*(subset.indeks_google.to_numpy()[:,None]==train.indeks_google.to_numpy()[tr][None,:])).astype(np.float32)
                elif hw:
                    gram += (hw / 40) * detail
            elif profiles:
                if name != "reference": gram += profile_adjust(subset,train.iloc[tr],name)
            else:
                if hw: gram+=host
                if cw: gram+=cycle
            alpha,_,rho,_=smo(gram[:n],labels,-np.ones(n),.01)
            scores.append(roc_auc_score(y[va],gram[n:]@(alpha*labels)-rho))
        results.append(scores)
        print(fold,np.round(scores,6),flush=True)
    scores=np.array(results)
    print(list(variants),"mean",scores.mean(0),"wins",(scores>scores[:,:1]).sum(0),"by seed",scores.reshape(3,5,-1).mean(1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",choices=list(VARIANTS)[1:]+list(PROFILES)[1:]+list(LOCAL)[1:]+list(METRICS)[1:])
    parser.add_argument("--profiles",action="store_true")
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--metrics",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.export in METRICS:
            export_domain(name="submission_domain_"+args.export,metric_power=METRICS[args.export][0])
        elif args.export:
            fn = local_kernel if args.export in LOCAL else profile_adjust if args.export in PROFILES else extra_kernel
            export_domain(extra=lambda left,right:fn(left,right,args.export),name="submission_domain_"+args.export)
        else:
            audit(args.profiles,args.local,args.metrics)
