"""Final classification model (round 6): one soft-margin SVM (SMO) with one kernel that sums eight blocks.

K(a, b) = w_lin  phi(a).phi(b)                                  linear block on the Logistic Regression feature map,
                                                                  its indeks_google copy columns counted half
        + w_map  exp(-0.004 ||phi(a) - phi(b)||^2)              RBF on the same map
        + w_rbf  exp(-sum_d theta_d (z_ad - z_bd)^2)           RBF on the raw space, NCA feature weights
        + w_lap  exp(-sum_d sqrt(theta_d) |z_ad - z_bd|)       Laplacian on the raw space, same metric
        + w_dom  exp(-||u(a) - u(b)||^2 / 2) [both profiled]    domain profile (log age, registration, traffic)
        + w_hist exp(-4 sum_j v_j [bin_aj != bin_bj])           16 rank bins per column, weights v from the bins' MI
        + w_int  exp(-4 (1 - sum_j v_j [int_aj == int_bj]))      supervised intervals per column, weights from MI
        + w_seg  [g(a) == g(b)] exp(-sum_d theta^g_d (z_ad - z_bd)^2)  RBF inside each indeks_google group g, with
                                                                  NCA weights learned on the rows of that group only

theta: diagonal NCA (Goldberger et al. 2004) on the training rows, raised to 1.5 and rescaled to mean 0.05; theta^g
the same on the training rows of group g. Every statistic (preprocessing, NCA, bins, intervals, Platt) is fitted on
the training rows only. The kernel is one sum of
positive semi-definite blocks, so this stays one SVM with one kernel (multiple kernel learning form), not an
ensemble. The SMO solver, Platt scaling and NCA are cited in svm.py; the domain, histogram and interval maps
below come from the round 5g / 6 experiment scripts, now in src/kaggle/archive/.
"""
import numpy as np

from scipy.spatial.distance import cdist

from src.kaggle.models import SaveLoadMixin
from src.kaggle.prep import ClsPrep
from src.kaggle.submit import FINAL
from src.kaggle.svm import _platt, learn_nca_diag, smo

# NCA learns the feature weights on a 5,000-row subsample (round 5, r5_nca60_sub5000: same CV as every row);
# the NCA of each indeks_google group on at most 3,000 rows of that group (round 6, r6_segment_nca_w150.0)
NSUB = 5000
SEG_SUB = 3000

# ---- feature maps of the domain, histogram and interval blocks (rounds 5g and 6, copied from the experiment
# scripts now in src/kaggle/archive/: submit_cls_domain.py, exp_cls_rank_features.py, exp_cls_intervals.py) ----


def domain_profile(frame):
    profile = frame[["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web"]]
    coords = np.log1p(profile.clip(lower=0)).fillna(-1).to_numpy() / [.035, .07, .035]
    return coords, profile.gt(0).sum(axis=1).to_numpy() >= 2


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


# round 6: the NCA-Laplacian block weight 300 -> 450 (r6_reweight_ncalap450.0, +0.000022 +- 0.000018, 11/15 folds);
# + 150 x RBF inside each indeks_google group with its own NCA metric (r6_segment_nca_w150.0, +0.000051 +- 0.000026,
# 14/15 folds)
WEIGHTS = dict(linear=1., maprbf=100., ncarbf=300., ncalap=450., domain=200., hist=150., interval=150., segment=150.)
SEGMENT = "indeks_google"
# round 6: inside the linear block only, the indeks_google x thermometer copy of the map counts half
# (r6_group_scale_kind6.0_m0.5, +0.000021 +- 0.000018, 9/15 folds, after the segment block)
SPLIT_SCALE = .5


class FinalSVM(SaveLoadMixin):
    def __init__(self, C=.01, weights=None, power=1.5, nca_sub=NSUB, nca_iter=60, chunk=350, seg_sub=SEG_SUB,
                 split_scale=SPLIT_SCALE):
        self.C, self.weights, self.power = C, dict(WEIGHTS if weights is None else weights), power
        self.nca_sub, self.nca_iter, self.chunk, self.seg_sub = nca_sub, nca_iter, chunk, seg_sub
        self.split_scale = split_scale

    def _parts(self, frame):
        raw = self.z_.transform(frame).astype(np.float32)[:, np.asarray(self.z_.kinds_) == "raw"]
        dom, present = domain_profile(frame)
        return self.pb_.transform(frame).astype(np.float32), raw, dom, present

    def _maps(self, frame):
        """Histogram bins and supervised intervals of `frame`, with the statistics of the training rows."""
        _, bins, _, w_hist = map_features(self.train_, frame, self.y_)
        ints, _, w_int = adaptive_bins(self.train_, frame, self.y_, 6)
        return bins, w_hist, ints, w_int

    def kernel(self, frame):
        """Kernel rows of `frame` against the training rows, float32."""
        w = self.weights
        pb, raw, dom, present = self._parts(frame)
        bins, w_hist, ints, w_int = self._maps(frame)
        group = frame[SEGMENT].to_numpy()
        rpb, rraw, rdom, rpresent, rbins, rints = self.ref_
        theta = self.theta_ ** self.power
        theta *= .05 / theta.mean()
        lap = np.sqrt(theta)
        lap *= .05 / lap.mean()
        sq = (rpb ** 2).sum(1)
        split = np.asarray(self.pb_.kinds_) == "split"
        split_scale = getattr(self, "split_scale", 1.)
        out = np.empty((len(pb), len(rpb)), dtype=np.float32)
        for start in range(0, len(pb), self.chunk):
            s = slice(start, start + self.chunk)
            linear = pb[s] @ rpb.T
            dist = np.maximum((pb[s] ** 2).sum(1)[:, None] + sq - 2 * linear, 0)
            if split_scale != 1.:
                linear += np.float32(split_scale - 1) * (pb[s][:, split] @ rpb[:, split].T)
            k = w["linear"] * linear + w["maprbf"] * np.exp(-.004 * dist)
            k += w["ncarbf"] * np.exp(-cdist(raw[s] * np.sqrt(theta), rraw * np.sqrt(theta), "sqeuclidean"))
            k += w["ncalap"] * np.exp(-cdist(raw[s] * lap, rraw * lap, "cityblock"))
            k += w["domain"] * np.exp(-.5 * cdist(dom[s], rdom, "sqeuclidean")) * present[s, None] * rpresent
            mismatch = np.zeros((len(pb[s]), len(rpb)), np.float32)
            for j, v in enumerate(w_hist):
                mismatch += np.float32(v) * (bins[s, j, None] != rbins[:, j])
            k += w["hist"] * np.exp(-4 * mismatch)
            match = np.zeros_like(mismatch)
            for j, v in enumerate(w_int):
                match += np.float32(v) * (ints[s, j, None] == rints[:, j])
            k += w["interval"] * np.exp(-4 * (1 - match))
            for g, theta_g in (getattr(self, "seg_theta_", {}) if w.get("segment") else {}).items():
                q, r = np.flatnonzero(group[s] == g), np.flatnonzero(self.seg_ref_ == g)
                if len(q):
                    scale = np.sqrt(theta_g)
                    k[np.ix_(q, r)] += w["segment"] * np.exp(-cdist(raw[s][q] * scale, rraw[r] * scale, "sqeuclidean"))
            out[s] = k
        return out

    def fit(self, X, y):
        X = X.drop(columns="target", errors="ignore").reset_index(drop=True)
        y = np.asarray(y)
        cfg = FINAL["classification_1"]
        self.pb_ = ClsPrep(**cfg["preps"]["pb"]).fit(X, y)
        self.z_ = ClsPrep(**cfg["preps"]["z"]).fit(X, y)
        self.train_, self.y_ = X, y
        pb, raw, dom, present = self._parts(X)
        signed = 2. * y - 1
        theta, _ = learn_nca_diag(raw.astype(float), signed, np.full(raw.shape[1], .05), n_sub=self.nca_sub,
                                  n_iter=self.nca_iter)
        self.theta_ = (.05 * theta / theta.mean()).round(4)
        self.seg_ref_, self.seg_theta_ = X[SEGMENT].to_numpy(), {}
        for g in np.unique(self.seg_ref_):
            rows = self.seg_ref_ == g
            theta_g, _ = learn_nca_diag(raw[rows].astype(float), signed[rows], np.full(raw.shape[1], .05),
                                        n_sub=self.seg_sub, n_iter=self.nca_iter)
            theta_g = (.05 * theta_g / theta_g.mean()).round(4) ** self.power
            self.seg_theta_[g] = theta_g * .05 / theta_g.mean()
        bins, _, ints, _ = self._maps(X)
        self.ref_ = (pb, raw, dom, present, bins, ints)
        gram = self.kernel(X)
        alpha, _, self.rho_, self.n_iter_ = smo(gram, signed, -np.ones(len(y)), self.C)
        self.coef_ = alpha * signed
        self.train_decision_ = gram @ self.coef_ - self.rho_
        self.platt_ = _platt(self.train_decision_, y)
        return self

    def decision_function(self, X):
        return self.kernel(X.drop(columns="target", errors="ignore").reset_index(drop=True)) @ self.coef_ - self.rho_

    def predict_proba(self, X):
        a, b = self.platt_
        p = 1 / (1 + np.exp(a * self.decision_function(X) + b))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)
