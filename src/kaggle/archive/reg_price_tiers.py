"""Conditional log-price model, marginalizing age and potential uncertainty on the train fold."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.linalg import solve


def price_design(frame, rows, rating, group, n_groups, age_prior=(.20, .60, .20), extra=()):
    age0=frame.usia.to_numpy()[rows]
    pot0=frame.potensi.to_numpy()[rows]
    # A noisy observed age and potential can each correspond to three underlying integer values.
    offsets=np.arange(-1,2)
    age=np.clip((age0[:,None,None]+offsets[None,:,None]+np.zeros((1,1,3),int)).ravel(),16,42)
    pot=(pot0[:,None,None]+offsets[None,None,:]+np.zeros((1,3,1),int)).ravel()
    r=np.repeat(rating,9).astype(int).clip(47,91); g=np.repeat(group[rows],9)
    gap=(pot-r).clip(0,22)
    u=(r-65)/10
    columns=[];values=[]; size=0
    def add(idx, count, value=1):
        nonlocal size
        columns.append(size+idx)
        values.append(np.broadcast_to(value,idx.shape))
        size+=count
    add(r-47,45)
    add(age-16,27)
    add(gap,23)
    add((age-16)*23+gap,27*23)
    add((age-16)*n_groups+g,27*n_groups)
    add((r-47)*n_groups+g,45*n_groups)
    add((age-16),27,u)
    add(gap,23,u)
    add(r-47,45,np.clip(28-age,0,12)/8)
    add(r-47,45,np.minimum(gap,14)/8)
    add(gap*n_groups+g,23*n_groups)
    add((age-16)*n_groups+g,27*n_groups,u)
    # optional full two-way tables: rating x age ('ra') and rating x potential gap ('rg')
    if 'ra' in extra:
        add((r-47)*27+(age-16),45*27)
    if 'rg' in extra:
        add((r-47)*23+gap,45*23)
    # Decreasing growth at older ages. Near retirement potential usually equals current rating.
    age_prior=np.broadcast_to(np.asarray(age_prior,float)[None,:,None],(len(rows),3,3))
    pot_prior=np.where(pot<r,.004,1.)*np.where((age>=29)&(pot>r),.06,1.)
    prior=age_prior.reshape(-1,9)*pot_prior.reshape(-1,9)
    prior=prior/prior.sum(1,keepdims=True)
    ix=np.arange(len(r))
    X=coo_matrix((np.concatenate(values),(np.tile(ix,len(columns)),np.concatenate(columns))),shape=(len(r),size)).tocsr()
    return X,prior


def fit_tiers(frame, train, group, n_groups, column="nilai_pasar", age_prior=(.20, .60, .20), ridge=.45, sigmas=None,
              extra=()):
    """EM fit of the log-price model on the training rows with a positive price."""
    price=frame[column].to_numpy()
    y=frame.target.to_numpy()
    good=(price>0)&np.isfinite(price)
    tr=train[good[train]]
    X,prior=price_design(frame,tr,y[tr],group,n_groups,age_prior,extra)
    logv=np.log(price[tr]); center=np.median(logv); obs=logv-center
    resp=prior.copy()
    for sigma in sigmas or [.16,.12,.09,.07,.055,.045,.04,.035,.035,.035]:
        w=resp.ravel()
        gram=(X.T @ X.multiply(w[:,None])).toarray()
        gram.flat[::len(gram)+1]+=ridge
        beta=solve(gram,X.T@(w*np.repeat(obs,9)),assume_a='pos')
        err=obs[:,None]-(X@beta).reshape(-1,9)
        dens=np.exp(-.5*(err/sigma)**2)
        resp=prior*dens
        resp/=resp.sum(1,keepdims=True)+.004
    return beta, center, tuple(extra)


def tier_likelihood(model, frame, query, candidates, group, n_groups, column="nilai_pasar",
                    age_prior=(.20, .60, .20), final_sigma=.035, floor=.014):
    """Price likelihood of every candidate rating; 1 where the price is missing."""
    beta, center, extra = model
    price=frame[column].to_numpy()
    valid=((price>0)&np.isfinite(price))[query]
    out=np.ones(candidates.shape)
    for j,r in enumerate(candidates[valid].T):
        Xv,pv=price_design(frame,query[valid],r,group,n_groups,age_prior,extra)
        err=np.log(price[query[valid],None])-center-(Xv@beta).reshape(-1,9)
        # final_sigma: a scalar, or one value per query row (heteroscedastic price noise)
        scale=final_sigma[valid,None] if np.ndim(final_sigma) else final_sigma
        out[valid,j]=floor+np.sum(pv*np.exp(-.5*(err/scale)**2),axis=1)
    return out


def tier_prices(frame, train, query, candidates, group, n_groups, column="nilai_pasar", age_prior=(.20, .60, .20),
                final_sigma=.035, floor=.014, ridge=.45, sigmas=None):
    model=fit_tiers(frame,train,group,n_groups,column,age_prior,ridge,sigmas)
    return tier_likelihood(model,frame,query,candidates,group,n_groups,column,age_prior,final_sigma,floor)
