"""Recover structural URL and page features from the competition's aggregated columns."""
import numpy as np
import pandas as pd


def structure(frame):
    host = frame.panjang_hostname.to_numpy(float)
    length = frame.panjang_url.to_numpy(float)
    tail = length-host
    host_mean = frame.rata_kata_host.to_numpy()
    path_mean = frame.rata_kata_path.to_numpy()
    raw_mean = frame.rata_kata_mentah.to_numpy()
    words = frame.panjang_kata_mentah.to_numpy()
    # Infer how many words belong to the hostname and path. The reported means
    # must agree with their weighted average, allowing for noisy rounded counts.
    best_cost = np.full(len(frame),np.inf)
    best_h = np.zeros(len(frame)); best_p = np.zeros(len(frame))
    for h in range(1,21):
        for delta in range(-2,3):
            p = np.where(path_mean<.5,0,np.maximum(1,words+delta-h))
            mean = (h*host_mean+p*path_mean)/(h+p)
            host_remainder=host-h*host_mean-(h-1)
            cost=((mean-raw_mean)/(.10+.015*raw_mean))**2
            cost+=((h+p-words)/1.15)**2
            cost+=(np.minimum(abs(host_remainder),abs(host_remainder-4))/2.5)**2
            cost+=(np.maximum(0, p*path_mean + p - np.nan_to_num(tail-6,nan=1e4))/3)**2
            better=cost<best_cost
            best_cost=np.where(better,cost,best_cost)
            best_h=np.where(better,h,best_h); best_p=np.where(better,p,best_p)
    total_digit=length*frame.rasio_digit_url
    host_digit=host*frame.rasio_digit_host
    url=pd.DataFrame(dict(tail=tail, fraction=host/np.maximum(length,1), host_words=best_h,path_words=best_p,
                          host_extra=host-best_h*host_mean, path_extra=tail-best_p*path_mean,
                          scheme_hint=tail-frame.jumlah_garis_miring, total_digit=total_digit,
                          host_digit=host_digit, path_digit=total_digit-host_digit,
                          hostname_span=frame.kata_terpanjang_host-frame.kata_terpendek_host,
                          path_span=frame.kata_terpanjang_path-frame.kata_terpendek_path,
                          tail_per_word=tail/(1+best_p), token_error=np.sqrt(best_cost)),index=frame.index)
    internal=frame.rasio_hyperlink_internal; external=frame.rasio_hyperlink_eksternal
    links=frame.jumlah_hyperlink
    page=pd.DataFrame(dict(internal_count=links*internal,external_count=links*external,
                           missing_fraction=1-internal-external, missing_count=links*(1-internal-external),
                           redirect_count=links*external*frame.rasio_redirect_eksternal,
                           error_count=links*external*frame.rasio_error_eksternal,
                           media_gap=100-frame.rasio_media_internal-frame.rasio_media_eksternal,
                           ratio_without_links=(links==0)*(internal+external),
                           safe_anchors=links*frame.anchor_aman/100),index=frame.index)
    return url,page


def feature_map(reference, query):
    blocks=[]
    for train,other in zip(structure(reference),structure(query)):
        cols=[]
        for col in train:
            v=np.sort(train[col].to_numpy()[np.isfinite(train[col])])
            x=other[col].to_numpy()
            rank=(np.searchsorted(v,x,'left')+np.searchsorted(v,x,'right'))/(2*len(v))
            rank=np.where(np.isfinite(x),rank,.5)
            cols.extend([rank,np.isfinite(x),*(rank>=q for q in np.arange(1,12)/12)])
        blocks.append(np.column_stack(cols).astype(np.float32))
    return blocks


def feature_kernel(a,b):
    dot=a@b.T
    dist=np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)-2*dot,0)
    return np.exp(-.035*dist)
