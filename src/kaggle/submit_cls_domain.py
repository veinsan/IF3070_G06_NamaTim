"""Fit the relative-domain SVM from the classification audit and export submission.csv."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from src.kaggle.exp5 import NSUB
from src.kaggle.prep import ClsPrep
from src.kaggle.submit import FINAL, read, validate, write
from src.kaggle.svm import _platt, learn_nca_diag, smo


def domain_profile(frame):
    profile = frame[["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web"]]
    coords = np.log1p(profile.clip(lower=0)).fillna(-1).to_numpy() / [.035, .07, .035]
    return coords, profile.gt(0).sum(axis=1).to_numpy() >= 2


def domain_svm_kernel(query, train, theta, metric_power=1.):
    if metric_power != 1.:
        theta = theta**metric_power
        theta *= .05 / theta.mean()
    pb, raw, dom, present = query
    base, ref, centers, available = train
    lap = np.sqrt(theta)
    lap *= .05 / lap.mean()
    sq = (base**2).sum(1)
    result = np.empty((len(pb), len(base)), dtype=np.float32)
    for start in range(0, len(pb), 350):
        part = slice(start, start + 350)
        linear = pb[part] @ base.T
        dist = np.maximum((pb[part]**2).sum(1)[:, None] + sq - 2 * linear, 0)
        rbf = cdist(raw[part]*np.sqrt(theta), ref*np.sqrt(theta), "sqeuclidean")
        taxi = cdist(raw[part]*lap, ref*lap, "cityblock")
        result[part] = linear + 100*np.exp(-.004*dist) + 300*np.exp(-rbf) + 300*np.exp(-taxi)
        proximity = np.exp(-.5*cdist(dom[part], centers, "sqeuclidean"))
        result[part] += 200*(proximity * present[part,None] * available).astype(np.float32)
    return result


kernel = domain_svm_kernel  # compatibility with the CV audit


def prepare_domain_svm(train, y, test):
    cfg = FINAL["classification_1"]
    pb = ClsPrep(**cfg["preps"]["pb"]).fit(train, y)
    z = ClsPrep(**cfg["preps"]["z"]).fit(train, y)

    def transform(frame):
        raw = z.transform(frame).astype(np.float32)
        return (pb.transform(frame).astype(np.float32), raw[:, np.asarray(z.kinds_) == "raw"],
                *domain_profile(frame))

    ref = transform(train)
    labels = 2.*y - 1
    print("Learning the domain metric", flush=True)
    theta, _ = learn_nca_diag(ref[1].astype(float), labels, np.full(ref[1].shape[1], .05), n_sub=NSUB, n_iter=60)
    theta = (.05*theta/theta.mean()).round(4)
    return ref, transform(test), labels, theta


def predict_domain_svm(prepared, y, metric_power=1., extra=None):
    ref, query, labels, theta = prepared
    print("Fitting the full training kernel", flush=True)
    gram = domain_svm_kernel(ref, ref, theta, metric_power)
    if extra is not None:
        gram += extra(False)
    alpha, _, rho, _ = smo(gram, labels, -np.ones(len(y)), .01)
    coef = alpha*labels
    a, b = _platt(gram @ coef - rho, y)
    del gram
    test_kernel = domain_svm_kernel(query, ref, theta, metric_power)
    if extra is not None:
        test_kernel += extra(True)
    scores = test_kernel @ coef - rho
    assert a < 0
    return 1 / (1 + np.exp(a*scores + b))


def main(extra=None, name="submission", metric_power=1.):
    train, y, test, sample = read("cls")
    prepared = prepare_domain_svm(train, y, test)
    adjust = None if extra is None else lambda is_test: extra(test if is_test else train, train)
    predictions = predict_domain_svm(prepared, y, metric_power, adjust)
    path, digest = write(name, "cls", predictions, test, sample)
    saved = pd.read_csv(path, dtype={"id": str})
    validate(saved, sample, "cls")
    assert saved.id.equals(sample.id) and saved.target.nunique() > 1
    print(path, len(saved), digest)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
