"""Final classification model (round 7): one from-scratch KNN (lectures [4], [21]).

1. Preprocessing (ClsPrep, fitted on the training rows only): sentinel -1 -> NaN, log1p of the skewed counts, median
   imputation, z-score, and a 0/1 missing indicator per column with NaN in train (91 columns).
2. Feature weights: diagonal NCA learned on the training rows (knn.learn_nca_diag, Goldberger et al., NIPS 2004),
   theta ** NCA_POWER, then column d is scaled by sqrt(theta_d / mean theta) before the distance.
3. Vote: the K nearest training rows by the Manhattan distance (METRIC = 1), each weighted by s^POWER with
   s = 1 / (1 + d) (similarity votes, knn.KNN weights='sim'); predict_proba is the weighted share of phishing
   neighbours.

The starting point k = 91, power 8 is a classmate's hint; round 7 tuned k, power, distance, and feature weights by
repeated stratified 5-fold CV (src/kaggle/exp7.py, output/experiments/r7_knn_grid.json). No helper model feeds it.
"""
import numpy as np

from src.kaggle.knn import KNN
from src.kaggle.models import SaveLoadMixin
from src.kaggle.prep import ClsPrep

PREP = dict(impute="median")
# r7_knn_final (nca|l1|91|8): CV AUC 0.99037; the fine sweep around it is flat (0.99029 to 0.99040 for k 61 to 121,
# power 8 to 9, NCA exponent 0.75 to 1.25), so the classmate's k and power stay and only the metric changed
K, POWER, METRIC, NCA_POWER = 91, 8.0, 1, 1.0


def domain_profile(frame):
    """Log domain age, registration length, and web traffic, scaled so that rows of one domain record lie within
    distance 1 (error analysis); the flag marks rows with at least two of the three values."""
    profile = frame[["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web"]]
    coords = np.log1p(profile.clip(lower=0)).fillna(-1).to_numpy() / [.035, .07, .035]
    return coords, profile.gt(0).sum(axis=1).to_numpy() >= 2


class FinalKNN(SaveLoadMixin):
    def __init__(self, k=K, power=POWER, p=METRIC, nca_power=NCA_POWER, nca_kw=None):
        self.k, self.power, self.p, self.nca_power, self.nca_kw = k, power, p, nca_power, nca_kw

    def fit(self, X, y):
        self.prep_ = ClsPrep(**PREP).fit(X, y)
        self.knn_ = KNN(k=self.k, p=self.p, weights="sim", power=self.power, learn="nca", nca_power=self.nca_power,
                        nca_kw=self.nca_kw).fit(self.prep_.transform(X), y)
        return self

    def predict_proba(self, X):
        return self.knn_.predict_proba(self.prep_.transform(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
