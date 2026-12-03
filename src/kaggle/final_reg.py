"""Final regression model (round 5b, restored as final on 2026-12-03): one from-scratch Linear Regression, gradient
descent (Nesterov) with an L1 penalty (bias not penalized), whose output is the expected integer rating.

1. Preprocessing (RegPrep, fitted on the training rows only): the round 4 feature map (position group x attributes,
   money x age / level / potential, thermometer codes, varying coefficients with four score-test pairs, standardized),
   with least squares imputation per missingness pattern (separate for goalkeepers) and a from-scratch softmax position
   classifier for a missing position (soft one-hot). The user ruled these imputation parts allowed (CONSTRAINT Q-16);
   only the price / market-value likelihood models of rounds 5g and 6 stay forbidden.
2. Fit: LinearRegressionGD, L1 alpha 2e-4, 60,000 iterations at most, tolerance 1e-9.
3. Prediction: the rating is an integer, so the output is E[round(f)], f ~ N(Xw + b, sigma^2), sigma 0.21 (0.26 for
   goalkeepers and rows without a position), with the integer support cut by potensi: at most potensi + 1, and at
   least potensi - 1 from age 29 (integers outside keep 6% of their probability), clipped to 47..91.
CV RMSE 0.35770 (r5_final_regression_1), public 0.35256 (Kaggle ref 59080264).
"""
import numpy as np

from src.kaggle.exp_reg import TK4, Y_MAX, Y_MIN
from src.kaggle.models import LinearRegressionGD, SaveLoadMixin
from src.kaggle.prep import RegPrep

PREP = dict(TK4)
FIT = dict(penalty="l1", alpha=2e-4, n_iter=60000, tol=1e-9, round_sigma=0.21)
SIGMA_SEG, SUPPORT_AGE, SUPPORT_EPS = 0.26, 29, 0.06


def sigma_rows(X):
    """Rounding sigma per row: SIGMA_SEG for goalkeepers and rows with a missing position."""
    seg = (X["posisi_utama"] == "Kiper") | X["posisi_utama"].isna()
    return np.where(seg.values, SIGMA_SEG, FIT["round_sigma"])


def support_rows(X):
    """Known range of the integer rating: at most potensi + 1 (99.9% of the training rows), and within potensi +- 1
    from age SUPPORT_AGE; integers outside keep a share SUPPORT_EPS of their probability."""
    pot, old = X["potensi"].values.astype(float), X["usia"].values >= SUPPORT_AGE
    return np.where(old, pot - 1, -np.inf), pot + 1, SUPPORT_EPS


class FinalLinReg(SaveLoadMixin):
    def __init__(self, n_iter=FIT["n_iter"]):
        self.n_iter = n_iter

    def fit(self, X, y):
        self.prep_ = RegPrep(**PREP).fit(X, y)
        self.lr_ = LinearRegressionGD(**dict(FIT, n_iter=self.n_iter)).fit(self.prep_.transform(X), np.asarray(y, float))
        return self

    def predict(self, X):
        f = self.lr_.predict(self.prep_.transform(X), round_sigma=sigma_rows(X), support=support_rows(X))
        return np.clip(f, Y_MIN, Y_MAX)
