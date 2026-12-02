"""Linear Regression from scratch (NumPy only), the course version of G-01 to G-04.

Model: y_hat = X w + b. Training minimizes

    J(w, b) = 1/(2n) * sum_i (x_i . w + b - y_i)^2  +  penalty(w)

with penalty None, L2 (alpha/2 * ||w||^2, ridge: A. E. Hoerl, R. W. Kennard, "Ridge Regression: Biased Estimation
for Nonorthogonal Problems", Technometrics 12(1), 1970) or L1 (alpha * ||w||_1, lasso: R. Tibshirani, "Regression
Shrinkage and Selection via the Lasso", J. R. Stat. Soc. B 58(1), 1996). The bias b is never penalized.
The L2 loss matches scikit-learn Ridge(alpha=n * alpha) and the L1 loss matches Lasso(alpha).

Training is batch gradient descent (batch_size=None) or mini-batch gradient descent (batch_size=m), as the spec asks.
|w| has no gradient at 0, so the L1 part uses the proximal (soft-threshold) step of ISTA after each gradient step,
which sets small weights to exactly 0: A. Beck, M. Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm for
Linear Inverse Problems", SIAM J. Imaging Sciences 2(1), 2009.
lr="auto" uses the step 1/L, where L = ||[X, 1]||_2^2 / n + alpha_l2 bounds the curvature of J, so a batch step never
increases the loss (Beck and Teboulle 2009, section 2). With mini-batches lr="auto" uses a smaller safe step (see fit).
optimizer="nesterov" adds Nesterov momentum (FISTA, same paper) with gradient-based adaptive restart
(B. O'Donoghue, E. Candes, "Adaptive Restart for Accelerated Gradient Schemes", Found. Comput. Math. 15, 2015).
It is the same algorithm as LinearRegressionGD in src/kaggle/models.py and is the optimizer of the G-05 bonus
(Y. Nesterov, "A method for solving the convex programming problem with convergence rate O(1/k^2)", Soviet Math.
Doklady 27(2), 1983).
solver="normal" solves the normal equation (X^T X + n alpha I) theta = X^T y instead, as a comparator only.
Inputs should be numeric, imputed, and standardized.
"""
import math

import numpy as np

from src.models.base import SaveLoadMixin


def _soft_threshold(w, t):
    # proximal step of t * ||w||_1: move every weight t closer to 0, and stop at 0
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)


class LinearRegressionScratch(SaveLoadMixin):
    def __init__(self, penalty=None, alpha=0.0, batch_size=None, lr="auto", n_iter=5000, tol=1e-7,
                 optimizer="gd", solver="gd", random_state=42):
        if penalty not in (None, "l1", "l2"):
            raise ValueError(f"penalty must be None, 'l1', or 'l2', got {penalty!r}")
        if optimizer not in ("gd", "nesterov"):
            raise ValueError(f"optimizer must be 'gd' or 'nesterov', got {optimizer!r}")
        if solver not in ("gd", "normal"):
            raise ValueError(f"solver must be 'gd' or 'normal', got {solver!r}")
        self.penalty, self.alpha, self.batch_size = penalty, alpha, batch_size
        self.lr, self.n_iter, self.tol = lr, n_iter, tol
        self.optimizer, self.solver, self.random_state = optimizer, solver, random_state

    def _l1_l2(self):
        a = float(self.alpha)
        return {None: (0.0, 0.0), "l1": (a, 0.0), "l2": (0.0, a)}[self.penalty]

    def _loss(self, X, y, w, b, l1, l2):
        r = X @ w + b - y
        return float(0.5 * np.mean(r * r) + 0.5 * l2 * (w @ w) + l1 * np.abs(w).sum())

    @staticmethod
    def _grad(X, y, w, b):
        # gradient of 1/(2n) * ||X w + b - y||^2: dJ/dw = X^T r / n, dJ/db = mean(r)
        r = X @ w + b - y
        return X.T @ r / len(y), float(r.mean())

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if self.solver == "normal":
            return self._fit_normal(X, y)
        n, d = X.shape
        l1, l2 = self._l1_l2()
        if self.lr == "auto" and self.batch_size is None:
            s = np.linalg.norm(np.column_stack([X, np.ones(n)]), 2)
            lr = 1.0 / (s * s / n + l2)
        elif self.lr == "auto":
            # a mini-batch can curve more than the full data; max_i ||[x_i, 1]||^2 bounds the curvature of every
            # batch, so the step is safe for any batch (L. Bottou, F. E. Curtis, J. Nocedal, "Optimization Methods
            # for Large-Scale Machine Learning", SIAM Review 60(2), 2018, section 4)
            lr = 1.0 / (np.max(np.sum(X * X, axis=1)) + 1.0 + l2)
        else:
            lr = float(self.lr)
        w, b = np.zeros(d), float(y.mean())
        self.history_ = []
        if self.batch_size is None:
            w_prev, b_prev, t = w.copy(), b, 1.0
            for _ in range(self.n_iter):
                if self.optimizer == "nesterov":
                    # look ahead along the previous step, with weight beta that grows toward 1
                    t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
                    beta = (t - 1) / t_new
                    vw, vb = w + beta * (w - w_prev), b + beta * (b - b_prev)
                else:
                    t_new, vw, vb = 1.0, w, b
                gw, gb = self._grad(X, y, vw, vb)
                w_new = vw - lr * (gw + l2 * vw)  # the L2 gradient alpha * w is added to w only, never to b
                b_new = vb - lr * gb
                if l1 > 0:
                    w_new = _soft_threshold(w_new, lr * l1)
                # adaptive restart: when the momentum points uphill, start the momentum again from zero
                if self.optimizer == "nesterov" and (vw - w_new) @ (w_new - w) + (vb - b_new) * (b_new - b) > 0:
                    t_new = 1.0
                step = max(np.max(np.abs(w_new - w)) if d else 0.0, abs(b_new - b))
                w_prev, b_prev, w, b, t = w, b, w_new, b_new, t_new
                self.history_.append(self._loss(X, y, w, b, l1, l2))
                if step < self.tol:
                    break
        else:
            # mini-batch: one epoch visits every row once in a shuffled order, one step per batch
            rng = np.random.default_rng(self.random_state)
            for _ in range(self.n_iter):
                perm = rng.permutation(n)
                for s in range(0, n, self.batch_size):
                    idx = perm[s:s + self.batch_size]
                    gw, gb = self._grad(X[idx], y[idx], w, b)
                    w = w - lr * (gw + l2 * w)
                    b = b - lr * gb
                    if l1 > 0:
                        w = _soft_threshold(w, lr * l1)
                self.history_.append(self._loss(X, y, w, b, l1, l2))
        self.coef_, self.intercept_, self.n_iter_ = w, float(b), len(self.history_)
        return self

    def _fit_normal(self, X, y):
        if self.penalty == "l1":
            raise ValueError("the normal equation has no closed form for L1; use penalty None or 'l2'")
        n, d = X.shape
        A = np.column_stack([np.ones(n), X])  # column 0 is the bias
        reg = np.eye(d + 1) * (n * float(self.alpha) if self.penalty == "l2" else 0.0)
        reg[0, 0] = 0.0  # bias not regularized
        theta = np.linalg.solve(A.T @ A + reg, A.T @ y)
        self.intercept_, self.coef_, self.history_, self.n_iter_ = float(theta[0]), theta[1:], [], 0
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_
