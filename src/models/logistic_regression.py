"""Logistic Regression from scratch (NumPy only), the course version of L-01, L-02, and L-05.

Model: P(y = 1 | x) = sigmoid(x . w + b) = 1 / (1 + exp(-(x . w + b))).
Predicts class 1 when p >= 0.5, following lecture [15], [16] (M. L. Khodra, "Logistic Regression: What & Why"
and "Logistic Regression: Stochastic Gradient Ascent", 2021).

Objective minimized (equivalent to maximizing the regularized log-likelihood):

    J(w, b) = (1/n) * sum_i [ log(1 + exp(z_i)) - y_i * z_i ]
              + (l2 / 2) * ||w||_2^2  +  l1 * ||w||_1

where z_i = x_i . w + b and the bias b is never penalized.
Regularization penalties (not in the lectures, cited here):
- L2 (ridge): S. le Cessie, J. C. van Houwelingen, "Ridge Estimators in Logistic Regression",
  Applied Statistics 41(1), pp. 191-201, 1992.
- L1 (lasso): R. Tibshirani, "Regression Shrinkage and Selection via the Lasso",
  J. R. Stat. Soc. B 58(1), pp. 267-288, 1996.
- Elastic Net: H. Zou, T. Hastie, "Regularization and Variable Selection via the Elastic Net",
  J. R. Stat. Soc. B 67(2), pp. 301-320, 2005.
Because the data loss is the mean log-loss, alpha = 1 / (n * C) matches the objective of scikit-learn
LogisticRegression(C=C).

L1 is applied via the proximal soft-thresholding operator (ISTA) instead of a noisy subgradient:
- A. Beck, M. Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems",
  SIAM J. Imaging Sciences 2(1), pp. 183-202, 2009.

Supported optimizers:
- "sga"      : Stochastic Gradient Ascent on the log-likelihood, visiting rows in a seeded random
               order each epoch (lecture [16]).
- "gd"       : Plain batch (batch_size=None) or mini-batch gradient descent with step 1/L when lr="auto"
               (Beck and Teboulle 2009, section 2; mini-batch safe step from Bottou et al. 2018).
- "nesterov" : Nesterov accelerated proximal gradient (FISTA, Beck and Teboulle 2009; Y. Nesterov,
               Soviet Math. Doklady 27(2), 1983) with gradient-based adaptive restart (B. O'Donoghue,
               E. Candes, Found. Comput. Math. 15, 2015). Reproduces LogisticRegressionGD in src/kaggle/.
- "adam"     : Adaptive Moment Estimation (L-05 bonus, not taught in class), with proximal soft-thresholding
               for L1 / Elastic Net:
               D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015
               (arXiv:1412.6980); proximal extension in N. Parikh, S. Boyd, "Proximal Algorithms",
               Foundations and Trends in Optimization 1(3), 2014.

Inputs should be numeric, imputed, and standardized.
"""
import math

import numpy as np

from src.models.base import SaveLoadMixin


def _soft_threshold(w, t):
    """Proximal operator of t * ||w||_1: shrinks each coordinate toward 0 by t."""
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)


class LogisticRegressionScratch(SaveLoadMixin):
    def __init__(
        self,
        penalty=None,
        alpha=0.0,
        l1_ratio=0.5,
        lr="auto",
        n_iter=3000,
        tol=1e-6,
        batch_size=None,
        optimizer="sga",
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        record_params=False,
        random_state=42,
    ):
        if penalty not in (None, "l1", "l2", "elasticnet"):
            raise ValueError(f"penalty must be None, 'l1', 'l2', or 'elasticnet', got {penalty!r}")
        if optimizer not in ("sga", "gd", "nesterov", "adam"):
            raise ValueError(f"optimizer must be 'sga', 'gd', 'nesterov', or 'adam', got {optimizer!r}")
        if float(alpha) < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha!r}")
        if penalty == "elasticnet" and not np.ndim(l1_ratio):
            if not (0.0 <= float(l1_ratio) <= 1.0):
                raise ValueError(f"l1_ratio must be in [0, 1], got {l1_ratio!r}")
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.lr = lr
        self.n_iter = n_iter
        self.tol = tol
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.record_params = record_params
        self.random_state = random_state

    @staticmethod
    def _sigmoid(z):
        # 0.5 * (1 + tanh(z / 2)) equals 1 / (1 + exp(-z)) without overflow for large |z|
        return 0.5 * (1.0 + np.tanh(0.5 * z))

    @staticmethod
    def _init_bias(y):
        p = np.clip(float(np.mean(y)), 1e-6, 1.0 - 1e-6)
        return float(np.log(p / (1.0 - p)))

    def _l1_l2(self):
        a = float(self.alpha)
        if self.penalty == "elasticnet" and np.ndim(self.l1_ratio):
            r = np.asarray(self.l1_ratio, float)
            return a * r, a * (1.0 - r)
        if self.penalty is None:
            return 0.0, 0.0
        if self.penalty == "l2":
            return 0.0, a
        if self.penalty == "l1":
            return a, 0.0
        r = float(self.l1_ratio)
        return a * r, a * (1.0 - r)

    @staticmethod
    def _data_loss(X, y, w, b):
        # log(1 + exp(z)) - y * z = -(y * log(p) + (1 - y) * log(1 - p)), numerically stable
        z = X @ w + b
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def _objective(self, X, y, w, b, l1, l2):
        return self._data_loss(X, y, w, b) + 0.5 * float(np.sum(l2 * w * w)) + float(np.sum(l1 * np.abs(w)))

    def _grad(self, X, y, w, b):
        # gradient of mean log-loss: dJ/dw = X^T (p - y) / m, dJ/db = mean(p - y)
        r = self._sigmoid(X @ w + b) - y
        return X.T @ r / len(y), float(r.mean())

    def _resolve_lr(self, X, l2):
        if self.lr != "auto":
            return float(self.lr)
        n = X.shape[0]
        if self.optimizer == "adam":
            return 0.1 if self.batch_size is None else 0.05
        if self.optimizer == "sga" or self.batch_size is not None:
            # per-sample curvature bound for logistic loss: 0.25 * max_i ||[x_i, 1]||^2 + max(l2)
            # (L. Bottou, F. E. Curtis, J. Nocedal, SIAM Review 60(2), 2018, section 4)
            L_sample = 0.25 * (float(np.max(np.sum(X * X, axis=1))) + 1.0) + float(np.max(l2))
            if self.optimizer == "sga":
                return min(0.1, 1.0 / L_sample)
            return 1.0 / L_sample
        # full-batch Lipschitz constant: L = 0.25 * ||[X, 1]||_2^2 / n + max(l2)
        s = np.linalg.norm(np.column_stack([X, np.ones(n)]), 2)
        return 1.0 / (0.25 * s * s / n + float(np.max(l2)))

    def fit(self, X, y, init_params=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        self.classes_, yi = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(f"LogisticRegressionScratch supports binary classification, got {len(self.classes_)} classes")
        y_bin = yi.astype(float)
        n, d = X.shape
        l1, l2 = self._l1_l2()
        lr = self._resolve_lr(X, l2)

        if init_params is not None:
            b = float(init_params[0])
            w = np.asarray(init_params[1:], dtype=float).copy()
            if w.shape != (d,):
                raise ValueError(f"init_params must have length {d + 1}, got {len(init_params)}")
        else:
            w = np.zeros(d, dtype=float)
            b = self._init_bias(y_bin)

        track_params = self.record_params or (d <= 2)
        self.history_ = []
        param_trace = [np.concatenate(([b], w.copy()))] if track_params else None

        if self.optimizer == "sga":
            w, b = self._fit_sga(X, y_bin, w, b, l1, l2, lr, param_trace)
        elif self.optimizer == "adam":
            w, b = self._fit_adam(X, y_bin, w, b, l1, l2, lr, param_trace)
        elif self.batch_size is None:
            w, b = self._fit_batch_gd(X, y_bin, w, b, l1, l2, lr, param_trace)
        else:
            w, b = self._fit_minibatch_gd(X, y_bin, w, b, l1, l2, lr, param_trace)

        self.coef_ = w
        self.intercept_ = float(b)
        self.n_iter_ = len(self.history_)
        self.param_history_ = np.asarray(param_trace, dtype=float) if track_params else None
        return self

    def _fit_sga(self, X, y, w, b, l1, l2, lr, param_trace):
        """Lecture [16] Stochastic Gradient Ascent on the log-likelihood.

        Visits every training row once per epoch in a seeded shuffled order:
            b <- b + lr * (y_i - p_i)
            w <- w + lr * ((y_i - p_i) * x_i - l2 * w)
        followed by proximal soft-thresholding if L1 > 0.
        """
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        has_l1 = bool(np.any(np.asarray(l1) > 0))
        for _ in range(self.n_iter):
            w_epoch, b_epoch = w.copy(), b
            perm = rng.permutation(n)
            for idx in perm:
                xi = X[idx]
                err = y[idx] - self._sigmoid(float(xi @ w + b))  # ascent direction: (y_i - p_i)
                w = w + lr * (err * xi - l2 * w)
                b = b + lr * err
                if has_l1:
                    w = _soft_threshold(w, lr * l1)
            self.history_.append(self._objective(X, y, w, b, l1, l2))
            if param_trace is not None:
                param_trace.append(np.concatenate(([b], w.copy())))
            step = max(float(np.max(np.abs(w - w_epoch))) if d else 0.0, abs(b - b_epoch))
            if step < self.tol:
                break
        return w, b

    def _fit_batch_gd(self, X, y, w, b, l1, l2, lr, param_trace):
        """Batch gradient descent ("gd") or Nesterov/FISTA with adaptive restart ("nesterov")."""
        d = X.shape[1]
        has_l1 = bool(np.any(np.asarray(l1) > 0))
        w_prev, b_prev, t = w.copy(), b, 1.0
        for _ in range(self.n_iter):
            if self.optimizer == "nesterov":
                t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
                beta = (t - 1.0) / t_new
                vw = w + beta * (w - w_prev)
                vb = b + beta * (b - b_prev)
            else:
                t_new, vw, vb = 1.0, w, b
            gw, gb = self._grad(X, y, vw, vb)
            w_new = vw - lr * (gw + l2 * vw)
            b_new = vb - lr * gb
            if has_l1:
                w_new = _soft_threshold(w_new, lr * l1)
            if self.optimizer == "nesterov" and float((vw - w_new) @ (w_new - w) + (vb - b_new) * (b_new - b)) > 0.0:
                t_new = 1.0
            step = max(float(np.max(np.abs(w_new - w))) if d else 0.0, abs(b_new - b))
            w_prev, b_prev, w, b, t = w, b, w_new, b_new, t_new
            self.history_.append(self._objective(X, y, w, b, l1, l2))
            if param_trace is not None:
                param_trace.append(np.concatenate(([b], w.copy())))
            if step < self.tol:
                break
        return w, b

    def _fit_minibatch_gd(self, X, y, w, b, l1, l2, lr, param_trace):
        """Mini-batch gradient descent with seeded per-epoch shuffling."""
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        has_l1 = bool(np.any(np.asarray(l1) > 0))
        for _ in range(self.n_iter):
            w_epoch, b_epoch = w.copy(), b
            perm = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = perm[s : s + self.batch_size]
                gw, gb = self._grad(X[idx], y[idx], w, b)
                w = w - lr * (gw + l2 * w)
                b = b - lr * gb
                if has_l1:
                    w = _soft_threshold(w, lr * l1)
            self.history_.append(self._objective(X, y, w, b, l1, l2))
            if param_trace is not None:
                param_trace.append(np.concatenate(([b], w.copy())))
            step = max(float(np.max(np.abs(w - w_epoch))) if d else 0.0, abs(b - b_epoch))
            if step < self.tol:
                break
        return w, b

    def _fit_adam(self, X, y, w, b, l1, l2, lr, param_trace):
        """Adam optimizer (Kingma & Ba, ICLR 2015) with proximal soft-thresholding for L1.

        Maintains bias-corrected first moment m_t and second raw moment v_t of the smooth gradient:
            m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
            v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
            m_hat = m_t / (1 - beta1^t),   v_hat = v_t / (1 - beta2^t)
            theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
        When L1 > 0, applies diagonal proximal soft-thresholding with per-coordinate step
        lr / (sqrt(v_hat) + eps) to w only (bias b is never penalized).
        """
        n, d = X.shape
        b1, b2, eps = float(self.beta1), float(self.beta2), float(self.eps)
        has_l1 = bool(np.any(np.asarray(l1) > 0))
        mw = np.zeros(d, dtype=float)
        vw = np.zeros(d, dtype=float)
        mb, vb = 0.0, 0.0
        step_t = 0
        rng = np.random.default_rng(self.random_state) if self.batch_size is not None else None

        for _ in range(self.n_iter):
            w_epoch, b_epoch = w.copy(), b
            if self.batch_size is None:
                batches = [None]
            else:
                perm = rng.permutation(n)
                batches = [perm[s : s + self.batch_size] for s in range(0, n, self.batch_size)]

            for idx in batches:
                step_t += 1
                if idx is None:
                    gw, gb = self._grad(X, y, w, b)
                else:
                    gw, gb = self._grad(X[idx], y[idx], w, b)
                gw = gw + l2 * w
                mw = b1 * mw + (1.0 - b1) * gw
                vw = b2 * vw + (1.0 - b2) * (gw * gw)
                mb = b1 * mb + (1.0 - b1) * gb
                vb = b2 * vb + (1.0 - b2) * (gb * gb)

                mw_hat = mw / (1.0 - b1 ** step_t)
                vw_hat = vw / (1.0 - b2 ** step_t)
                mb_hat = mb / (1.0 - b1 ** step_t)
                vb_hat = vb / (1.0 - b2 ** step_t)

                eff_lr_w = lr / (np.sqrt(vw_hat) + eps)
                w = w - eff_lr_w * mw_hat
                b = b - (lr / (math.sqrt(vb_hat) + eps)) * mb_hat
                if has_l1:
                    w = _soft_threshold(w, eff_lr_w * l1)

            self.history_.append(self._objective(X, y, w, b, l1, l2))
            if param_trace is not None:
                param_trace.append(np.concatenate(([b], w.copy())))
            step = max(float(np.max(np.abs(w - w_epoch))) if d else 0.0, abs(b - b_epoch))
            if step < self.tol:
                break
        return w, b

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = self._sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        # lecture [16]: predict class 1 when p >= 0.5
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
