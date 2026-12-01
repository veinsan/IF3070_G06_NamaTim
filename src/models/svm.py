"""Soft-margin SVM classifier from scratch (NumPy only), the course version of V-01.

Lectures [17]-[19]: maximize the margin 2/||w|| with slack variables and penalty C. In the dual form

    max_a  sum_i a_i - 1/2 sum_i sum_j a_i a_j y_i y_j K(x_i, x_j)   s.t.  0 <= a_i <= C,  sum_i a_i y_i = 0

and the decision function is f(x) = sum_i a_i y_i K(x_i, x) + b, with y_i in {-1, +1}.
The lecture solves the dual with a quadratic programming solver, which NumPy does not have, so the dual is solved
with Sequential Minimal Optimization (SMO), which updates two multipliers at a time analytically:
  - J. Platt, "Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector Machines",
    Microsoft Research MSR-TR-98-14, 1998.
  - Pair selection with second-order information (WSS2), the clipping of the pair to the box, and the bias follow
    R.-E. Fan, P.-H. Chen, C.-J. Lin, "Working Set Selection Using Second Order Information for Training SVM",
    JMLR 6, 2005, and C.-C. Chang, C.-J. Lin, "LIBSVM: a library for support vector machines", ACM TIST 2011
    (Solver::select_working_set, Solver::Solve, Solver::calculate_rho).
predict_proba maps the decision value through a sigmoid fitted on the training decision values (Platt scaling):
  - J. Platt, "Probabilistic outputs for support vector machines", 1999, with the smoothed targets and Newton
    steps of H.-T. Lin, C.-J. Lin, R. Weng, "A note on Platt's probabilistic outputs for support vector machines",
    Machine Learning 68, 2007.
Kernels: linear <a, b>, polynomial (gamma <a, b> + coef0)^degree, RBF exp(-gamma ||a - b||^2), with
gamma='scale' = 1 / (n_features * Var(X)) as in scikit-learn so both use the same kernel. Inputs should be
standardized, since the SVM is sensitive to feature scale [25].
"""
import numpy as np

from src.models.base import SaveLoadMixin

TAU = 1e-12  # replaces a non-positive curvature, as in LIBSVM


def _sqdist(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def smo(K, z, C, tol=1e-3, max_iter=1_000_000):
    """Solve min_a 1/2 a'Qa - e'a s.t. z'a = 0, 0 <= a <= C, with Q_ij = z_i z_j K_ij (the dual above, negated).

    G is the gradient Q a - e. Each step picks the pair (i, j) that violates the optimality conditions most
    (WSS2), moves both along z_i a_i + z_j a_j = const to the minimum of the objective, and clips to the box.
    It stops when the largest violation m(a) - M(a) is below tol. Returns (a, b, number of iterations)."""
    n = len(z)
    Kd = np.diagonal(K).copy()
    a = np.zeros(n)
    G = -np.ones(n)
    up_pos = z > 0
    it = 0
    for it in range(1, max_iter + 1):
        mz = -z * G
        # I_up: a_i can move up along z (a < C for y = +1, a > 0 for y = -1); I_low is the mirror set
        up = np.where(up_pos, a < C, a > 0)
        low = np.where(up_pos, a > 0, a < C)
        cand = np.where(up, mz, -np.inf)
        i = int(np.argmax(cand))
        g_max = cand[i]
        g_min = np.min(np.where(low, mz, np.inf))
        if g_max - g_min < tol:
            break
        # second-order choice of j: the largest decrease of the objective, -(b_ij)^2 / curvature_ij
        b = g_max - mz
        curv = Kd[i] + Kd - 2.0 * K[i]
        curv[curv <= 0] = TAU
        j = int(np.argmin(np.where(low & (b > 0), -(b * b) / curv, np.inf)))
        ai, aj = a[i], a[j]
        if z[i] != z[j]:
            q = max(Kd[i] + Kd[j] + 2.0 * z[i] * z[j] * K[i, j], TAU)
            delta = (-G[i] - G[j]) / q
            diff = ai - aj
            ni, nj = ai + delta, aj + delta
            if diff > 0:
                if nj < 0:
                    nj, ni = 0.0, diff
                if ni > C:
                    ni, nj = C, C - diff
            else:
                if ni < 0:
                    ni, nj = 0.0, -diff
                if nj > C:
                    nj, ni = C, C + diff
        else:
            q = max(Kd[i] + Kd[j] - 2.0 * z[i] * z[j] * K[i, j], TAU)
            delta = (G[i] - G[j]) / q
            s = ai + aj
            ni, nj = ai - delta, aj + delta
            if s > C:
                if ni > C:
                    ni, nj = C, s - C
                if nj > C:
                    nj, ni = C, s - C
            else:
                if nj < 0:
                    nj, ni = 0.0, s
                if ni < 0:
                    ni, nj = 0.0, s
        a[i], a[j] = ni, nj
        # only two multipliers changed, so the gradient is updated with two kernel rows
        G += z * (z[i] * (ni - ai) * K[i] + z[j] * (nj - aj) * K[j])
    # bias: the average over free support vectors (0 < a < C), where z_i f(x_i) = 1 holds exactly
    zG = z * G
    free = (a > 0) & (a < C)
    if free.any():
        rho = zG[free].mean()
    else:
        at_c = a >= C
        ub = np.where(up_pos, ~at_c, at_c)
        lb = np.where(up_pos, at_c, ~at_c)
        rho = 0.5 * (zG[ub].min() + zG[lb].max())
    return a, -rho, it


def platt(f, y, n_iter=100):
    """Fit P(y = 1 | f) = 1 / (1 + exp(A f + B)) by Newton's method on smoothed targets (Lin, Lin, Weng 2007)."""
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    t = np.where(y == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
    A, B = 0.0, np.log((n0 + 1.0) / (n1 + 1.0))
    for _ in range(n_iter):
        p = 1.0 / (1.0 + np.exp(np.clip(f * A + B, -500, 500)))
        d1, d2 = t - p, p * (1 - p)
        g = np.array([(f * d1).sum(), d1.sum()])
        H = np.array([[(f * f * d2).sum(), (f * d2).sum()], [(f * d2).sum(), d2.sum()]]) + 1e-12 * np.eye(2)
        step = np.linalg.solve(H, g)
        A, B = A - step[0], B - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return A, B


class SVMScratch(SaveLoadMixin):
    """Binary soft-margin SVM. kernel: 'linear', 'poly', or 'rbf'. Deterministic, so random_state is unused and
    kept only for the shared interface."""

    def __init__(self, C=1.0, kernel="rbf", gamma="scale", degree=3, coef0=0.0, tol=1e-3, max_iter=1_000_000,
                 probability=True, random_state=42):
        self.C, self.kernel, self.gamma, self.degree, self.coef0 = C, kernel, gamma, degree, coef0
        self.tol, self.max_iter, self.probability, self.random_state = tol, max_iter, probability, random_state

    def _kernel(self, A, B):
        if self.kernel == "linear":
            return A @ B.T
        if self.kernel == "poly":
            return (self.gamma_ * (A @ B.T) + self.coef0) ** self.degree
        if self.kernel == "rbf":
            return np.exp(-self.gamma_ * _sqdist(A, B))
        raise ValueError(f"unknown kernel {self.kernel!r}")

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("SVMScratch is a binary classifier")
        z = np.where(y == self.classes_[1], 1.0, -1.0)
        if self.gamma == "scale":
            self.gamma_ = 1.0 / (X.shape[1] * X.var()) if X.var() > 0 else 1.0
        else:
            self.gamma_ = float(self.gamma)
        K = self._kernel(X, X)
        a, self.intercept_, self.n_iter_ = smo(K, z, self.C, self.tol, self.max_iter)
        sv = a > 0
        self.support_ = np.flatnonzero(sv)
        self.support_vectors_ = X[sv]
        self.alpha_ = a[sv]
        self.dual_coef_ = a[sv] * z[sv]  # a_i y_i
        # w is explicit only for the linear kernel: w = sum_i a_i y_i x_i
        self.coef_ = self.dual_coef_ @ self.support_vectors_ if self.kernel == "linear" else None
        f_train = K[:, sv] @ self.dual_coef_ + self.intercept_
        self.platt_ = platt(f_train, (z > 0).astype(int)) if self.probability else None
        return self

    def decision_function(self, X):
        X = np.asarray(X, float)
        out = np.empty(len(X))
        for s in range(0, len(X), 2048):  # chunks keep the kernel block small
            out[s:s + 2048] = self._kernel(X[s:s + 2048], self.support_vectors_) @ self.dual_coef_
        return out + self.intercept_

    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0).astype(int)]

    def predict_proba(self, X):
        if self.platt_ is None:
            raise AttributeError("fit with probability=True to use predict_proba")
        A, B = self.platt_
        p = 1.0 / (1.0 + np.exp(np.clip(self.decision_function(X) * A + B, -500, 500)))
        return np.column_stack([1 - p, p])
