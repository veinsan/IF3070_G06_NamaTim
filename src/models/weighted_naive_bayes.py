"""Attribute-weighted Naive Bayes trained with L-BFGS, from scratch (NumPy only): bonus B-04.

Naive Bayes multiplies the likelihoods of all features as if they were independent given the class, so a group of
correlated features counts the same evidence several times. Attribute weighting gives every feature a weight:

    log P(c | x)  =  log P(c) + sum_i w_i log P(x_i | c)  -  log Z(x)

w_i = 1 for every feature is ordinary Naive Bayes. The weights are chosen to maximise the conditional
log-likelihood (CLL) of the training labels, with P(c) and P(x_i | c) estimated by counting first, exactly as in
NaiveBayesScratch. This is WANBIA-CLL: N. A. Zaidi, J. Cerquides, M. J. Carman, and G. I. Webb, "Alleviating
Naive Bayes Attribute Independence Assumption by Attribute Weighting", JMLR 14, 1947-1988, 2013, section 3.

Differences from the paper, so the problem stays unconstrained:
  - w_i = exp(u_i) keeps every weight positive (the paper bounds w with L-BFGS-B);
  - a penalty (lam / 2) * sum_i u_i^2 pulls every weight toward 1, that is toward ordinary Naive Bayes.
Objective (minimised): f(u) = -(1/n) sum_r log P(y_r | x_r; w) + (lam / 2) ||u||^2.
Gradient: df/dw_i = -(1/n) sum_r (L_{r,i,y_r} - sum_c P(c | x_r) L_{r,i,c}), with L_{r,i,c} = log P(x_ri | c),
and df/du_i = w_i * df/dw_i + lam * u_i. f is convex in w (a log-sum-exp of linear functions).

The optimizer is limited-memory BFGS (D. C. Liu and J. Nocedal, "On the Limited Memory BFGS Method for Large
Scale Optimization", Mathematical Programming 45, 1989; J. Nocedal and S. J. Wright, "Numerical Optimization",
2nd ed., 2006, algorithm 7.4 two-loop recursion and algorithm 7.5). It is not in the lectures. Each step uses the
last m pairs s = u_{k+1} - u_k and y = g_{k+1} - g_k to approximate the inverse Hessian, so the step follows the
curvature of f instead of the plain negative gradient. The step length comes from a backtracking line search with
the Armijo condition (Nocedal and Wright, algorithm 3.1), and a pair is stored only when s.y > 0, which keeps the
approximation positive definite. optimizer='gd' uses the same line search with the negative gradient as the
direction: the steepest-descent baseline.
"""
import numpy as np

from src.models.naive_bayes import NaiveBayesScratch, _is_missing


def _armijo(f, x, fx, g, d, step=1.0, c1=1e-4, shrink=0.5, max_halvings=40):
    """Backtracking line search: the largest step = step * shrink^k with f(x + step d) <= f(x) + c1 step g.d."""
    slope = float(g @ d)
    n_eval = 0
    for _ in range(max_halvings):
        x_new = x + step * d
        f_new, g_new = f(x_new)
        n_eval += 1
        if f_new <= fx + c1 * step * slope:
            return x_new, f_new, g_new, n_eval
        step *= shrink
    return x, fx, g, n_eval


def lbfgs_minimize(f, x0, m=10, max_iter=200, tol=1e-6, direction="lbfgs"):
    """Minimise f (returns value and gradient) from x0 with L-BFGS, or steepest descent if direction == 'gd'.

    Returns (x, history of f, number of function evaluations).
    """
    x = np.asarray(x0, float).copy()
    fx, g = f(x)
    history, n_eval = [fx], 1
    S, Y = [], []
    for _ in range(max_iter):
        if np.linalg.norm(g, np.inf) < tol:
            break
        if direction == "gd" or not S:
            d = -g
            step = 1.0 if S or direction == "gd" else 1.0 / max(np.linalg.norm(g), 1.0)
        else:
            # two-loop recursion (Nocedal and Wright, algorithm 7.4): d = -H_k g
            q, alphas = g.copy(), []
            for s, yv in zip(reversed(S), reversed(Y)):
                a = (s @ q) / (yv @ s)
                alphas.append(a)
                q -= a * yv
            r = q * (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])      # initial H_0 = gamma I (equation 7.20)
            for (s, yv), a in zip(zip(S, Y), reversed(alphas)):
                b = (yv @ r) / (yv @ s)
                r += s * (a - b)
            d, step = -r, 1.0
        x_new, f_new, g_new, k = _armijo(f, x, fx, g, d, step=step)
        n_eval += k
        if f_new >= fx:          # no decrease along d: converged within numerical precision
            break
        s, yv = x_new - x, g_new - g
        if s @ yv > 1e-10:       # curvature condition, keeps H_k positive definite
            S.append(s); Y.append(yv)
            if len(S) > m:
                S.pop(0); Y.pop(0)
        x, fx, g = x_new, f_new, g_new
        history.append(fx)
    return x, history, n_eval


class WeightedNaiveBayes(NaiveBayesScratch):
    def __init__(self, categorical_features=None, alpha=1.0, var_smoothing=1e-9, lam=1e-3, optimizer="lbfgs",
                 memory=10, max_iter=200, tol=1e-6):
        super().__init__(categorical_features=categorical_features, alpha=alpha, var_smoothing=var_smoothing)
        self.lam, self.optimizer, self.memory, self.max_iter, self.tol = lam, optimizer, memory, max_iter, tol

    def feature_log_likelihood(self, X):
        """log P(x_i | c) for every row, feature, and class, shape (n, d, K); 0 where the value is missing."""
        X = np.asarray(X, dtype=object if np.asarray(X).dtype == object else float)
        n, K = len(X), len(self.classes_)
        F = np.zeros((n, self.n_features_in_, K))
        if len(self.num_idx_):
            Xn = X[:, self.num_idx_].astype(float)
            for k in range(K):
                ll = -0.5 * (np.log(2 * np.pi * self.var_[k]) + (Xn - self.theta_[k]) ** 2 / self.var_[k])
                F[:, self.num_idx_, k] = np.where(np.isnan(ll), 0.0, ll)
        for j in self.categorical_features:
            index = {v: i for i, v in enumerate(self.values_[j])}
            logp, unseen = self.feature_log_prob_[j], self.unseen_log_prob_[j]
            pos = np.array([-2 if _is_missing(v) else index.get(v, -1) for v in X[:, j]])
            seen = pos >= 0
            F[seen, j, :] = logp[:, pos[seen]].T
            if unseen is not None:
                F[pos == -1, j, :] = unseen
        return F

    def _objective(self, F, Y):
        n = len(F)

        def f(u):
            w = np.exp(u)
            s = self.class_log_prior_ + np.einsum("rik,i->rk", F, w)
            s -= s.max(axis=1, keepdims=True)
            logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
            p = np.exp(logp)
            value = -np.sum(logp * Y) / n + 0.5 * self.lam * u @ u
            grad_w = -np.einsum("rik,rk->i", F, Y - p) / n
            return value, grad_w * w + self.lam * u
        return f

    def fit(self, X, y):
        super().fit(X, y)
        F = self.feature_log_likelihood(X)
        yi = np.searchsorted(self.classes_, np.asarray(y))
        Y = np.eye(len(self.classes_))[yi]
        u, self.history_, self.n_eval_ = lbfgs_minimize(
            self._objective(F, Y), np.zeros(self.n_features_in_), m=self.memory, max_iter=self.max_iter,
            tol=self.tol, direction="gd" if self.optimizer == "gd" else "lbfgs")
        self.weights_ = np.exp(u)
        self.n_iter_ = len(self.history_) - 1
        return self

    def joint_log_likelihood(self, X):
        return self.class_log_prior_ + np.einsum("rik,i->rk", self.feature_log_likelihood(X), self.weights_)
