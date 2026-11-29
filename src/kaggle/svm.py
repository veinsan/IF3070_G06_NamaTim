"""From-scratch kernel SVM for the Kaggle tasks (NumPy only): soft-margin SVC, epsilon-SVR, and kernel learning.

Lecture view [17]-[19]: maximize the margin 2/||w|| with slack penalty C, solved in the dual with a kernel.
NumPy has no QP solver, so the dual is solved with SMO:
  - J. Platt, "Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector Machines",
    Microsoft Research MSR-TR-98-14, 1998 (two-variable analytic updates).
  - Working-set selection with second-order information (WSS2), the update clipping, and the bias rho follow
    R.-E. Fan, P.-H. Chen, C.-J. Lin, "Working Set Selection Using Second Order Information for Training SVM",
    JMLR 6, 2005, and C.-C. Chang, C.-J. Lin, "LIBSVM: a library for support vector machines", ACM TIST 2011
    (Solver::select_working_set, Solver::Solve, calculate_rho). epsilon-SVR uses LIBSVM's 2l-variable form
    (Smola and Schoelkopf, "A tutorial on support vector regression", Statistics and Computing 2004) [25].
  - predict_proba: Platt scaling, a sigmoid fitted on the training decision values (J. Platt, "Probabilistic
    outputs for support vector machines", 1999; target smoothing and Newton steps from H.-T. Lin, C.-J. Lin,
    R. Weng, "A note on Platt's probabilistic outputs for support vector machines", Machine Learning 2007).
    It is monotone, so the AUC equals the AUC of the decision value.

Kernels are sums of blocks, K = sum_m d_m K_m(X[:, cols_m]) (one SVM with one combined kernel, as in multiple
kernel learning: G. Lanckriet et al., JMLR 2004; A. Rakotomamonjy et al., "SimpleMKL", JMLR 2008). Each block is
'linear', 'poly' (gamma <a,b> + coef0)^degree, 'rbf' exp(-gamma ||a-b||^2), or 'ard' exp(-sum_d theta_d (a_d-b_d)^2).
ARD length scales can be learned on the training rows by gradient ascent on the centered kernel-target alignment
(N. Cristianini, J. Shawe-Taylor, A. Elisseeff, J. Kandola, "On kernel-target alignment", NIPS 2002; centering from
C. Cortes, M. Mohri, A. Rostamizadeh, "Algorithms for learning kernels based on centered alignment", JMLR 2012).
"""
import numpy as np

from src.kaggle.models import SaveLoadMixin

TAU = 1e-12


def _sqdist(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0, out=d)


def block_kernel(A, B, kind, gamma=1.0, degree=3, coef0=1.0, theta=None):
    if kind == "linear":
        return A @ B.T
    if kind == "poly":
        return (gamma * (A @ B.T) + coef0) ** degree
    if kind == "rbf":
        return np.exp(-gamma * _sqdist(A, B))
    if kind == "ard":
        s = np.sqrt(theta)
        return np.exp(-_sqdist(A * s, B * s))
    if kind == "proj":  # RBF after a learned linear projection (full NCA): exp(-||P a - P b||^2)
        return np.exp(-_sqdist(A @ theta.T, B @ theta.T))
    if kind == "lap":  # weighted Laplacian kernel exp(-sum_d theta_d |a_d - b_d|) (Chapelle, Haffner, Vapnik 1999)
        D = np.zeros((len(A), len(B)))
        for d in range(A.shape[1]):
            D += theta[d] * np.abs(A[:, d:d + 1] - B[None, :, d])
        return np.exp(-D)
    raise ValueError(kind)


def kernel(A, B, blocks):
    """blocks: list of dicts {kind, weight, cols (index array or None), gamma, degree, coef0, theta}."""
    K = None
    for blk in blocks:
        cols = blk.get("cols")
        a, b = (A, B) if cols is None else (A[:, cols], B[:, cols])
        k = blk.get("weight", 1.0) * block_kernel(a, b, blk["kind"], blk.get("gamma", 1.0), blk.get("degree", 3),
                                                  blk.get("coef0", 1.0), blk.get("theta"))
        K = k if K is None else K + k
    return K


def learn_ard_alignment(X, y, theta0, n_sub=2000, n_iter=60, lr=0.05, seed=0, reg=0.0):
    """Per-feature ARD scales theta maximizing the centered alignment <Kc, yy'> / (||Kc|| ||yy'||) on a random
    training subsample (Cristianini et al. 2002, Cortes et al. 2012). Gradient ascent on log theta with Adam
    (Kingma and Ba, ICLR 2015). For regression y is the centered target. Returns theta."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sub, len(X)), replace=False)
    Xs, ys = X[idx], np.asarray(y, float)[idx]
    ys = ys - ys.mean()
    Y = np.outer(ys, ys)
    ny = np.linalg.norm(Y)
    lt = np.log(np.asarray(theta0, float))
    mom, var = np.zeros_like(lt), np.zeros_like(lt)
    best = (-np.inf, lt.copy())
    for t in range(1, n_iter + 1):
        th = np.exp(lt)
        K = np.exp(-_sqdist(Xs * np.sqrt(th), Xs * np.sqrt(th)))
        Kc = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()  # H K H without the m^3 products
        nk = np.linalg.norm(Kc)
        num = (Kc * Y).sum()
        A = num / (nk * ny)
        if A > best[0]:
            best = (A, lt.copy())
        # dA/dK (through the centering, H Y H = Y since y is centered): (Y / (nk ny)) - num Kc / (nk^3 ny)
        Gk = Y / (nk * ny) - num * Kc / (nk ** 3 * ny)
        M = Gk * K
        # dK_ij/dtheta_d = -K_ij (x_id - x_jd)^2  ->  grad_d = -sum_ij M_ij (x_id - x_jd)^2
        r = M.sum(1)
        g = -(2.0 * (r @ (Xs * Xs)) - 2.0 * np.einsum("id,id->d", Xs, M @ Xs))
        g = g * th - reg * lt  # chain rule to log theta, optional pull toward theta = 1
        mom = 0.9 * mom + 0.1 * g
        var = 0.999 * var + 0.001 * g * g
        lt = lt + lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(var / (1 - 0.999 ** t)) + 1e-12)
    return np.exp(best[1]), best[0]


def learn_nca_diag(X, y, theta0, n_sub=3000, n_iter=100, lr=0.05, seed=0, obj="acc"):
    """Per-feature scales theta (a diagonal metric d(a, b)^2 = sum_d theta_d (a_d - b_d)^2) by diagonal
    Neighbourhood Components Analysis: maximize the expected leave-one-out accuracy of a soft nearest-neighbour rule,
    f = sum_i sum_{j: y_j = y_i} p_ij, p_ij = exp(-d_ij^2) / sum_{k != i} exp(-d_ik^2)
    (J. Goldberger, S. Roweis, G. Hinton, R. Salakhutdinov, "Neighbourhood Components Analysis", NIPS 2004).
    Learned weights for the distance of a kNN rule follow the feature-weighting idea in Cunningham and Delany [21].
    Gradient ascent on log theta with Adam on a random subsample of the training rows. Returns (theta, LOO accuracy)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sub, len(X)), replace=False)
    Xs, ys = X[idx], np.asarray(y)[idx]
    same = (ys[:, None] == ys[None, :]).astype(float)
    np.fill_diagonal(same, 0.0)
    X2 = Xs * Xs
    lt = np.log(np.asarray(theta0, float))
    mom, var = np.zeros_like(lt), np.zeros_like(lt)
    best = (-np.inf, lt.copy())
    for t in range(1, n_iter + 1):
        th = np.exp(lt)
        D = _sqdist(Xs * np.sqrt(th), Xs * np.sqrt(th))
        np.fill_diagonal(D, np.inf)
        D -= D.min(1, keepdims=True)  # stable softmax per row
        P = np.exp(-D)
        P /= P.sum(1, keepdims=True)
        pi = (P * same).sum(1)
        f = pi.mean() if obj == "acc" else np.log(np.maximum(pi, 1e-12)).mean()
        if f > best[0]:
            best = (f, lt.copy())
        # df/dtheta_d = sum_ik M_ik (x_id - x_kd)^2 with M_ik = p_ik (p_i - [y_k = y_i]) (Goldberger et al., eq. 5);
        # for the log-likelihood objective sum_i log p_i (their eq. 6) the weight of row i is divided by p_i
        M = P * (pi[:, None] - same) if obj == "acc" else P * (1.0 - same / np.maximum(pi, 1e-12)[:, None])
        g = (M.sum(1) @ X2 + M.sum(0) @ X2 - 2.0 * np.einsum("id,id->d", Xs, M @ Xs)) / len(idx)
        g = g * th
        mom = 0.9 * mom + 0.1 * g
        var = 0.999 * var + 0.001 * g * g
        lt = lt + lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(var / (1 - 0.999 ** t)) + 1e-12)
    return np.exp(best[1]), best[0]


def learn_agop_diag(X, y, theta0, n_sub=3000, rounds=2, power=0.5, lam=0.1, seed=0):
    """Per-feature scales from the average gradient outer product (AGOP) of a kernel predictor, as in the Recursive
    Feature Machine (A. Radhakrishnan, D. Beaglehole, P. Pandit, M. Belkin, "Mechanism for feature learning in neural
    networks and backpropagation-free machine learning models", Science 383, 2024); the idea of using it as SVM
    feature weights comes from IF3170 G04 (github.com/MAJIIDMN/IF3170_G04_TreeIsAllYouNeed). Each round fits kernel
    ridge regression f = K alpha, (K + lam I) alpha = y - mean(y), with the current ARD-RBF kernel on a training
    subsample, takes the diagonal of the AGOP, g_d = mean_i (df/dx_d (x_i))^2, and sets theta_d proportional to
    g_d^power (same mean as theta0). For the RBF kernel, df/dx_d(x_i) = -2 theta_d sum_j alpha_j K_ij (x_id - x_jd).
    Returns (theta, training R^2 of the last surrogate)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sub, len(X)), replace=False)
    Xs, ys = X[idx], np.asarray(y, float)[idx]
    yc = ys - ys.mean()
    th = np.asarray(theta0, float).copy()
    scale = th.mean()
    r2 = np.nan
    for _ in range(rounds):
        K = np.exp(-_sqdist(Xs * np.sqrt(th), Xs * np.sqrt(th)))
        alpha = np.linalg.solve(K + lam * np.eye(len(idx)), yc)
        r2 = 1 - np.mean((K @ alpha - yc) ** 2) / np.mean(yc ** 2)
        grad = -2.0 * th * (Xs * (K @ alpha)[:, None] - K @ (alpha[:, None] * Xs))
        g = np.mean(grad ** 2, axis=0) + 1e-12
        th = g ** power
        th = th / th.mean() * scale
    return th, r2


def learn_nca_full(X, y, theta_diag, n_sub=3000, n_iter=40, lr=0.02, seed=0):
    """Full NCA (Goldberger et al., NIPS 2004): a projection matrix A with d(a, b)^2 = ||A (a - b)||^2, started from
    the diagonal solution A = diag(sqrt(theta_diag)) and refined by gradient ascent (Adam) on the same soft
    leave-one-out accuracy: df/dA = 2 A sum_ik M_ik (x_i - x_k)(x_i - x_k)', M_ik = p_ik (p_i - [y_k = y_i]).
    Returns (A, LOO accuracy)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sub, len(X)), replace=False)
    Xs, ys = X[idx], np.asarray(y)[idx]
    same = (ys[:, None] == ys[None, :]).astype(float)
    np.fill_diagonal(same, 0.0)
    A = np.diag(np.sqrt(np.asarray(theta_diag, float)))
    mom, var = np.zeros_like(A), np.zeros_like(A)
    best = (-np.inf, A.copy())
    for t in range(1, n_iter + 1):
        Z = Xs @ A.T
        D = _sqdist(Z, Z)
        np.fill_diagonal(D, np.inf)
        D -= D.min(1, keepdims=True)
        P = np.exp(-D)
        P /= P.sum(1, keepdims=True)
        pi = (P * same).sum(1)
        f = pi.mean()
        if f > best[0]:
            best = (f, A.copy())
        M = P * (pi[:, None] - same)
        Lap = np.diag(M.sum(1) + M.sum(0)) - M - M.T
        g = 2.0 * A @ (Xs.T @ (Lap @ Xs)) / len(idx)
        mom = 0.9 * mom + 0.1 * g
        var = 0.999 * var + 0.001 * g * g
        A = A + lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(var / (1 - 0.999 ** t)) + 1e-12)
    return best[1], best[0]


def smo(Kmat, z, p, C, eps=1e-3, max_iter=2_000_000, a0=None, G0=None):
    """min 1/2 b'Qb + p'b  s.t.  z'b = const, 0 <= b <= C, with Q_st = z_s z_t K[s mod m, t mod m] for an m x m
    kernel (n = m for SVC, n = 2m for SVR). WSS2 selection and LIBSVM update rules. Returns (b, G, rho, iters).
    a0, G0: a feasible starting point and its gradient Q a0 + p (default a = 0, G = p)."""
    n, m = len(z), Kmat.shape[0]
    rep = n // m
    Kd = np.tile(np.diagonal(Kmat).astype(float), rep)
    a = np.zeros(n) if a0 is None else np.asarray(a0, float).copy()
    G = p.astype(float).copy() if G0 is None else np.asarray(G0, float).copy()
    zpos = z > 0
    it = 0
    for it in range(1, max_iter + 1):
        mz = -z * G
        at_lo, at_hi = a <= 0, a >= C
        up = np.where(zpos, ~at_hi, ~at_lo)
        low = np.where(zpos, ~at_lo, ~at_hi)
        cand_i = np.where(up, mz, -np.inf)
        i = int(np.argmax(cand_i))
        Gmax = cand_i[i]
        Gmin = np.min(np.where(low, mz, np.inf))
        if Gmax - Gmin < eps:
            break
        Ki = np.tile(Kmat[i % m], rep).astype(float, copy=False)
        b = Gmax - mz
        quad = Kd[i] + Kd - 2.0 * Ki
        quad[quad <= 0] = TAU
        obj = np.where(low & (b > 0), -(b * b) / quad, np.inf)
        j = int(np.argmin(obj))
        Kj = np.tile(Kmat[j % m], rep).astype(float, copy=False)
        Qij = z[i] * z[j] * Ki[j]
        ai, aj = a[i], a[j]
        if z[i] != z[j]:
            q = Kd[i] + Kd[j] + 2.0 * Qij
            q = q if q > 0 else TAU
            delta = (-G[i] - G[j]) / q
            diff = ai - aj
            ni, nj = ai + delta, aj + delta
            if diff > 0:
                if nj < 0:
                    nj, ni = 0.0, diff
            elif ni < 0:
                ni, nj = 0.0, -diff
            if diff > 0:
                if ni > C:
                    ni, nj = C, C - diff
            elif nj > C:
                nj, ni = C, C + diff
        else:
            q = Kd[i] + Kd[j] - 2.0 * Qij
            q = q if q > 0 else TAU
            delta = (G[i] - G[j]) / q
            s = ai + aj
            ni, nj = ai - delta, aj + delta
            if s > C:
                if ni > C:
                    ni, nj = C, s - C
            elif nj < 0:
                nj, ni = 0.0, s
            if s > C:
                if nj > C:
                    nj, ni = C, s - C
            elif ni < 0:
                ni, nj = 0.0, s
        a[i], a[j] = ni, nj
        G += (z * z[i] * (ni - ai)) * Ki + (z * z[j] * (nj - aj)) * Kj
    # rho (LIBSVM calculate_rho)
    zG = z * G
    free = (a > 0) & (a < C)
    if free.any():
        rho = float(zG[free].mean())
    else:
        hi = a >= C
        ub_mask = (hi & ~zpos) | (~hi & zpos)
        lb_mask = (hi & zpos) | (~hi & ~zpos)
        rho = 0.5 * (zG[ub_mask].min() + zG[lb_mask].max())
    return a, G, rho, it


def _platt(f, y, n_iter=100):
    """Sigmoid 1 / (1 + exp(A f + B)) fitted by Newton's method with smoothed targets (Lin, Lin, Weng 2007)."""
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    t = np.where(y == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
    A, B = 0.0, np.log((n0 + 1.0) / (n1 + 1.0))
    for _ in range(n_iter):
        fApB = f * A + B
        p = 1.0 / (1.0 + np.exp(np.clip(fApB, -500, 500)))
        d1, d2 = t - p, p * (1 - p)
        # gradient and Hessian of the negative log-likelihood in (A, B); Newton step theta <- theta - H^-1 g
        g = np.array([(f * d1).sum(), d1.sum()])
        H = np.array([[(f * f * d2).sum(), (f * d2).sum()], [(f * d2).sum(), d2.sum()]]) + 1e-12 * np.eye(2)
        step = np.linalg.solve(H, g)
        A, B = A - step[0], B - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return A, B


class _KernelBase(SaveLoadMixin):
    def _blocks(self, X, y):
        blocks = [dict(b) for b in self.blocks]
        for b in blocks:
            if b["kind"] in ("ard", "lap") and b.get("learn"):
                Xb = X if b.get("cols") is None else X[:, b["cols"]]
                th0 = np.full(Xb.shape[1], b.get("gamma", 1.0))
                learn = {"nca": learn_nca_diag, "nca_full": learn_nca_diag, "agop": learn_agop_diag}.get(b["learn"], learn_ard_alignment)
                th, b["learn_score"] = learn(Xb, y, th0, **b.get("learn_kw", {}))
                if b["learn"] == "nca_full":
                    # refine the diagonal metric into a full projection; keep its mean squared scale per feature
                    P, b["learn_score"] = learn_nca_full(Xb, y, th, **b.get("full_kw", {}))
                    if b.get("norm"):
                        P = P * np.sqrt(b.get("gamma", 1.0) / np.mean(np.sum(P * P, axis=0)))
                    b["kind"], b["theta"] = "proj", P
                    continue
                if b["kind"] == "lap":
                    th = np.sqrt(th)  # weights learned on squared distances -> per-feature scales of an L1 distance
                if b.get("norm"):
                    # keep only the relative feature weights; the bandwidth stays the tuned isotropic gamma
                    th = th / th.mean() * b.get("gamma", 1.0)
                b["theta"] = th * b.get("theta_scale", 1.0)
        return blocks

    def _decision(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), 2048):  # chunks keep the test kernel small
            out[s:s + 2048] = kernel(X[s:s + 2048], self.sv_, self.blocks_) @ self.coef_
        return out - self.rho_


def enn_keep(Xe, z, k=10, frac=0.8):
    """Edited nearest neighbour (D. L. Wilson, "Asymptotic properties of nearest neighbor rules using edited data",
    IEEE Trans. SMC 1972; instance selection for noise reduction in Cunningham and Delany [21]): a training row is
    dropped when at least `frac` of its k nearest other training rows carry the other label. Xe is already scaled by
    the learned metric. Returns the boolean mask of the rows that stay."""
    n = len(Xe)
    sq = (Xe * Xe).sum(1)
    keep = np.ones(n, bool)
    for s in range(0, n, 1024):
        d = sq[s:s + 1024, None] + sq[None, :] - 2.0 * Xe[s:s + 1024] @ Xe.T
        d[np.arange(len(d)), np.arange(s, s + len(d))] = np.inf  # not its own neighbour
        nb = np.argpartition(d, k, axis=1)[:, :k]
        keep[s:s + 1024] = (z[nb] != z[s:s + 1024, None]).mean(1) < frac
    return keep


class SVC(_KernelBase):
    """Binary soft-margin SVM (labels 0/1). blocks = kernel blocks (see kernel()). dtype float32 halves the memory
    of the n x n kernel matrix (6,417 training rows: 165 MB instead of 330 MB).
    loss: 'hinge' (lectures) or 'l2' (squared hinge; dual with Q + I / (2C) and no upper bound on alpha, C.-J. Hsieh
    et al., "A dual coordinate descent method for large-scale linear SVM", ICML 2008).
    edit: None or dict(k, frac) for edited-nearest-neighbour noise removal (enn_keep) in the space of the first
    RBF / ARD block, done on the training rows before the SVM is solved."""

    def __init__(self, C=1.0, blocks=({"kind": "rbf", "gamma": 0.1},), eps=1e-3, dtype=np.float64, platt=True,
                 loss="hinge", edit=None, ramp=None):
        self.C, self.blocks, self.eps, self.dtype, self.platt = C, list(blocks), eps, dtype, platt
        self.loss, self.edit, self.ramp = loss, edit, ramp

    def fit(self, X, y):
        X = np.asarray(X, float)
        z = np.where(np.asarray(y) == 1, 1.0, -1.0)
        self.blocks_ = self._blocks(X, z)
        keep = np.ones(len(z), bool)
        if getattr(self, "edit", None):
            b = next(b for b in self.blocks_ if b["kind"] in ("ard", "rbf"))
            Xb = X if b.get("cols") is None else X[:, b["cols"]]
            Xe = Xb * (np.sqrt(b["theta"]) if b["kind"] == "ard" else np.sqrt(b.get("gamma", 1.0)))
            keep = enn_keep(Xe, z, **self.edit)
        self.n_removed_ = int((~keep).sum())
        Xk, zk = X[keep], z[keep]
        K = kernel(Xk, Xk, self.blocks_).astype(self.dtype)
        l2 = getattr(self, "loss", "hinge") == "l2"
        if l2:
            K[np.diag_indices_from(K)] += 1.0 / (2.0 * self.C)
        a, G, self.rho_, self.n_iter_ = smo(K, zk, -np.ones(len(zk)), np.inf if l2 else self.C, eps=self.eps)
        beta = np.zeros(len(zk))
        ramp = getattr(self, "ramp", None)
        if ramp and not l2:
            # ramp loss R_s = H_1 - H_s by CCCP (R. Collobert, F. Sinz, J. Weston, L. Bottou, "Trading convexity for
            # scalability", ICML 2006): each step is the SVM dual with bounds -beta_i <= a_i <= C - beta_i, where
            # beta_i = C for rows with margin z_i f(x_i) < s. With a' = a + beta it is the usual box [0, C], start
            # a' = beta (a = 0, gradient -e) and linear term -e - Q beta. The loss stops growing below margin s, so
            # rows that look mislabeled cannot pull the boundary further.
            for _ in range(ramp.get("iters", 5)):
                f = zk * (G + 1.0) - self.rho_  # decision values of the current solution
                new_beta = np.where(zk * f < ramp.get("s", -1.0), self.C, 0.0)
                if np.array_equal(new_beta, beta):
                    break
                beta = new_beta
                Qb = zk * (K.astype(float) @ (zk * beta))
                a, G, self.rho_, it = smo(K, zk, -1.0 - Qb, self.C, eps=self.eps, a0=beta, G0=-np.ones(len(zk)))
                self.n_iter_ += it
        self.n_ramp_ = int((beta > 0).sum())
        a = a - beta  # signed coefficients; rows flagged by the ramp get a in [-C, 0]
        del K
        sv = a != 0
        self.sv_, self.coef_ = Xk[sv], (a * zk)[sv]
        self.n_sv_, self.n_bound_ = int(sv.sum()), int((a >= self.C).sum())
        # training decision values come from the gradient: sum_j z_j a_j K_ij = z_i (G_i + 1) (minus the L2 diagonal;
        # with the ramp shift, G is the gradient in a' and Q a' - Q beta - e = Q a - e gives the same formula)
        f_tr = zk * (G + 1.0) - self.rho_ - (a * zk / (2.0 * self.C) if l2 else 0.0)
        self.A_, self.B_ = _platt(f_tr, (zk > 0).astype(int)) if self.platt else (-1.0, 0.0)
        return self

    def decision_function(self, X):
        return self._decision(np.asarray(X, float))

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(np.clip(self.decision_function(X) * self.A_ + self.B_, -500, 500)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


class SVR(_KernelBase):
    """epsilon-SVR (LIBSVM form: variables [alpha; alpha*], labels z = [+1; -1], linear term [eps - y; eps + y])."""

    def __init__(self, C=1.0, epsilon=0.1, blocks=({"kind": "rbf", "gamma": 0.1},), eps=1e-3, dtype=np.float64):
        self.C, self.epsilon, self.blocks, self.eps, self.dtype = C, epsilon, list(blocks), eps, dtype

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.y_mean_ = y.mean()
        yc = y - self.y_mean_  # centering keeps rho small; it is added back in predict
        n = len(y)
        self.blocks_ = self._blocks(X, yc)
        K = kernel(X, X, self.blocks_).astype(self.dtype)
        z = np.r_[np.ones(n), -np.ones(n)]
        p = np.r_[self.epsilon - yc, self.epsilon + yc]
        a, G, self.rho_, self.n_iter_ = smo(K, z, p, self.C, eps=self.eps)
        del K
        coef = a[:n] - a[n:]
        sv = coef != 0
        self.sv_, self.coef_ = X[sv], coef[sv]
        self.n_sv_ = int(sv.sum())
        return self

    def predict(self, X):
        return self._decision(np.asarray(X, float)) + self.y_mean_
