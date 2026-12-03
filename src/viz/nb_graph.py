"""Graph image for NaiveBayesScratch (bonus B-03). matplotlib only.

Naive Bayes is the simplest Bayesian network (lecture [5]): the class is the only parent of every feature, and
the features have no edges among themselves (they are independent given the class). The image draws that
structure: the class node in the centre (an ellipse) and one arrow to each feature node (a rectangle) around it.

Edge strength is the mutual information I(A_i; C) between feature i and the class under the fitted model, in bits:
  - categorical feature: from the training counts n(a, c) stored in the model,
    I = sum_{a,c} p(a,c) log2 p(a,c) / (p(a) p(c));
  - Gaussian feature: I = sum_c P(c) integral N_c(x) log2 [N_c(x) / sum_c' P(c') N_c'(x)] dx, computed on a grid.
(T. M. Cover and J. A. Thomas, "Elements of Information Theory", 2nd ed., 2006, section 2.4.)
top_n keeps the features with the largest mutual information, so the image stays readable with 81 features.

With X and y, dashed grey lines join pairs of drawn features whose correlation within each class is at least
corr_threshold: these are the dependencies that Naive Bayes assumes away, and they explain why it double-counts
evidence. Style follows docs/DESIGN.md: feature nodes are rectangles, the class node is an ellipse.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import BoxStyle

SCRATCH, REFERENCE, TEXT = "#2563EB", "#64748B", "#1E293B"
CLASS_SHAPE = "ellipse" if "ellipse" in BoxStyle.get_styles() else "round"  # ellipse needs matplotlib >= 3.7


def _mi_counts(counts):
    joint = counts / counts.sum()
    pa, pc = joint.sum(axis=0, keepdims=True), joint.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = joint * np.log2(joint / (pa * pc))
    return float(np.nansum(terms))


def _mi_gaussian(prior, mean, var, n_grid=4001):
    sd = np.sqrt(var)
    x = np.linspace((mean - 8 * sd).min(), (mean + 8 * sd).max(), n_grid)
    dens = np.exp(-0.5 * (x[None, :] - mean[:, None]) ** 2 / var[:, None]) / np.sqrt(2 * np.pi * var[:, None])
    mix = (prior[:, None] * dens).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = np.where(dens > 0, dens * np.log2(dens / mix), 0.0)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapz was renamed in NumPy 2.0
    return float((prior * trapezoid(integrand, x, axis=1)).sum())


def feature_class_mi(model):
    """Mutual information I(A_i; C) in bits for every feature, in column order."""
    mi = np.zeros(model.n_features_in_)
    prior = np.exp(model.class_log_prior_)
    for k, j in enumerate(model.num_idx_):
        mi[j] = _mi_gaussian(prior, model.theta_[:, k], model.var_[:, k])
    for j in model.categorical_features:
        mi[j] = _mi_counts(model.counts_[j])
    return mi


def _within_class_corr(X, y):
    """Average over the classes of the correlation matrix computed inside each class (pairwise complete rows)."""
    X = np.asarray(X, float)
    mats = []
    for c in np.unique(y):
        Z = X[y == c]
        Z = (Z - np.nanmean(Z, axis=0)) / np.where(np.nanstd(Z, axis=0) > 0, np.nanstd(Z, axis=0), 1.0)
        known = ~np.isnan(Z)
        Z0 = np.where(known, Z, 0.0)
        n = known.T.astype(float) @ known.astype(float)
        mats.append((Z0.T @ Z0) / np.maximum(n, 1))
    return np.mean(mats, axis=0)


def plot_nb_graph(model, feature_names, path, top_n=20, X=None, y=None, corr_threshold=0.8,
                  class_name="class", title=None):
    """Draw the Naive Bayes network of the top_n most informative features and save it to path.

    Returns a dict with the drawn feature names, their mutual information, and the dependent pairs drawn.
    """
    names = list(feature_names)
    if len(names) != model.n_features_in_:
        raise ValueError(f"feature_names has {len(names)} names, the model has {model.n_features_in_} features")
    mi = feature_class_mi(model)
    order = np.argsort(-mi, kind="stable")[: min(top_n, len(names))]

    n = len(order)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n          # clockwise from the top, strongest first
    # an ellipse wider than tall, with alternate nodes pushed out, so long names near the top and bottom do not overlap
    radius = np.where(np.arange(n) % 2 == 0, 1.0, 1.0 if n <= 12 else 1.22)
    pos = {j: (1.25 * r * np.cos(a), r * np.sin(a)) for j, a, r in zip(order, ang, radius)}

    fig, ax = plt.subplots(figsize=(14, 12))
    ax.set_xlim(-1.95, 1.95); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.axis("off")

    pairs = []
    if X is not None and y is not None:
        R = _within_class_corr(X, np.asarray(y))
        for a in range(n):
            for b in range(a + 1, n):
                i, j = order[a], order[b]
                if abs(R[i, j]) >= corr_threshold:
                    pairs.append((names[i], names[j], float(R[i, j])))
                    (x1, y1), (x2, y2) = pos[i], pos[j]
                    ax.plot([x1, x2], [y1, y2], ls="--", lw=1, color=REFERENCE, alpha=0.6, zorder=1)

    w_max = mi[order].max() if n and mi[order].max() > 0 else 1.0
    for j in order:
        x, yy = pos[j]
        dx, dy = np.array([x, yy]) / np.hypot(x, yy)
        # the arrow starts on the class ellipse and stops at the edge of the feature box (half sizes in data units,
        # the box width grows with the name length)
        t0 = 1 / np.hypot(dx / 0.45, dy / 0.11)
        half_w, half_h = 0.0085 * max(len(names[j]), 13) + 0.05, 0.08
        t1 = min(half_w / max(abs(dx), 1e-9), half_h / max(abs(dy), 1e-9))
        ax.annotate("", xy=(x - t1 * dx, yy - t1 * dy), xytext=(t0 * dx, t0 * dy), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=SCRATCH, lw=0.8 + 5 * mi[j] / w_max,
                                    mutation_scale=14))
        ax.text(x, yy, f"{names[j]}\nI = {mi[j]:.3f} bit", ha="center", va="center", fontsize=9, color=TEXT,
                zorder=3, bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=SCRATCH, lw=1))
    ax.text(0, 0, f"{class_name}\nP = {np.round(np.exp(model.class_log_prior_), 3).tolist()}", ha="center",
            va="center", fontsize=12, fontweight="bold", color=TEXT, zorder=4,
            bbox=dict(boxstyle=f"{CLASS_SHAPE},pad=0.6", fc="#DBEAFE", ec=SCRATCH, lw=1.5))

    handles = [plt.Line2D([], [], color=SCRATCH, lw=3, label="class -> feature (width = I(feature; class))")]
    if pairs:
        handles.append(plt.Line2D([], [], color=REFERENCE, ls="--",
                                  label=f"|within-class correlation| >= {corr_threshold} (ignored by Naive Bayes)"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=10)
    ax.set_title(title or f"Naive Bayes network: top {n} of {len(names)} features by mutual information",
                 fontsize=14, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return dict(features=[names[j] for j in order], mutual_information=[float(mi[j]) for j in order],
                dependent_pairs=pairs)
