"""Tree image for DecisionTreeC45 with a top-N parameter (bonus T-05). matplotlib only.

top_n is the number of splits drawn. The splits with the most training weight are chosen best-first from the
root (a heap on the node weight), so the drawing is always one connected tree that starts at the root; every
child of a drawn split that is not drawn itself appears as a collapsed box with the size of its subtree.
Style follows docs/DESIGN.md: decision nodes are rectangles, leaves are ellipses, class colours only for classes.
"""
import heapq
import itertools

import matplotlib.pyplot as plt
from matplotlib.patches import BoxStyle

CLASS_COLORS = ["#16A34A", "#DC2626"]  # DESIGN.md: negative (class 0), positive (class 1)
TEXT, REFERENCE = "#1E293B", "#64748B"
LEAF_SHAPE = "ellipse" if "ellipse" in BoxStyle.get_styles() else "round"  # ellipse needs matplotlib >= 3.7


def _n_nodes(node):
    return 1 + (0 if node["leaf"] else sum(_n_nodes(c) for c in node["children"]))


def select_splits(root, top_n):
    """ids of the top_n heaviest split nodes, chosen best-first from the root."""
    tie = itertools.count()  # equal weights keep the order they were found in
    heap, chosen = [], set()
    if not root["leaf"]:
        heap.append((-root["dist"].sum(), next(tie), root))
    while heap and len(chosen) < top_n:
        _, _, node = heapq.heappop(heap)
        chosen.add(id(node))
        for c in node["children"]:
            if not c["leaf"]:
                heapq.heappush(heap, (-c["dist"].sum(), next(tie), c))
    return chosen


def _fmt(v):
    return f"{v:.4g}"


def plot_tree(model, top_n, path, feature_names=None, class_names=None, title=None):
    """Draw the top_n heaviest splits of a fitted DecisionTreeC45 and save the image to path.

    Returns the number of splits drawn, min(top_n, number of splits in the tree).
    """
    root, classes = model.root_, list(model.classes_)
    names = feature_names if feature_names is not None else [f"x{j}" for j in range(1 + max(_features(root), default=0))]
    cnames = [str(c) for c in (class_names if class_names is not None else classes)]
    chosen = select_splits(root, top_n)

    # layout: the drawn leaves get x = 0, 1, 2, ... from left to right, a split sits above the middle of its children
    pos, edges, slots = {}, [], itertools.count()

    def place(node, depth):
        if id(node) in chosen:
            xs = [place(c, depth + 1) for c in node["children"]]
            for c, label in zip(node["children"], _branch_labels(node)):
                edges.append((node, c, label))
            x = sum(xs) / len(xs)
        else:
            x = next(slots)
        pos[id(node)] = (x, -depth, node)
        return x

    place(root, 0)
    n_slots = next(slots)
    depth = max(-p[1] for p in pos.values())
    fig, ax = plt.subplots(figsize=(max(8, 1.9 * n_slots), max(5, 1.6 * (depth + 1))))

    for parent, child, label in edges:
        (x0, y0, _), (x1, y1, _) = pos[id(parent)], pos[id(child)]
        ax.plot([x0, x1], [y0, y1], color=REFERENCE, lw=1, zorder=1)
        # 65% of the way down, where sibling edges are far enough apart for their labels
        ax.text(x0 + 0.65 * (x1 - x0), y0 + 0.65 * (y1 - y0), label, ha="center", va="center", fontsize=8, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=2)

    for x, y, node in pos.values():
        dist = node.get("pred", node["dist"])
        n, k = node["dist"].sum(), int(dist.argmax())
        share = dist[k] / dist.sum() if dist.sum() > 0 else 0.0
        if id(node) in chosen:
            text, box = f"{names[node['feat']]}\nn = {n:.0f}", dict(boxstyle="square,pad=0.4", fc="white", ec=TEXT)
        elif node["leaf"]:
            head = "empty branch\nparent majority" if "pred" in node else f"n = {n:.0f}"
            text = f"{cnames[k]} ({share:.0%})\n{head}"
            color = CLASS_COLORS[k % len(CLASS_COLORS)]
            box = dict(boxstyle=f"{LEAF_SHAPE},pad=0.3", fc=_tint(color, 0.2 + 0.5 * share), ec=color)
        else:
            text = f"subtree, {_n_nodes(node)} nodes\nn = {n:.0f}, {cnames[k]} {share:.0%}"
            box = dict(boxstyle="square,pad=0.4", fc="white", ec=REFERENCE, ls="--")
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color=TEXT, bbox=box, zorder=3)

    ax.set_xlim(-0.8, n_slots - 0.2)
    ax.set_ylim(-depth - 0.6, 0.6)
    ax.axis("off")
    shown = len(chosen)
    ax.set_title(title or f"C4.5 tree: top {shown} of {_count_splits(root)} splits by training weight",
                 fontsize=14, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.01, "A row with a missing value follows every branch, weighted by the branch share in brackets.",
             ha="center", fontsize=9, color=REFERENCE)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return shown


def _tint(hex_color, strength):
    """Opaque mix of hex_color with white, so edges never show through a leaf."""
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(1 - strength * (1 - c) for c in rgb)


def _features(node):
    if node["leaf"]:
        return set()
    return {node["feat"]}.union(*(_features(c) for c in node["children"]))


def _count_splits(node):
    return 0 if node["leaf"] else 1 + sum(_count_splits(c) for c in node["children"])


def _branch_labels(node):
    if node["vals"] is not None:
        return [f"= {_fmt(v)} ({f:.0%})" for v, f in zip(node["vals"], node["frac"])]
    t = _fmt(node["thr"])
    return [f"<= {t} ({node['frac'][0]:.0%})", f"> {t} ({node['frac'][1]:.0%})"]
