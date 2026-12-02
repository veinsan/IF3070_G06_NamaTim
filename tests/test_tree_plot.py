import matplotlib

matplotlib.use("Agg")

import numpy as np
from sklearn.datasets import make_classification

from src.models.decision_tree import DecisionTreeC45
from src.viz.tree_plot import plot_tree, select_splits


def _tree():
    X, y = make_classification(n_samples=2000, n_features=8, n_informative=5, flip_y=0.05, random_state=0)
    X[::9, 1] = np.nan
    return DecisionTreeC45().fit(X, y)


def test_top_n_changes_the_image(tmp_path):
    tree = _tree()
    a, b = tmp_path / "top3.png", tmp_path / "top8.png"
    assert plot_tree(tree, 3, a) == 3
    assert plot_tree(tree, 8, b, feature_names=[f"f{j}" for j in range(8)], class_names=["no", "yes"]) == 8
    assert a.stat().st_size > 0 and a.read_bytes() != b.read_bytes()


def test_selected_splits_form_a_connected_tree_from_the_root():
    tree = _tree()
    chosen = select_splits(tree.root_, 5)
    assert len(chosen) == 5 and id(tree.root_) in chosen

    def check(node, parent_chosen):
        if node["leaf"]:
            return
        assert id(node) not in chosen or parent_chosen  # a drawn split always hangs under a drawn split
        for c in node["children"]:
            check(c, id(node) in chosen)

    check(tree.root_, True)


def test_top_n_larger_than_tree_draws_every_split(tmp_path):
    tree = DecisionTreeC45(max_depth=2).fit(*make_classification(n_samples=300, random_state=1))
    n_splits = (tree.n_nodes() - 1) // 2  # binary numeric splits only
    assert plot_tree(tree, 100, tmp_path / "all.png") == n_splits
