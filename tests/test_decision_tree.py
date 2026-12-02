import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from src.models.decision_tree import DecisionTreeC45

# Play Tennis, lecture [9]: Outlook, Temperature, Humidity, Wind -> PlayTennis
PLAY_TENNIS = """sunny hot high weak no; sunny hot high strong no; overcast hot high weak yes; rain mild high weak yes;
    rain cool normal weak yes; rain cool normal strong no; overcast cool normal strong yes; sunny mild high weak no;
    sunny cool normal weak yes; rain mild normal weak yes; sunny mild normal strong yes; overcast mild high strong yes;
    overcast hot normal weak yes; rain mild high strong no"""


def _play_tennis():
    rows = [r.split() for r in PLAY_TENNIS.split(";")]
    codes = [{v: i for i, v in enumerate(sorted({r[j] for r in rows}))} for j in range(4)]
    X = np.array([[codes[j][r[j]] for j in range(4)] for r in rows], float)
    y = np.array([r[4] == "yes" for r in rows], int)
    return X, y


def test_play_tennis_gains_and_root():
    X, y = _play_tennis()
    tree = DecisionTreeC45(categorical_features=[0, 1, 2, 3], pruning=False).fit(X, y)
    g = tree.root_gains_
    # lecture [9]: Gain(Outlook) 0.246, Gain(Humidity) 0.151, Gain(Wind) 0.048, Gain(Temperature) 0.029
    np.testing.assert_allclose([g[0], g[2], g[3], g[1]], [0.246, 0.151, 0.048, 0.029], atol=1e-3)
    assert tree.root_["feat"] == 0
    np.testing.assert_array_equal(tree.predict(X), y)


def test_empty_branch_takes_parent_majority():
    # left of x1 = 5 the class follows the category (0 or 1) and category 2 never occurs there
    left = [[c, x] for x in (1, 2, 3, 4) for c in (0, 1)] + [[0, 4.5]]
    right = [[c, x] for x in (7, 8, 9, 10) for c in (0, 1, 2)]
    X = np.array(left + right, float)
    y = np.array([int(c) for c, _ in left] + [1] * len(right))
    tree = DecisionTreeC45(categorical_features=[0], min_samples_leaf=1, min_samples_split=2, pruning=False,
                           mdl_correction=False).fit(X, y)
    node = tree.root_["children"][0]
    assert tree.root_["feat"] == 1 and node["feat"] == 0
    empty = node["children"][2]
    assert empty["leaf"] and empty["dist"].sum() == 0
    # category 2 on the left side: the parent has 5 of class 0 and 4 of class 1, so the answer is 0
    assert tree.predict([[2, 2]])[0] == 0


def test_missing_gain_is_scaled_by_known_fraction():
    X, y = _play_tennis()
    Xn = X.copy()
    Xn[5, 0] = np.nan  # Outlook unknown in one of 14 rows
    known = DecisionTreeC45(categorical_features=[0, 1, 2, 3]).fit(np.delete(X, 5, 0), np.delete(y, 5))
    with_nan = DecisionTreeC45(categorical_features=[0, 1, 2, 3]).fit(Xn, y)
    # lecture [12]: gain = F * gain on the known rows, F = 13 / 14
    np.testing.assert_allclose(with_nan.root_gains_[0], 13 / 14 * known.root_gains_[0])


def test_missing_value_goes_down_every_branch():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=200) > 0).astype(int)
    X[rng.random(X.shape) < 0.1] = np.nan  # NaN at fit time, no imputation
    tree = DecisionTreeC45(max_depth=1, pruning=False).fit(X, y)
    root = tree.root_
    leaves = np.array([tree._leaf_proba(c["dist"]) for c in root["children"]])
    q = np.zeros((1, 3))
    q[0, root["feat"]] = np.nan
    # a row missing the split attribute gets the branch probabilities weighted by the branch fractions
    np.testing.assert_allclose(tree.predict_proba(q)[0], root["frac"] @ leaves)
    p = tree.predict_proba(X)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1), 1.0)


def test_pruning_shrinks_tree_without_losing_accuracy():
    X, y = make_classification(n_samples=1000, n_features=6, n_informative=3, flip_y=0.3, random_state=0)
    Xtr, Xva, ytr, yva = X[:600], X[600:], y[:600], y[600:]
    kw = dict(mdl_correction=False, min_samples_leaf=1, min_samples_split=2)
    full = DecisionTreeC45(pruning=False, **kw).fit(Xtr, ytr)
    pruned = DecisionTreeC45(cf=0.05, **kw).fit(Xtr, ytr)
    assert pruned.n_nodes() < full.n_nodes()
    assert (pruned.predict(Xva) == yva).mean() >= (full.predict(Xva) == yva).mean()


def _mixed_toy():
    """Three numeric and two categorical features (codes 0 to 3); the class depends on one of each."""
    rng = np.random.default_rng(0)
    num, cat = rng.normal(size=(600, 3)), rng.integers(0, 4, size=(600, 2))
    y = (num[:, 0] + 1.5 * np.isin(cat[:, 0], [1, 3]) - 0.7 + 0.5 * rng.normal(size=600) > 0).astype(int)
    X = np.column_stack([num, cat]).astype(float)
    return X[:400], X[400:], y[:400], y[400:]


def test_close_to_sklearn():
    Xtr, Xva, ytr, yva = _mixed_toy()
    ours = DecisionTreeC45(categorical_features=[3, 4]).fit(Xtr, ytr)
    sk = DecisionTreeClassifier(criterion="entropy", ccp_alpha=0.01, random_state=0).fit(Xtr, ytr)
    assert abs((ours.predict(Xva) == yva).mean() - (sk.predict(Xva) == yva).mean()) <= 0.05


def test_save_load_round_trip(tmp_path):
    Xtr, Xva, ytr, _ = _mixed_toy()
    Xva = Xva.copy()
    Xva[::5, 0] = np.nan
    tree = DecisionTreeC45(categorical_features=[3, 4]).fit(Xtr, ytr)
    tree.save(tmp_path / "tree.pkl")
    loaded = DecisionTreeC45.load(tmp_path / "tree.pkl")
    np.testing.assert_array_equal(loaded.predict_proba(Xva), tree.predict_proba(Xva))
