import numpy as np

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
