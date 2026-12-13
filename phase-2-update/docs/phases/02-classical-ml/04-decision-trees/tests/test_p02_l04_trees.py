import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from decision_tree import (  # noqa: E402
    DecisionTreeClassifier,
    accuracy,
    best_split,
    depth_sweep,
    diagonal_demo,
    gini,
    gini_from_counts,
    instability_demo,
    load_cancer_data,
    load_iris_data,
    plot_overview,
    train_test_split,
)


def test_gini_values():
    assert gini([1, 1, 1, 1]) == 0.0
    assert gini([0, 0, 1, 1]) == pytest.approx(0.5)
    assert gini([0, 0, 0, 1]) == pytest.approx(0.375)
    assert gini([0, 1, 2]) == pytest.approx(2 / 3)
    assert gini_from_counts([0, 0]) == 0.0           # an empty group is pure by convention


def test_best_split_finds_the_obvious_cut():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y_idx = np.array([0, 0, 0, 1, 1, 1])
    f, thr, gain = best_split(X, y_idx, 2)
    assert f == 0 and thr == pytest.approx(6.5) and gain == pytest.approx(0.5)


def test_best_split_picks_the_informative_feature():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(60, 1))
    signal = np.concatenate([np.zeros(30), np.ones(30)]).reshape(-1, 1) + rng.normal(0, 0.05, (60, 1))
    X, y_idx = np.hstack([noise, signal]), np.array([0] * 30 + [1] * 30)
    assert best_split(X, y_idx, 2)[0] == 1


def test_no_split_on_a_constant_feature_and_min_leaf_is_respected():
    assert best_split(np.ones((6, 1)), np.array([0, 1, 0, 1, 0, 1]), 2) is None
    X, y_idx = np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([0, 1, 1, 1])
    assert best_split(X, y_idx, 2, min_samples_leaf=1)[1] == pytest.approx(1.5)   # isolates the odd one out
    assert best_split(X, y_idx, 2, min_samples_leaf=2)[1] == pytest.approx(2.5)   # no longer allowed


def test_nearly_equal_neighbours_do_not_break_the_threshold():
    a = 1.0
    b = np.nextafter(a, 2.0)
    t = DecisionTreeClassifier().fit(np.array([[a], [b]]), [0, 1])
    assert list(t.predict(np.array([[a], [b]]))) == [0, 1]


def test_max_depth_is_respected_and_zero_gives_a_single_leaf():
    X, y, *_ = load_iris_data()
    for d in (1, 2, 3):
        assert DecisionTreeClassifier(max_depth=d).fit(X, y).depth_ <= d
    stump0 = DecisionTreeClassifier(max_depth=0).fit(X, y)
    assert stump0.n_leaves_ == 1 and stump0.depth_ == 0


def test_a_full_tree_memorises_the_training_data():
    X, y, *_ = load_iris_data()
    t = DecisionTreeClassifier().fit(X, y)
    assert accuracy(y, t.predict(X)) >= 0.99


def test_predict_proba_rows_sum_to_one_and_agree_with_predict():
    X, y, *_ = load_iris_data()
    t = DecisionTreeClassifier(max_depth=2).fit(X, y)
    p = t.predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.array_equal(t.classes_[p.argmax(axis=1)], t.predict(X))


def test_string_labels_work():
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    t = DecisionTreeClassifier().fit(X, ["cat", "cat", "dog", "dog"])
    assert list(t.predict(np.array([[0.5], [10.5]]))) == ["cat", "dog"]


def test_feature_importances_sum_to_one_and_petals_dominate_on_iris():
    X, y, names, _ = load_iris_data()
    imp = DecisionTreeClassifier(max_depth=3).fit(X, y, names).feature_importances_
    assert imp.sum() == pytest.approx(1.0)
    assert imp[2] + imp[3] > 0.9


def test_export_text_mentions_features_and_classes():
    X, y, names, classes = load_iris_data()
    text = DecisionTreeClassifier(max_depth=2).fit(X, y, names).export_text(classes)
    assert "petal" in text and "setosa" in text and "<=" in text


def test_matches_scikit_learn_on_iris():
    sk = pytest.importorskip("sklearn.tree")
    X, y, *_ = load_iris_data()
    ours = DecisionTreeClassifier(max_depth=3).fit(X, y)
    ref = sk.DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    # the best first cut: compare the impurity decrease (ties between features can pick different ones)
    t = ref.tree_
    l, r = t.children_left[0], t.children_right[0]
    ref_gain = t.impurity[0] - (t.n_node_samples[l] * t.impurity[l] + t.n_node_samples[r] * t.impurity[r]) / t.n_node_samples[0]
    assert ours.root_.gain == pytest.approx(ref_gain)
    assert abs(accuracy(y, ours.predict(X)) - accuracy(y, ref.predict(X))) <= 0.02


def test_deeper_trees_fit_the_training_set_better_but_generalise_worse():
    rows = {r[0]: r for r in depth_sweep()}
    assert rows[None][1] == 1.0
    assert rows[None][1] - rows[None][2] > rows[2][1] - rows[2][2]        # bigger generalisation gap
    assert rows[None][3] > rows[2][3]
    assert max(r[2] for r in rows.values()) > rows[None][2]               # some shallower tree does better on new data


def test_small_changes_to_the_data_change_the_tree():
    rows = instability_demo()
    assert len({round(r[1], 3) for r in rows}) > 1 or len({r[2] for r in rows}) > 1
    assert max(r[3] for r in rows[1:]) > 0


def test_a_diagonal_boundary_needs_many_axis_aligned_cuts():
    rows = {d: (acc, leaves) for d, acc, leaves in diagonal_demo()}
    assert rows[1][0] < 0.85 < rows[12][0]
    assert rows[12][1] > 20


def test_cancer_data_shapes_and_split():
    X, y, names = load_cancer_data()
    assert X.shape == (569, 30) and len(names) == 30
    a, b, c, d = train_test_split(X, y, 0.25, 0)
    assert len(b) == 142 and len(a) == 427


def test_plot_is_written(tmp_path):
    assert plot_overview(tmp_path / "o.png").stat().st_size > 1000
