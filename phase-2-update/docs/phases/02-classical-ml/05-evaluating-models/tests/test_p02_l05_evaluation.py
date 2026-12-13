import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from metrics_cv import (  # noqa: E402
    MajorityClassifier,
    NearestCentroid,
    SelectThenCentroid,
    StandardizedCentroid,
    accuracy,
    auc,
    confusion_counts,
    cross_val_scores,
    f1_score,
    imbalanced_demo,
    kfold_indices,
    leakage_demo,
    load_cancer_malignant,
    plot_overview,
    precision,
    recall,
    roc_auc_score,
    roc_curve,
    select_top_k,
    single_split_vs_cv,
    specificity,
    stratified_kfold_indices,
    threshold_sweep,
)

Y_TRUE = [1, 1, 0, 0, 1, 0]
Y_PRED = [1, 0, 0, 1, 1, 0]


def test_confusion_counts():
    assert confusion_counts(Y_TRUE, Y_PRED) == {"tp": 2, "fp": 1, "tn": 2, "fn": 1}
    assert confusion_counts(Y_TRUE, Y_PRED, positive=0) == {"tp": 2, "fp": 1, "tn": 2, "fn": 1}


def test_metrics_values():
    assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)
    assert precision(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)
    assert recall(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)
    assert specificity(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)
    assert f1_score(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)


def test_metrics_with_nothing_to_divide_by_return_zero():
    assert precision([1, 0, 1], [0, 0, 0]) == 0.0        # never predicted positive
    assert recall([0, 0, 0], [1, 0, 1]) == 0.0           # no real positives
    assert f1_score([1, 0], [0, 0]) == 0.0


def test_f1_is_low_when_either_precision_or_recall_is_low():
    y = [1] * 10 + [0] * 90
    flag_everything = [1] * 100                          # recall 1.0, precision 0.1
    assert recall(y, flag_everything) == 1.0 and precision(y, flag_everything) == pytest.approx(0.1)
    assert f1_score(y, flag_everything) == pytest.approx(2 * 0.1 / 1.1)
    assert f1_score(y, flag_everything) < 0.2


def test_roc_auc_special_cases():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert roc_auc_score(y, [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc_score(y, [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]) == pytest.approx(0.0)
    assert roc_auc_score(y, [0.5] * 6) == pytest.approx(0.5)            # all tied: no information
    with pytest.raises(ValueError):
        roc_auc_score([1, 1, 1], [0.1, 0.2, 0.3])


def test_roc_curve_starts_at_origin_ends_at_one_one_and_never_decreases():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.normal(size=200)
    fpr, tpr = roc_curve(y, s)
    assert (fpr[0], tpr[0]) == (0.0, 0.0) and (fpr[-1], tpr[-1]) == (1.0, 1.0)
    assert np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0)


def test_auc_of_random_scores_is_about_one_half():
    rng = np.random.default_rng(1)
    assert roc_auc_score(rng.integers(0, 2, 5000), rng.normal(size=5000)) == pytest.approx(0.5, abs=0.03)


def test_auc_matches_scikit_learn_including_ties():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(size=300) + y, 1)           # rounding creates many tied scores
    assert roc_auc_score(y, s) == pytest.approx(sk.roc_auc_score(y, s))


def test_kfold_tests_every_example_exactly_once():
    folds = kfold_indices(103, k=5, seed=0)
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested) == list(range(103))
    assert max(len(te) for _, te in folds) - min(len(te) for _, te in folds) <= 1
    for tr, te in folds:
        assert set(tr).isdisjoint(set(te)) and len(tr) + len(te) == 103


def test_kfold_is_reproducible_and_validates_k():
    a = kfold_indices(50, 5, seed=3)[0][1]
    assert np.array_equal(a, kfold_indices(50, 5, seed=3)[0][1])
    with pytest.raises(ValueError):
        kfold_indices(10, k=1)
    with pytest.raises(ValueError):
        kfold_indices(3, k=5)


def test_stratified_folds_keep_class_proportions():
    y = np.array([0] * 90 + [1] * 10)
    for _, te in stratified_kfold_indices(y, k=5, seed=0):
        assert y[te].sum() == 2 and len(te) == 20
    tested = np.concatenate([te for _, te in stratified_kfold_indices(y, 5)])
    assert sorted(tested) == list(range(100))


def test_cross_validation_beats_the_majority_baseline():
    X, y = load_cancer_malignant()
    base = np.mean(cross_val_scores(MajorityClassifier, X, y))
    model = np.mean(cross_val_scores(StandardizedCentroid, X, y))
    assert base == pytest.approx(1 - y.mean(), abs=0.02)         # about 0.63
    assert model > 0.88 and model > base + 0.2


def test_cross_val_scores_gives_k_numbers_and_is_deterministic():
    X, y = load_cancer_malignant()
    a = cross_val_scores(StandardizedCentroid, X, y, k=4, seed=7)
    assert len(a) == 4 and a == cross_val_scores(StandardizedCentroid, X, y, k=4, seed=7)


def test_accuracy_paradox():
    r = imbalanced_demo()
    lazy, skilled = r["always says no"], r["flags 80% of cases, 4% false alarms"]
    assert lazy["accuracy"] > 0.97 and lazy["recall"] == 0.0 and lazy["f1"] == 0.0
    assert skilled["accuracy"] < lazy["accuracy"]                 # the useful model has LOWER accuracy
    assert skilled["recall"] > 0.5


def test_lowering_the_threshold_catches_more_positives():
    rows = threshold_sweep()                                      # thresholds ascending
    recalls = [r[2] for r in rows]
    flagged = [r[3] for r in rows]
    assert recalls == sorted(recalls, reverse=True)               # recall falls as threshold rises
    assert flagged == sorted(flagged, reverse=True)
    assert recalls[0] >= 0.99 and recalls[-1] < 0.8


def test_a_single_split_is_noisy_and_cv_reports_the_spread():
    singles, cv = single_split_vs_cv()
    assert singles.max() - singles.min() > 0.03
    assert len(cv) == 5 and 0.85 < cv.mean() < 1.0


def test_selecting_features_before_cross_validation_invents_skill():
    leaky, honest = leakage_demo()
    assert leaky > 0.75                       # looks like a good model...
    assert 0.35 < honest < 0.65               # ...but the honest estimate is chance
    assert leaky - honest > 0.2


def test_select_top_k_finds_the_informative_feature():
    rng = np.random.default_rng(0)
    y = np.arange(100) % 2
    X = rng.normal(size=(100, 20))
    X[:, 7] += 3 * y
    assert select_top_k(X, y, 1)[0] == 7


def test_models_basic_behaviour():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
    y = np.array([0, 0, 1, 1])
    assert list(NearestCentroid().fit(X, y).predict([[1.0, 1.0], [9.0, 9.0]])) == [0, 1]
    assert list(SelectThenCentroid(k=1).fit(X, y).predict([[1.0, 1.0], [9.0, 9.0]])) == [0, 1]
    assert list(MajorityClassifier().fit(X, [0, 1, 1, 1]).predict(X)) == [1, 1, 1, 1]


def test_standardizer_uses_only_training_statistics():
    X = np.array([[0.0], [2.0], [4.0], [6.0]])
    m = StandardizedCentroid().fit(X, [0, 0, 1, 1])
    assert m.mu_[0] == 3.0                                         # the training mean, nothing else


def test_plot_is_written(tmp_path):
    assert plot_overview(tmp_path / "o.png").stat().st_size > 1000
