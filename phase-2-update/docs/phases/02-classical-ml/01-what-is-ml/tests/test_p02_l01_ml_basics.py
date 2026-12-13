import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from ml_basics import (  # noqa: E402
    LineModel,
    MeanBaseline,
    Memorizer,
    RuleModel,
    compare_models,
    load_study_hours_scores,
    mae,
    mse,
    plot_overview,
    r2_score,
    error_over_seeds,
    train_test_split,
)



def test_split_sizes_and_no_overlap():
    x, y = np.arange(100.0), np.arange(100.0) * 2
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, 0.25, seed=0)
    assert len(x_te) == 25 and len(x_tr) == 75
    assert set(x_tr).isdisjoint(set(x_te))
    assert np.allclose(y_tr, 2 * x_tr) and np.allclose(y_te, 2 * x_te)   # pairs stay together


def test_split_is_reproducible_and_seed_dependent():
    x, y = np.arange(50.0), np.arange(50.0)
    a = train_test_split(x, y, 0.2, seed=1)[1]
    assert np.array_equal(a, train_test_split(x, y, 0.2, seed=1)[1])
    assert not np.array_equal(a, train_test_split(x, y, 0.2, seed=2)[1])


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_bad_fractions(frac):
    with pytest.raises(ValueError):
        train_test_split([1, 2, 3], [1, 2, 3], frac)


def test_metrics():
    y, p = [1.0, 2.0, 3.0], [1.0, 2.0, 5.0]
    assert mse(y, p) == pytest.approx(4 / 3)
    assert mae(y, p) == pytest.approx(2 / 3)
    assert r2_score(y, y) == 1.0
    assert r2_score(y, [2.0, 2.0, 2.0]) == pytest.approx(0.0)     # predicting the mean scores 0
    assert r2_score(y, [3.0, 2.0, 1.0]) < 0                        # worse than the mean
    with pytest.raises(ValueError):
        r2_score([5, 5, 5], [5, 5, 5])


def test_mean_baseline_predicts_the_training_mean():
    m = MeanBaseline().fit([1, 2, 3], [10.0, 20.0, 60.0])
    assert np.allclose(m.predict([100, 200]), [30.0, 30.0])


def test_line_model_recovers_an_exact_line():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    m = LineModel().fit(x, 3 * x + 2)
    assert m.slope_ == pytest.approx(3.0) and m.intercept_ == pytest.approx(2.0)


def test_memorizer_copies_the_nearest_training_answer():
    m = Memorizer().fit([1.0, 5.0, 9.0], [10.0, 50.0, 90.0])
    assert np.allclose(m.predict([1.4, 4.0, 8.0]), [10.0, 50.0, 90.0])
    assert m.predict([3.0])[0] == pytest.approx(30.0)              # a tie averages the two answers


def test_rule_model_needs_no_training():
    assert np.allclose(RuleModel().fit([], []).predict([0, 5]), [50.0, 70.0])


def test_learning_beats_the_baseline_on_unseen_data():
    r = compare_models(0)
    assert r["mean baseline"]["test_r2"] < 0.2
    assert r["learned line"]["test_r2"] > 0.5
    assert r["learned line"]["test_mse"] < r["mean baseline"]["test_mse"] / 2


def test_memorizer_looks_great_on_training_data_but_is_worse_on_new_data():
    r = compare_models(0)
    mem, line = r["memorizer (1-NN)"], r["learned line"]
    # Not exactly zero: students with the same study hours but different scores cannot all be copied.
    assert mem["train_mse"] < line["train_mse"] / 2     # clearly better on what it has seen
    assert mem["test_mse"] > line["test_mse"]           # but worse on what it has not


def test_the_gap_between_train_and_test_error_shows_up_across_seeds():
    gaps = []
    for seed in range(10):
        r = compare_models(seed)["memorizer (1-NN)"]
        gaps.append(r["test_mse"] - r["train_mse"])
    assert np.mean(gaps) > 5 and all(g > 0 for g in gaps)


def test_a_single_split_is_noisy():
    errs = error_over_seeds(20)
    assert errs.max() > 1.5 * errs.min()


def test_dataset_loads():
    x, y = load_study_hours_scores()
    assert len(x) == len(y) == 78


def test_plot_is_written(tmp_path):
    assert plot_overview(tmp_path / "o.png").stat().st_size > 1000


def test_metrics_and_models_agree_with_scikit_learn():
    sk_metrics = pytest.importorskip("sklearn.metrics")
    sk_neighbors = pytest.importorskip("sklearn.neighbors")
    x, y = load_study_hours_scores()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, 0.25, seed=0)
    pred = LineModel().fit(x_tr, y_tr).predict(x_te)
    assert mse(y_te, pred) == pytest.approx(sk_metrics.mean_squared_error(y_te, pred))
    assert mae(y_te, pred) == pytest.approx(sk_metrics.mean_absolute_error(y_te, pred))
    assert r2_score(y_te, pred) == pytest.approx(sk_metrics.r2_score(y_te, pred))
    # 1-nearest-neighbour agrees wherever no two training points are equally close (ties are averaged here)
    ref = sk_neighbors.KNeighborsRegressor(n_neighbors=1).fit(x_tr.reshape(-1, 1), y_tr)
    ours = Memorizer().fit(x_tr, y_tr).predict(x_te)
    untied = [i for i, v in enumerate(x_te) if np.sum(np.abs(x_tr - v) == np.abs(x_tr - v).min()) == 1]
    assert len(untied) > 5
    assert np.allclose(ours[untied], ref.predict(x_te.reshape(-1, 1))[untied])
