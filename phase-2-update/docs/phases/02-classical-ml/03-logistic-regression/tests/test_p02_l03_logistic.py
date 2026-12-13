import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from logistic_regression import (  # noqa: E402
    LogisticRegression,
    accuracy,
    compare_with_sklearn,
    load_cancer,
    log_loss,
    loss_and_grads,
    make_blobs,
    plot_overview,
    scaling_experiment,
    separable_experiment,
    sigmoid,
    sklearn_logistic,
    standardize_fit,
    train_test_split,
)


def test_sigmoid_values_and_stability():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sigmoid(0.0) == 0.5
        assert sigmoid(-1000.0) == 0.0 and sigmoid(1000.0) == 1.0
    assert np.allclose(sigmoid([-2.0, 2.0]), 1 - sigmoid([2.0, -2.0]))     # symmetry


def test_log_loss_known_values_and_clipping():
    assert log_loss([1, 0], [0.5, 0.5]) == pytest.approx(np.log(2))
    assert log_loss([1], [1.0]) == pytest.approx(0.0, abs=1e-9)
    assert np.isfinite(log_loss([1], [0.0]))        # a confident wrong answer is huge but finite
    assert log_loss([1], [0.01]) > log_loss([1], [0.4])


@pytest.mark.parametrize("l2", [0.0, 0.3])
def test_gradient_matches_numerical_gradient(l2):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 3)), (rng.random(30) > 0.5).astype(float)
    w, b, h = np.array([0.3, -0.2, 0.5]), 0.1, 1e-6
    _, dw, db = loss_and_grads(w, b, X, y, l2)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        num = (loss_and_grads(w + e, b, X, y, l2)[0] - loss_and_grads(w - e, b, X, y, l2)[0]) / (2 * h)
        assert dw[i] == pytest.approx(num, abs=1e-6)
    num_b = (loss_and_grads(w, b + h, X, y, l2)[0] - loss_and_grads(w, b - h, X, y, l2)[0]) / (2 * h)
    assert db == pytest.approx(num_b, abs=1e-6)


def test_training_lowers_the_loss_and_separates_blobs():
    X, y = make_blobs(300, 3.0, 0)
    m = LogisticRegression(lr=0.5, steps=300).fit(X, y)
    assert m.loss_history_[-1] < m.loss_history_[0] and m.loss_history_[0] == pytest.approx(np.log(2))
    assert accuracy(y, m.predict(X)) > 0.9


def test_probabilities_are_valid_and_threshold_moves_the_decision():
    X, y = make_blobs(200, 2.0, 0)
    m = LogisticRegression(lr=0.5, steps=300).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (200,) and (p > 0).all() and (p < 1).all()
    assert m.predict(X, 0.2).sum() > m.predict(X, 0.5).sum() > m.predict(X, 0.8).sum()


def test_input_validation():
    with pytest.raises(ValueError, match="0 or 1"):
        LogisticRegression().fit(np.zeros((3, 2)), [0, 1, 2])
    with pytest.raises(ValueError):
        LogisticRegression().fit(np.zeros((3, 2)), [0, 1])
    with pytest.raises(ValueError):
        LogisticRegression(lr=0)


def test_matches_scikit_learn_when_the_penalty_is_equivalent():
    pytest.importorskip("sklearn.linear_model")
    c = compare_with_sklearn(steps=10000)
    assert c["max_coef_difference"] < 1e-3       # the same coefficients, not just similar predictions
    assert c["label_agreement"] == 1.0
    assert c["ours_accuracy"] > 0.93


def test_unscaled_features_train_much_worse():
    r = scaling_experiment(steps=500)
    assert r["raw"]["final_loss"] > 3 * r["standardized"]["final_loss"]
    assert r["standardized"]["test_accuracy"] > r["raw"]["test_accuracy"]


def test_on_separable_data_the_weights_keep_growing_without_a_penalty_and_settle_with_one():
    rows = separable_experiment((100, 1000, 10000))
    plain = [r[1] for r in rows]
    losses = [r[2] for r in rows]
    penalised = [r[3] for r in rows]
    assert plain[1] - plain[0] > 3 and plain[2] - plain[1] > 3     # ~ +2*ln(10) per tenfold more steps
    assert losses[0] > losses[1] > losses[2] > 0                    # loss shrinks but never reaches 0
    assert max(penalised) - min(penalised) < 1e-3                   # the penalised weight has settled
    assert all(r[4] == 1.0 for r in rows)                           # accuracy was perfect all along


def test_l2_shrinks_weights():
    X, y = make_blobs(200, 2.0, 0)
    a = LogisticRegression(lr=0.5, steps=500).fit(X, y)
    b = LogisticRegression(lr=0.5, steps=500, l2=1.0).fit(X, y)
    assert np.linalg.norm(b.coef_) < np.linalg.norm(a.coef_)


def test_plot_is_written(tmp_path):
    assert plot_overview(tmp_path / "o.png").stat().st_size > 1000


def test_the_scikit_learn_helper_uses_a_spelling_the_installed_version_accepts_without_warnings():
    pytest.importorskip("sklearn")
    X, y = load_cancer()
    mu, sigma = standardize_fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)   # the "'C' was deprecated" notice would fail this test
        weak = sklearn_logistic(1e6, max_iter=5000).fit((X - mu) / sigma, y)
        strong = sklearn_logistic(0.01, max_iter=5000).fit((X - mu) / sigma, y)
    assert np.linalg.norm(weak.coef_) > 10 * np.linalg.norm(strong.coef_)       # smaller C = stronger penalty
