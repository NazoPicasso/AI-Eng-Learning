import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from bias_variance import (  # noqa: E402
    NOISE,
    bias_variance,
    design_matrix,
    fit_polynomial,
    learning_curve,
    make_data,
    make_test_data,
    mse,
    plot_overview,
    predict_polynomial,
    ridge_sweep,
    train_test_errors,
    true_function,
    tune_alpha_with_cv,
    tuned_vs_untuned,
)


def test_design_matrix_shape_and_degree_zero():
    assert design_matrix([0.0, 0.5, 1.0], 3).shape == (3, 4)
    x, y = np.linspace(0, 1, 10), np.arange(10.0)
    assert predict_polynomial(fit_polynomial(x, y, 0), [0.3])[0] == pytest.approx(y.mean())


def test_an_exact_polynomial_is_recovered_without_noise():
    x = np.linspace(0, 1, 30)
    y = 1 + 2 * (2 * x - 1) - 3 * (2 * x - 1) ** 3
    assert np.allclose(predict_polynomial(fit_polynomial(x, y, 3), x), y)


def test_data_generation_is_reproducible_evenly_spaced_and_has_the_right_noise():
    x, y = make_data(5000, NOISE, np.random.default_rng(0))
    x2, y2 = make_data(5000, NOISE, np.random.default_rng(0))
    assert np.array_equal(y, y2) and np.allclose(x, np.linspace(0, 1, 5000))
    assert np.std(y - true_function(x)) == pytest.approx(NOISE, rel=0.05)
    xt, yt = make_test_data(np.random.default_rng(1), NOISE)
    assert len(xt) == 1000 and not np.array_equal(yt[:5], y[:5])


def test_training_error_never_increases_with_degree_on_the_same_data():
    x, y = make_data(25, NOISE, np.random.default_rng(1))
    errs = [mse(y, predict_polynomial(fit_polynomial(x, y, d), x)) for d in range(0, 15)]
    assert all(b <= a + 1e-9 for a, b in zip(errs, errs[1:]))


def test_a_too_flexible_model_is_near_perfect_on_training_data_and_much_worse_on_new_data():
    n, train, test = learning_curve(15, [20], n_trials=60)[0]
    assert train < 0.05 and test > 10 * train and test > 4 * NOISE ** 2


def test_test_error_is_u_shaped_in_complexity_and_never_beats_the_noise_floor():
    rows = {d: te for d, _, te in train_test_errors((1, 4, 15), n_trials=60)}
    assert rows[4] < rows[1] and rows[4] < rows[15]
    assert rows[4] > NOISE ** 2 * 0.95


def test_bias_squared_collapses_and_variance_rises_with_complexity():
    p = {d: bias_variance(d, n_trials=200) for d in (1, 4, 15)}
    assert p[1]["bias2"] > 10 * p[4]["bias2"]           # a straight line misses the curve systematically
    assert p[15]["bias2"] < 0.02                         # (the estimate is inflated slightly by variance / trials)
    assert p[1]["variance"] < p[4]["variance"] < p[15]["variance"]


def test_bias_squared_moves_in_pairs_because_the_target_is_antisymmetric():
    # sin(2 pi x) is odd about x = 0.5, so adding an EVEN power cannot reduce the systematic error
    b = {d: bias_variance(d, n_trials=100)["bias2"] for d in range(1, 7)}
    assert b[1] == pytest.approx(b[2], rel=0.02)
    assert b[3] == pytest.approx(b[4], rel=0.02)
    assert b[5] == pytest.approx(b[6], abs=1e-4)
    assert b[1] > 10 * b[3] > 100 * b[5]


def test_the_decomposition_adds_up_to_the_measured_test_error():
    for d in (1, 4, 9):
        p = bias_variance(d, n_trials=400)
        assert p["sum"] == pytest.approx(p["empirical_test_mse"], rel=0.12)


def test_more_data_reduces_the_error_of_a_flexible_model():
    rows = learning_curve(15, [20, 40, 100, 1000], n_trials=40)
    tests = [r[2] for r in rows]
    assert tests == sorted(tests, reverse=True)
    assert tests[-1] < 1.2 * NOISE ** 2


def test_regularization_tames_a_flexible_model():
    rows = {a: te for a, _, te in ridge_sweep(alphas=(0.0, 1e-2, 1.0))}
    assert rows[1e-2] < rows[0.0] / 3


def test_a_huge_penalty_underfits_again():
    rows = {a: te for a, _, te in ridge_sweep(alphas=(1e-2, 1e6), n_trials=40)}
    assert rows[1e6] > rows[1e-2]


def test_cross_validation_picks_a_sensible_alpha_and_beats_no_penalty():
    x, y = make_data(20, NOISE, np.random.default_rng(5))
    assert tune_alpha_with_cv(x, y, 15, (1e-6, 1e-2, 1.0, 1e6)) in (1e-6, 1e-2, 1.0, 1e6)
    plain, tuned, chosen = tuned_vs_untuned(n_trials=25)
    assert tuned < plain / 2
    assert len(chosen) == 25


def test_ridge_does_not_penalise_the_constant_term():
    x = np.linspace(0, 1, 20)
    y = np.full(20, 5.0)
    c = fit_polynomial(x, y, 3, alpha=1e6)
    assert c[0] == pytest.approx(5.0, abs=1e-3)       # a heavily penalised model still predicts the mean


def test_plot_is_written(tmp_path):
    assert plot_overview(tmp_path / "o.png").stat().st_size > 1000
