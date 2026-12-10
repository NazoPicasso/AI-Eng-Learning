import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from gradient_descent import (  # noqa: E402
    closed_form_fit,
    double_well,
    double_well_grad,
    fit_linear_gd,
    gradient_descent,
    load_study_data,
    mse_loss_and_grads,
    plot_paths,
    plot_scaling,
    safe_learning_rate,
    standardize,
    steps_to_converge,
    unstandardize_params,
    valley,
    valley_grad,
)


def test_path_shape_and_start():
    path = gradient_descent(valley_grad, [1.0, 2.0], 0.05, 10)
    assert path.shape == (11, 2)
    assert np.array_equal(path[0], [1.0, 2.0])


def test_a_good_learning_rate_converges_to_the_minimum():
    end = gradient_descent(valley_grad, [-3.5, 1.0], 0.09, 300)[-1]
    assert np.allclose(end, [0.0, 0.0], atol=1e-6)


def test_loss_decreases_every_step_for_a_small_learning_rate():
    path = gradient_descent(valley_grad, [-3.5, 1.0], 0.02, 40)
    losses = [valley(p) for p in path]
    assert all(b < a for a, b in zip(losses, losses[1:]))


def test_a_learning_rate_above_the_stability_limit_diverges():
    # curvature in y is 20, so the limit is lr < 2/20 = 0.1
    path = gradient_descent(valley_grad, [-3.5, 1.0], 0.11, 50)
    assert valley(path[-1]) > 1000 * valley(path[0])


def test_a_tiny_learning_rate_is_stable_but_slow():
    end = gradient_descent(valley_grad, [-3.5, 1.0], 0.01, 50)[-1]
    assert valley(end) < valley([-3.5, 1.0])
    assert abs(end[0]) > 1.0          # still far from 0 on the shallow axis


def test_different_starts_find_different_minima():
    right = gradient_descent(double_well_grad, [2.0], 0.01, 500)[-1][0]
    left = gradient_descent(double_well_grad, [-2.0], 0.01, 500)[-1][0]
    assert right == pytest.approx(1.13, abs=0.01)
    assert left == pytest.approx(-1.30, abs=0.01)
    assert double_well([left]) < double_well([right])   # only the left one is the global minimum


def test_mse_gradient_matches_numerical():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 2)), rng.normal(size=30)
    w, b = np.array([0.3, -0.2]), 0.1
    _, dw, db = mse_loss_and_grads(w, b, X, y)
    h = 1e-6
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        num = (mse_loss_and_grads(w + e, b, X, y)[0] - mse_loss_and_grads(w - e, b, X, y)[0]) / (2 * h)
        assert dw[i] == pytest.approx(num, abs=1e-6)
    num_b = (mse_loss_and_grads(w, b + h, X, y)[0] - mse_loss_and_grads(w, b - h, X, y)[0]) / (2 * h)
    assert db == pytest.approx(num_b, abs=1e-6)


def test_study_data_loads_without_missing_rows():
    X, y = load_study_data()
    assert X.shape == (78, 1) and y.shape == (78,)
    assert not np.isnan(X).any() and not np.isnan(y).any()


def test_gradient_descent_recovers_the_exact_least_squares_fit():
    X, y = load_study_data()
    w_cf, b_cf = closed_form_fit(X, y)
    Z, mu, sigma = standardize(X)
    w_z, b_z, losses = fit_linear_gd(Z, y, safe_learning_rate(Z), 500)
    w, b = unstandardize_params(w_z, b_z, mu, sigma)
    assert w[0] == pytest.approx(w_cf[0], abs=1e-3)
    assert b == pytest.approx(b_cf, abs=1e-2)
    assert losses[-1] <= losses[0]


def test_unstandardize_round_trip_gives_identical_predictions():
    X, _ = load_study_data()
    Z, mu, sigma = standardize(X)
    w_z, b_z = np.array([3.0]), 70.0
    w, b = unstandardize_params(w_z, b_z, mu, sigma)
    assert np.allclose(Z @ w_z + b_z, X @ w + b)


def test_raw_features_need_far_more_steps_than_standardized_ones():
    X, y = load_study_data()
    Z, _, _ = standardize(X)
    raw = steps_to_converge(X, y, safe_learning_rate(X))
    std = steps_to_converge(Z, y, safe_learning_rate(Z))
    assert raw is not None and std is not None
    assert raw > 10 * std


def test_a_huge_learning_rate_blows_up_on_real_data():
    X, y = load_study_data()
    Z, _, _ = standardize(X)
    _, _, losses = fit_linear_gd(Z, y, 1.2, 30)
    assert losses[-1] > 100 * losses[0]


def test_plots_are_written(tmp_path):
    assert plot_paths(tmp_path / "a.png").stat().st_size > 1000
    assert plot_scaling(tmp_path / "b.png", steps=300).stat().st_size > 1000
