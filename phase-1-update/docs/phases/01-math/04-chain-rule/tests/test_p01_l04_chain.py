import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from chain_rule import (  # noqa: E402
    EXP,
    SIGMOID,
    SIN,
    SQUARE,
    Chain,
    linear_mse_grads_buggy,
    linear_mse_loss_and_grads,
    logistic_loss_and_grads,
    numeric_derivative,
    sigmoid_chain_gradient,
    sigmoid_vec,
    vanishing_table,
    x_times_x_derivative,
)


@pytest.mark.parametrize("x", [-1.2, -0.3, 0.0, 0.8, 1.1])
def test_chain_gradient_matches_numerical_derivative(x):
    chain = Chain([SQUARE, EXP, SIN])  # sin(exp(x^2))
    assert chain.gradient(x) == pytest.approx(numeric_derivative(lambda t: chain.forward(t)[0], x), rel=1e-4, abs=1e-6)


def test_forward_values_are_kept():
    y, values = Chain([SQUARE, EXP, SIN]).forward(0.8)
    assert values[0] == 0.8
    assert values[1] == pytest.approx(0.64)
    assert values[2] == pytest.approx(math.exp(0.64))
    assert y == pytest.approx(math.sin(math.exp(0.64)))


def test_backward_multiplies_the_local_derivatives():
    chain = Chain([SQUARE, EXP, SIN])
    _, values = chain.forward(0.8)
    grad, local = chain.backward(values)
    assert local[0] == pytest.approx(2 * 0.8)
    assert grad == pytest.approx(math.prod(local))


def test_sum_over_paths():
    correct, forgot = x_times_x_derivative(3.0)
    assert correct == 6.0 and forgot == 3.0


def test_gradients_vanish_through_deep_sigmoid_stacks():
    table = dict(vanishing_table())
    assert table[1] > table[5] > table[10] > table[20] > table[50] > 0
    assert table[20] < 1e-10
    # every sigmoid contributes a factor of at most 0.25
    assert abs(sigmoid_chain_gradient(10)) <= 0.25 ** 10


def _num_grad(loss_fn, w, b, h=1e-6):
    gw = np.zeros_like(w)
    for i in range(len(w)):
        e = np.zeros_like(w)
        e[i] = h
        gw[i] = (loss_fn(w + e, b) - loss_fn(w - e, b)) / (2 * h)
    gb = (loss_fn(w, b + h) - loss_fn(w, b - h)) / (2 * h)
    return gw, gb


@pytest.fixture()
def regression_data():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 3))
    return X, X @ np.array([1.0, -2.0, 0.5]) + 0.3 + rng.normal(0, 0.1, 40)


def test_linear_mse_gradients_match_numerical(regression_data):
    X, y = regression_data
    w, b = np.array([0.2, -0.1, 0.4]), 0.7
    _, dw, db = linear_mse_loss_and_grads(w, b, X, y)
    gw, gb = _num_grad(lambda w_, b_: linear_mse_loss_and_grads(w_, b_, X, y)[0], w, b)
    assert np.allclose(dw, gw, atol=1e-6) and db == pytest.approx(gb, abs=1e-6)


def test_buggy_gradient_is_off_by_exactly_a_factor_of_two(regression_data):
    X, y = regression_data
    w, b = np.array([0.2, -0.1, 0.4]), 0.7
    _, good, _ = linear_mse_loss_and_grads(w, b, X, y)
    _, bad, _ = linear_mse_grads_buggy(w, b, X, y)
    assert np.allclose(good, 2 * bad)
    gw, _ = _num_grad(lambda w_, b_: linear_mse_loss_and_grads(w_, b_, X, y)[0], w, b)
    assert not np.allclose(bad, gw, rtol=0.1)  # a gradient check would catch this


def test_logistic_gradients_match_numerical():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 2))
    y = (X[:, 0] + 0.5 * rng.normal(size=30) > 0).astype(float)
    w, b = np.array([0.3, -0.2]), 0.1
    _, dw, db = logistic_loss_and_grads(w, b, X, y)
    gw, gb = _num_grad(lambda w_, b_: logistic_loss_and_grads(w_, b_, X, y)[0], w, b)
    assert np.allclose(dw, gw, atol=1e-6) and db == pytest.approx(gb, abs=1e-6)


def test_logistic_gradient_is_prediction_minus_label():
    X, y = np.array([[1.0], [2.0]]), np.array([1.0, 0.0])
    w, b = np.array([0.5]), 0.0
    p = sigmoid_vec(X @ w + b)
    _, dw, db = logistic_loss_and_grads(w, b, X, y)
    assert db == pytest.approx(np.mean(p - y))
    assert dw[0] == pytest.approx(np.mean((p - y) * X[:, 0]))


def test_sigmoid_vec_is_stable():
    # Underflow to 0 is harmless (exp(-1000) is 0); OVERFLOW and invalid operations are the danger.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert np.allclose(sigmoid_vec([-1000.0, 0.0, 1000.0]), [0.0, 0.5, 1.0])
