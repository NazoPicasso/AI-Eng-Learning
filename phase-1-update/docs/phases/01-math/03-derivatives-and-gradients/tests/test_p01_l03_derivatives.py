import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from derivatives import (  # noqa: E402
    gradient_check,
    kink_derivatives,
    numerical_derivative,
    numerical_gradient,
    plot_step_size,
    plot_tangent,
    quadratic,
    quadratic_grad,
    sigmoid,
    sigmoid_derivative,
    step_size_errors,
)


@pytest.mark.parametrize("f, df, x", [
    (lambda x: x ** 2, lambda x: 2 * x, 3.0),
    (lambda x: x ** 3, lambda x: 3 * x ** 2, -2.0),
    (math.sin, math.cos, 0.7),
    (math.exp, math.exp, 1.2),
])
def test_central_difference_matches_known_derivatives(f, df, x):
    assert numerical_derivative(f, x) == pytest.approx(df(x), rel=1e-6)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        numerical_derivative(math.sin, 1.0, method="sideways")


def test_central_is_far_more_accurate_than_forward_at_moderate_h():
    hs, fwd, cen = step_size_errors(hs=[1e-3])
    assert cen[0] < fwd[0] / 100


def test_error_shrinks_then_grows_as_h_gets_smaller():
    hs, fwd, _ = step_size_errors(hs=[1e-1, 1e-5, 1e-14])
    assert fwd[1] < fwd[0]    # smaller h helps at first...
    assert fwd[2] > fwd[1]    # ...then rounding error takes over


def test_absurdly_small_h_gives_a_wrong_answer():
    # x + 1e-16 == x in floating point, so f(x+h) - f(x) is exactly 0
    _, fwd, _ = step_size_errors(hs=[1e-16])
    assert fwd[0] == pytest.approx(math.cos(1.0))  # the estimate is 0, so error = |cos(1)|


def test_gradient_of_quadratic():
    p = [1.0, 2.0]
    assert np.allclose(numerical_gradient(quadratic, p), quadratic_grad(p), atol=1e-6)
    assert np.allclose(quadratic_grad(p), [2.0, 12.0])


def test_gradient_points_uphill():
    p = np.array([1.0, 2.0])
    g = quadratic_grad(p)
    eps = 1e-3
    assert quadratic(p + eps * g) > quadratic(p) > quadratic(p - eps * g)


def test_gradient_check_accepts_right_gradient_and_rejects_wrong_one():
    p = [1.0, 2.0]
    assert gradient_check(quadratic, quadratic_grad, p) < 1e-6
    wrong = lambda q: np.array([2 * q[0], 3 * q[1]])  # noqa: E731
    assert gradient_check(quadratic, wrong, p) > 1e-2


def test_corner_has_no_consistent_derivative():
    fw, bw, ce = kink_derivatives()
    assert (fw, bw) == pytest.approx((1.0, -1.0))
    assert ce == pytest.approx(0.0)


def test_sigmoid_is_stable_and_correct():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any overflow warning becomes a failure
        assert sigmoid(-1000.0) == 0.0
        assert sigmoid(1000.0) == 1.0
    assert sigmoid(0.0) == 0.5
    assert np.allclose(sigmoid(np.array([-2.0, 0.0, 2.0])), 1 / (1 + np.exp(-np.array([-2.0, 0.0, 2.0]))))


def test_sigmoid_derivative_matches_numerical_and_never_exceeds_a_quarter():
    for z in (-3.0, -0.5, 0.0, 1.0, 4.0):
        assert sigmoid_derivative(z) == pytest.approx(numerical_derivative(sigmoid, z), rel=1e-5)
        assert sigmoid_derivative(z) <= 0.25 + 1e-12


def test_plots_are_written(tmp_path):
    assert plot_tangent(tmp_path / "a.png").stat().st_size > 1000
    assert plot_step_size(tmp_path / "b.png").stat().st_size > 1000
