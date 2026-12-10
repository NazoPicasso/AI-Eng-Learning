import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from matrix_ops import (  # noqa: E402
    apply_to_points,
    condition_number,
    det2,
    inverse2,
    linear_layer,
    matmul,
    matmul_loops,
    order_matters,
    plot_transformations,
    rotation,
    scaling,
    sensitivity_demo,
    shear,
)


def test_loops_match_numpy_on_random_rectangular_matrices():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 5))
    assert np.allclose(matmul_loops(A.tolist(), B.tolist()), matmul(A, B))
    assert matmul(A, B).shape == (3, 5)


def test_shape_mismatch_message_names_the_shapes():
    with pytest.raises(ValueError, match=r"\(3, 2\) cannot multiply \(3, 2\)"):
        matmul_loops(np.ones((3, 2)).tolist(), np.ones((3, 2)).tolist())


def test_rotation_properties():
    R = rotation(30)
    assert np.allclose(R @ R.T, np.eye(2))           # orthogonal: preserves lengths
    assert det2(R) == pytest.approx(1.0)              # preserves area and orientation
    assert np.allclose(rotation(30) @ rotation(60), rotation(90))  # angles add


def test_rotation_moves_the_x_axis_to_the_y_axis():
    assert np.allclose(apply_to_points(rotation(90), [[1.0, 0.0]]), [[0.0, 1.0]])


def test_matrix_order_matters():
    first, second = order_matters()
    assert first != second
    A, B = rotation(90), scaling(2, 1)
    assert not np.allclose(A @ B, B @ A)


def test_determinant_is_area_scaling():
    assert det2(scaling(2, 3)) == pytest.approx(6.0)
    assert det2(shear(5)) == pytest.approx(1.0)          # shear changes shape, not area
    assert det2([[1, 2], [2, 4]]) == 0.0


def test_inverse_undoes_the_transformation():
    M = rotation(40) @ scaling(2, 3)
    assert np.allclose(inverse2(M) @ M, np.eye(2))
    assert np.allclose(inverse2(M), np.linalg.inv(M))


def test_singular_matrix_has_no_inverse():
    with pytest.raises(ValueError, match="singular"):
        inverse2([[1, 2], [2, 4]])
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_singular_matrix_collapses_the_plane_onto_a_line():
    pts = np.random.default_rng(1).normal(size=(20, 2))
    out = apply_to_points([[1.0, 2.0], [2.0, 4.0]], pts)
    # every output satisfies y = 2x: a line
    assert np.allclose(out[:, 1], 2 * out[:, 0])


def test_linear_layer_values_and_shape():
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    W = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    out = linear_layer(X, W, [0.5, -0.5])
    assert out.shape == (2, 2)
    assert np.allclose(out, [[4.5, 4.5], [10.5, 10.5]])


def test_linear_layer_rejects_bad_shapes():
    with pytest.raises(ValueError, match="3 features but W expects 4"):
        linear_layer(np.ones((2, 3)), np.ones((4, 2)), np.zeros(2))
    with pytest.raises(ValueError, match="b must have shape"):
        linear_layer(np.ones((2, 3)), np.ones((3, 2)), np.zeros(3))


def test_nearly_singular_systems_are_wildly_sensitive():
    near = [[1.0, 2.0], [2.0, 4.0000001]]
    assert condition_number(near) > 1e7
    x1, x2 = sensitivity_demo()
    assert np.allclose(x1, [1.0, 1.0], atol=1e-3)
    assert np.allclose(x2, [-1.0, 2.0], atol=1e-3)  # b moved by 1e-7, x moved by ~2


def test_plot_is_written(tmp_path):
    assert plot_transformations(tmp_path / "t.png").stat().st_size > 1000
