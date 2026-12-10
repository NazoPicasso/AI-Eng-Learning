import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from vector_ops import (  # noqa: E402
    CORPUS,
    angle_degrees,
    bag_of_words,
    cosine_similarity,
    dot,
    euclidean_distance,
    normalize,
    norm,
    plot_dimension_effect,
    plot_vectors,
    predict,
    project,
    random_pair_stats,
    rank,
)


def test_dot_and_length_mismatch():
    assert dot([1, 2, 3], [4, 5, 6]) == 32
    with pytest.raises(ValueError, match="length mismatch"):
        dot([1, 2], [1, 2, 3])


def test_norm_345_and_normalize():
    assert norm([3, 4]) == 5
    assert norm(normalize([3, 4])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        normalize([0, 0])


def test_cosine_special_cases():
    assert cosine_similarity([1, 2], [2, 4]) == pytest.approx(1.0)    # same direction
    assert cosine_similarity([1, 0], [0, 5]) == pytest.approx(0.0)    # perpendicular
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)  # opposite


def test_cosine_ignores_length_but_dot_does_not():
    a, b = [1.0, 2.0], [3.0, 1.0]
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity([10 * x for x in a], b))
    assert dot([10 * x for x in a], b) == pytest.approx(10 * dot(a, b))


def test_zero_vector_is_rejected():
    with pytest.raises(ValueError, match="zero vector"):
        cosine_similarity([0, 0], [1, 2])


def test_matches_numpy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=6), rng.normal(size=6)
    assert dot(a, b) == pytest.approx(float(np.dot(a, b)))
    assert norm(a) == pytest.approx(float(np.linalg.norm(a)))
    assert euclidean_distance(a, b) == pytest.approx(float(np.linalg.norm(a - b)))
    cos_np = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cosine_similarity(a, b) == pytest.approx(cos_np)


def test_projection_leaves_a_perpendicular_remainder():
    a, b = [4.0, 1.0], [2.0, 3.0]
    p = project(a, b)
    remainder = [x - y for x, y in zip(a, p)]
    assert dot(remainder, b) == pytest.approx(0.0, abs=1e-12)
    assert cosine_similarity(p, b) == pytest.approx(1.0)


def test_angle_is_90_degrees_for_perpendicular_vectors():
    assert angle_degrees([1, 0], [0, 3]) == pytest.approx(90.0)
    # Parallel vectors: cosine can round to 0.9999999999999998 or 1.0000000000000002.
    # The clamp prevents a math domain error, and acos is touchy near 1, so allow a loose tolerance.
    assert angle_degrees([1, 1], [2, 2]) == pytest.approx(0.0, abs=1e-3)


def test_linear_model_is_a_dot_product_plus_bias():
    assert predict([2, 0.5], [3, 4], 1) == 9.0


def test_bag_of_words():
    assert bag_of_words("Bank bank cat") == [2, 0, 0, 1, 0, 0, 0, 0]


def test_dot_and_cosine_rank_documents_differently():
    by_dot = rank("bank loan", CORPUS, "dot")[0][1]
    by_cos = rank("bank loan", CORPUS, "cosine")[0][1]
    assert by_dot == CORPUS[1]  # the long, repetitive document wins on raw dot product
    assert by_cos == CORPUS[0]  # the exact match wins on cosine
    assert by_dot != by_cos


def test_high_dimensional_vectors_are_nearly_perpendicular():
    low, high = random_pair_stats(2), random_pair_stats(1000)
    assert high["cos_std"] < low["cos_std"] / 5
    assert high["cos_std"] == pytest.approx(1 / math.sqrt(1000), rel=0.15)
    assert abs(high["cos_mean"]) < 0.01


def test_distances_concentrate_in_high_dimensions():
    assert random_pair_stats(1000)["dist_min_over_max"] > random_pair_stats(2)["dist_min_over_max"]
    assert random_pair_stats(1000)["dist_min_over_max"] > 0.8


def test_plots_are_written(tmp_path):
    assert plot_vectors(tmp_path / "a.png").stat().st_size > 1000
    assert plot_dimension_effect(tmp_path / "b.png").stat().st_size > 1000
