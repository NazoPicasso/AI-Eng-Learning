import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from stats_toolkit import mean, std, standardize, variance, variance_naive  # noqa: E402


def test_mean_basic():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_empty_raises():
    with pytest.raises(ValueError):
        mean([])


def test_variance_population_and_sample():
    data = [2, 4, 4, 4, 5, 5, 7, 9]
    assert variance(data) == pytest.approx(4.0)
    assert variance(data, ddof=1) == pytest.approx(32 / 7)


def test_variance_ddof_too_large_raises():
    with pytest.raises(ValueError):
        variance([1.0], ddof=1)


def test_matches_numpy():
    np = pytest.importorskip("numpy")
    data = [3.1, 4.1, 5.9, 2.6, 5.3]
    assert variance(data) == pytest.approx(float(np.var(data)))
    assert std(data, ddof=1) == pytest.approx(float(np.std(data, ddof=1)))


def test_standardize_has_mean_zero_and_unit_std():
    z = standardize([150, 160, 165, 170, 185])
    assert mean(z) == pytest.approx(0.0, abs=1e-12)
    assert std(z) == pytest.approx(1.0)


def test_standardize_constant_raises():
    with pytest.raises(ValueError):
        standardize([5, 5, 5])


def test_two_pass_is_stable_with_large_offset():
    shifted = [1e9 + d for d in (4.0, 7.0, 13.0, 16.0)]
    assert variance(shifted) == pytest.approx(22.5)


def test_naive_variance_loses_precision():
    shifted = [1e9 + d for d in (4.0, 7.0, 13.0, 16.0)]
    assert not math.isclose(variance_naive(shifted), 22.5, rel_tol=1e-3)
