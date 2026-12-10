import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from probability_basics import (  # noqa: E402
    bayes_posterior,
    bernoulli_log_likelihood,
    box_muller,
    fraction_within,
    mle_grid,
    naive_likelihood,
    normal_pdf,
    plot_overview,
    running_mean,
    sample_means,
    simulate_coin,
    simulate_screening,
)


def test_same_seed_gives_same_flips_and_different_seed_does_not():
    a = simulate_coin(0.5, 50, np.random.default_rng(0))
    b = simulate_coin(0.5, 50, np.random.default_rng(0))
    c = simulate_coin(0.5, 50, np.random.default_rng(1))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_running_mean_and_law_of_large_numbers():
    assert np.allclose(running_mean([1, 0, 1, 1]), [1, 0.5, 2 / 3, 0.75])
    flips = simulate_coin(0.3, 100_000, np.random.default_rng(0))
    assert abs(flips.mean() - 0.3) < 0.01
    # few flips are noisy; many are not (a safe statement across seeds)
    errs_small = [abs(simulate_coin(0.3, 10, np.random.default_rng(s)).mean() - 0.3) for s in range(200)]
    errs_big = [abs(simulate_coin(0.3, 10_000, np.random.default_rng(s)).mean() - 0.3) for s in range(200)]
    assert np.mean(errs_big) < np.mean(errs_small) / 10


def test_bayes_with_a_99_percent_test_and_1_percent_prevalence_is_fifty_fifty():
    assert bayes_posterior(0.01, 0.99, 0.99) == pytest.approx(0.5)


def test_bayes_edge_cases():
    assert bayes_posterior(0.5, 1.0, 1.0) == pytest.approx(1.0)   # a perfect test
    assert bayes_posterior(0.3, 0.7, 0.3) == pytest.approx(0.3)   # a useless test learns nothing
    assert bayes_posterior(0.001, 0.99, 0.99) < 0.1


def test_simulation_agrees_with_bayes():
    assert simulate_screening(0.01, 0.99, 0.99, 400_000, seed=0) == pytest.approx(0.5, abs=0.02)


def test_normal_pdf_peak_and_symmetry():
    assert normal_pdf(0.0) == pytest.approx(1 / math.sqrt(2 * math.pi))
    assert normal_pdf(1.3) == pytest.approx(normal_pdf(-1.3))
    xs = np.linspace(-8, 8, 20001)
    y = normal_pdf(xs)
    area = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(xs)))  # trapezoid rule, works on any NumPy
    assert area == pytest.approx(1.0, abs=1e-6)


def test_box_muller_makes_standard_normal_samples():
    z = box_muller(200_000, np.random.default_rng(0))
    assert len(z) == 200_000
    assert z.mean() == pytest.approx(0.0, abs=0.01)
    assert z.std() == pytest.approx(1.0, abs=0.01)
    assert fraction_within(z, 1) == pytest.approx(0.6827, abs=0.01)
    assert fraction_within(z, 2) == pytest.approx(0.9545, abs=0.01)
    assert fraction_within(z, 3) == pytest.approx(0.9973, abs=0.005)


def test_box_muller_handles_odd_counts():
    assert len(box_muller(7, np.random.default_rng(0))) == 7


def test_central_limit_theorem_spread_shrinks_like_one_over_root_n():
    rng = np.random.default_rng(0)
    for n_terms in (4, 30, 100):
        means = sample_means(n_terms, 40_000, rng)
        assert means.mean() == pytest.approx(0.5, abs=0.005)
        assert means.std() == pytest.approx(math.sqrt(1 / 12 / n_terms), rel=0.03)


def test_mle_of_a_coin_is_the_sample_mean():
    data = simulate_coin(0.3, 200, np.random.default_rng(0))
    assert mle_grid(data) == pytest.approx(data.mean(), abs=0.002)


def test_log_likelihood_peaks_at_the_mle():
    data = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 0])  # 6 heads of 10
    assert bernoulli_log_likelihood(0.6, data) > bernoulli_log_likelihood(0.4, data)
    assert bernoulli_log_likelihood(0.6, data) > bernoulli_log_likelihood(0.8, data)


def test_plain_likelihood_underflows_but_log_likelihood_does_not():
    data = simulate_coin(0.3, 2000, np.random.default_rng(5))
    assert naive_likelihood(0.3, data) == 0.0
    ll = bernoulli_log_likelihood(0.3, data)
    assert math.isfinite(ll) and ll < -1000


def test_small_and_large_likelihoods_agree_when_no_underflow():
    data = np.array([1, 0, 1, 1, 0])
    assert math.log(naive_likelihood(0.6, data)) == pytest.approx(bernoulli_log_likelihood(0.6, data))


def test_plot_is_written(tmp_path):
    assert plot_overview(tmp_path / "p.png").stat().st_size > 1000
