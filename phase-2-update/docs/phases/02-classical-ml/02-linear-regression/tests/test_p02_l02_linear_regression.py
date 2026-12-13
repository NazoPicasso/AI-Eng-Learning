import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from linear_regression import (  # noqa: E402
    TRUE_RULE,
    LinearRegression,
    collinearity_demo,
    extrapolation_demo,
    load_features,
    outlier_demo,
    plot_fit,
    r2_score,
    standardize,
)


def test_exact_line_is_recovered():
    x = np.arange(10.0)
    m = LinearRegression().fit(x, 4 * x - 3)
    assert m.coef_[0] == pytest.approx(4.0) and m.intercept_ == pytest.approx(-3.0)
    assert m.score(x, 4 * x - 3) == pytest.approx(1.0)


def test_multiple_features_exact():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 7.0
    m = LinearRegression().fit(X, y)
    assert np.allclose(m.coef_, [1.0, -2.0, 0.5]) and m.intercept_ == pytest.approx(7.0)


def test_predict_shape_and_errors():
    m = LinearRegression().fit(np.random.default_rng(0).normal(size=(20, 2)), np.arange(20.0))
    assert m.predict(np.zeros((5, 2))).shape == (5,)
    with pytest.raises(ValueError, match="expected 2 features"):
        m.predict(np.zeros((5, 3)))
    with pytest.raises(RuntimeError):
        LinearRegression().predict([[1.0]])
    with pytest.raises(ValueError, match="rows"):
        LinearRegression().fit(np.zeros((4, 1)), np.zeros(3))
    with pytest.raises(ValueError):
        LinearRegression(method="magic")
    with pytest.raises(ValueError):
        LinearRegression(alpha=-1)


def test_gradient_descent_agrees_with_the_normal_equation_on_scaled_data():
    X, y, _ = load_features()
    Z, _, _ = standardize(X)
    a = LinearRegression("normal").fit(Z, y)
    b = LinearRegression("gd", lr=0.1, steps=2000).fit(Z, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-4) and a.intercept_ == pytest.approx(b.intercept_, abs=1e-4)
    assert b.loss_history_[-1] < b.loss_history_[0]


def test_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y, _ = load_features()
    ours = LinearRegression().fit(X, y)
    ref = sk.LinearRegression().fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_) and ours.intercept_ == pytest.approx(ref.intercept_)
    assert np.allclose(ours.predict(X), ref.predict(X))


def test_ridge_matches_scikit_learn_and_shrinks_coefficients():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y, _ = load_features()
    plain, ridge = LinearRegression().fit(X, y), LinearRegression(alpha=50.0).fit(X, y)
    ref = sk.Ridge(alpha=50.0).fit(X, y)
    assert np.allclose(ridge.coef_, ref.coef_) and ridge.intercept_ == pytest.approx(ref.intercept_)
    assert np.linalg.norm(ridge.coef_) < np.linalg.norm(plain.coef_)


def test_gradient_descent_ridge_matches_the_closed_form():
    X, y, _ = load_features()
    Z, _, _ = standardize(X)
    a = LinearRegression("normal", alpha=5.0).fit(Z, y)
    b = LinearRegression("gd", alpha=5.0, lr=0.05, steps=4000).fit(Z, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-3)


def test_recovers_the_hidden_rule_within_noise():
    X, y, names = load_features()
    m = LinearRegression().fit(X, y)
    for c, name in zip(m.coef_, names):
        assert abs(c - TRUE_RULE[name]) < {"study_hours": 1.0, "sleep_hours": 1.5, "group_B": 3.5}[name]
    assert m.score(X, y) > 0.7          # noise limits R2 to about 0.75 here; the RMSE sits near the noise sd of 4
    assert 3.0 < np.sqrt(np.mean((y - m.predict(X)) ** 2)) < 4.5


def test_r2_of_the_mean_is_zero():
    assert r2_score([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == pytest.approx(0.0)


def test_collinear_features_make_coefficients_unstable_but_ridge_is_stable():
    rows = collinearity_demo(seed=0)
    ols = np.array([r[0] for r in rows])
    ridge = np.array([r[1] for r in rows])
    assert np.abs(ols).max() > 20                                   # huge, offsetting coefficients
    assert np.allclose(ols.sum(axis=1), 3.0, atol=0.5)              # ...whose SUM is still right
    assert np.abs(ridge).max() < 3.0                                # ridge splits it evenly
    assert np.ptp(ridge[:, 0]) < 0.5


def test_one_outlier_moves_the_slope():
    clean, dirty = outlier_demo()
    assert dirty < clean - 0.3


def test_extrapolation_gives_an_impossible_score():
    assert extrapolation_demo(20.0) > 100


def test_plot_is_written(tmp_path):
    assert plot_fit(tmp_path / "f.png").stat().st_size > 1000
