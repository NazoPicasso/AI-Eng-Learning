"""Phase 2 / Lesson 02 - linear regression from scratch.

Run from the repository root:
    python docs/phases/02-classical-ml/02-linear-regression/code/linear_regression.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"
DATA = LESSON_DIR.parents[1] / "00-foundations" / "05-data-and-plots" / "data" / "study_sessions.csv"

# How make_dataset.py (Phase 0, lesson 05) generated the scores, before adding noise (sd 4).
TRUE_RULE = {"study_hours": 5.5, "sleep_hours": 2.0, "group_B": 3.0, "intercept": 35.0}


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def mse(y, pred) -> float:
    return float(np.mean((np.asarray(y, float) - np.asarray(pred, float)) ** 2))


def r2_score(y, pred) -> float:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return 1.0 - float(np.sum((y - pred) ** 2)) / float(np.sum((y - y.mean()) ** 2))


class LinearRegression:
    """y ~ X @ coef_ + intercept_, fitted by least squares.

    method="normal": solve the normal equations directly (exact, one step).
    method="gd"    : gradient descent with learning rate `lr` (Phase 1, lesson 06).
    alpha > 0      : ridge penalty. Minimises  sum((y - pred)^2) + alpha * sum(coef^2);
                     the intercept is never penalised.
    """

    def __init__(self, method: str = "normal", alpha: float = 0.0, lr: float = 0.1, steps: int = 5000):
        if method not in ("normal", "gd"):
            raise ValueError("method must be 'normal' or 'gd'")
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.method, self.alpha, self.lr, self.steps = method, alpha, lr, steps

    def fit(self, X, y) -> "LinearRegression":
        X, y = _as_2d(X), np.asarray(y, dtype=float)
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        n = len(y)
        if self.method == "normal":
            Xa = np.hstack([X, np.ones((n, 1))])           # a column of ones carries the intercept
            if self.alpha == 0:
                theta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
            else:
                penalty = self.alpha * np.eye(Xa.shape[1])
                penalty[-1, -1] = 0.0                       # do not shrink the intercept
                theta = np.linalg.solve(Xa.T @ Xa + penalty, Xa.T @ y)
            self.coef_, self.intercept_ = theta[:-1], float(theta[-1])
        else:
            w, b, losses = np.zeros(X.shape[1]), 0.0, []
            for _ in range(self.steps):
                residual = X @ w + b - y
                losses.append(float(np.mean(residual ** 2)))
                w = w - self.lr * (2.0 / n) * (X.T @ residual + self.alpha * w)
                b = b - self.lr * (2.0 / n) * residual.sum()
            self.coef_, self.intercept_, self.loss_history_ = w, float(b), np.array(losses)
        return self

    def predict(self, X) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("call fit() before predict()")
        X = _as_2d(X)
        if X.shape[1] != len(self.coef_):
            raise ValueError(f"expected {len(self.coef_)} features, got {X.shape[1]}")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y) -> float:
        return r2_score(y, self.predict(X))


# ---- the dataset with three features -------------------------------------------------

def load_features():
    """X = [study_hours, sleep_hours, is_group_B], y = score. Rows with any gap are dropped."""
    df = pd.read_csv(DATA).dropna(subset=["study_hours", "sleep_hours", "score"])
    X = np.column_stack([df["study_hours"], df["sleep_hours"], (df["group"] == "B").astype(float)])
    return X, df["score"].to_numpy(float), ["study_hours", "sleep_hours", "group_B"]


def standardize(X):
    X = np.asarray(X, float)
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    return (X - mu) / sigma, mu, sigma


# ---- ways linear regression goes wrong -----------------------------------------------

def collinearity_demo(n: int = 60, seed: int = 0, n_resamples: int = 4):
    """Two almost identical features. The SUM of their coefficients is stable (about 3),
    but how it is split between them is not. Returns [(ols_coefs, ridge_coefs), ...]."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(scale=1e-3, size=n)
    y = 3 * x1 + rng.normal(scale=0.5, size=n)
    X = np.column_stack([x1, x2])
    rows = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        rows.append((LinearRegression().fit(X[idx], y[idx]).coef_,
                     LinearRegression(alpha=1.0).fit(X[idx], y[idx]).coef_))
    return rows


def outlier_demo():
    """Slope of score vs study_hours without, then with, one wrong data point."""
    X, y, _ = load_features()
    hours = X[:, 0]
    clean = LinearRegression().fit(hours, y).coef_[0]
    dirty = LinearRegression().fit(np.append(hours, 3.0), np.append(y, 100.0)).coef_[0]
    return float(clean), float(dirty)


def extrapolation_demo(hours: float = 20.0) -> float:
    X, y, _ = load_features()
    return float(LinearRegression().fit(X[:, 0], y).predict([hours])[0])


# ---- plot ----------------------------------------------------------------------------

def plot_fit(out_path) -> Path:
    X, y, _ = load_features()
    one = LinearRegression().fit(X[:, 0], y)
    full = LinearRegression().fit(X, y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.scatter(X[:, 0], y, alpha=0.8)
    grid = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
    ax1.plot(grid, one.predict(grid), color="black", lw=2,
             label=f"y = {one.coef_[0]:.2f} x + {one.intercept_:.1f}")
    ax1.set_xlabel("study hours per day")
    ax1.set_ylabel("exam score")
    ax1.set_title("One feature: the best line")
    ax1.legend()
    pred = full.predict(X)
    ax2.scatter(pred, y - pred, alpha=0.8, color="#55a868")
    ax2.axhline(0, color="black", lw=1)
    ax2.set_xlabel("predicted score")
    ax2.set_ylabel("residual (actual - predicted)")
    ax2.set_title(f"Three features: residuals (R2 = {full.score(X, y):.2f})")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    X, y, names = load_features()
    print(f"{len(y)} students, features: {names}\n")

    model = LinearRegression().fit(X, y)
    print("Recovering the hidden rule (normal equation)")
    print(f"  {'':<12} {'estimated':>10} {'true':>8}")
    for name, c in zip(names, model.coef_):
        print(f"  {name:<12} {c:>10.2f} {TRUE_RULE[name]:>8.1f}")
    print(f"  {'intercept':<12} {model.intercept_:>10.2f} {TRUE_RULE['intercept']:>8.1f}")
    print(f"  R2 on the training data: {model.score(X, y):.3f}   RMSE: {mse(y, model.predict(X)) ** 0.5:.2f}"
          "   (noise sd in the data: 4.0)")

    Z, _, _ = standardize(X)
    a = LinearRegression("normal").fit(Z, y)
    b = LinearRegression("gd", lr=0.1, steps=500).fit(Z, y)
    print("\nNormal equation vs gradient descent (standardized features)")
    print("  normal:", a.coef_.round(4).tolist(), round(a.intercept_, 4))
    print("  gd    :", b.coef_.round(4).tolist(), round(b.intercept_, 4))

    print("\nBreak it #1: two nearly identical features (true coefficients 3 and 0, or any pair adding to 3)")
    for i, (ols, ridge) in enumerate(collinearity_demo(), 1):
        print(f"  resample {i}: plain least squares {np.round(ols, 1).tolist()}   ridge {np.round(ridge, 2).tolist()}")

    clean, dirty = outlier_demo()
    print("\nBreak it #2: one wrong data point (3 hours, score 100)")
    print(f"  slope without it {clean:.2f}, with it {dirty:.2f}")

    print("\nBreak it #3: extrapolating far outside the data (hours studied: 2 to 8)")
    print(f"  predicted score for 20 hours a day: {extrapolation_demo():.1f}  (the maximum possible is 100)")

    plot_fit(IMAGES / "fit.png")
    print("\nsaved:", (IMAGES / "fit.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
