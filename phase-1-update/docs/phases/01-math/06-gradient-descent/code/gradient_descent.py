"""Phase 1 / Lesson 06 - gradient descent, and why feature scaling matters.

Run from the repository root:
    python docs/phases/01-math/06-gradient-descent/code/gradient_descent.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"
# The dataset made in Phase 0, lesson 05.
DATA = LESSON_DIR.parents[1] / "00-foundations" / "05-data-and-plots" / "data" / "study_sessions.csv"


# ---- the algorithm itself ------------------------------------------------------------

def gradient_descent(grad: Callable[[np.ndarray], np.ndarray], x0, lr: float, steps: int) -> np.ndarray:
    """Repeat: x <- x - lr * grad(x). Returns every position visited, shape (steps + 1, d)."""
    x = np.asarray(x0, dtype=float).copy()
    path = [x.copy()]
    for _ in range(steps):
        x = x - lr * np.asarray(grad(x), dtype=float)
        path.append(x.copy())
    return np.array(path)


# ---- test landscapes -----------------------------------------------------------------

def valley(p) -> float:
    """f(x, y) = x^2 + 10 y^2: a long, narrow valley (steep in y, shallow in x)."""
    return float(p[0] ** 2 + 10 * p[1] ** 2)


def valley_grad(p) -> np.ndarray:
    return np.array([2 * p[0], 20 * p[1]])


def double_well(x) -> float:
    """f(x) = x^4 - 3x^2 + x: two valleys, only one of them the lowest."""
    x = float(np.asarray(x).ravel()[0])
    return x ** 4 - 3 * x ** 2 + x


def double_well_grad(x) -> np.ndarray:
    x = float(np.asarray(x).ravel()[0])
    return np.array([4 * x ** 3 - 6 * x + 1])


# ---- linear regression by gradient descent -------------------------------------------

def mse_loss_and_grads(w, b, X, y):
    X, y, w = np.asarray(X, float), np.asarray(y, float), np.asarray(w, float)
    residual = X @ w + b - y
    n = len(y)
    return float(np.mean(residual ** 2)), (2.0 / n) * (X.T @ residual), float((2.0 / n) * residual.sum())


def fit_linear_gd(X, y, lr: float, steps: int, w0=None, b0: float = 0.0):
    """Fit y ~ X w + b by gradient descent. Returns (w, b, loss_history)."""
    X = np.asarray(X, float)
    w = np.zeros(X.shape[1]) if w0 is None else np.asarray(w0, float).copy()
    b = float(b0)
    losses = []
    for _ in range(steps):
        loss, dw, db = mse_loss_and_grads(w, b, X, y)
        losses.append(loss)
        w, b = w - lr * dw, b - lr * db
    losses.append(mse_loss_and_grads(w, b, X, y)[0])
    return w, b, np.array(losses)


def closed_form_fit(X, y):
    """The exact least-squares answer, for comparison. Returns (w, b)."""
    X = np.asarray(X, float)
    Xa = np.hstack([X, np.ones((len(X), 1))])
    sol, *_ = np.linalg.lstsq(Xa, np.asarray(y, float), rcond=None)
    return sol[:-1], float(sol[-1])


def standardize(X):
    X = np.asarray(X, float)
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    return (X - mu) / sigma, mu, sigma


def unstandardize_params(w_std, b_std: float, mu, sigma):
    """Convert parameters learned on standardized features back to the original units."""
    w = np.asarray(w_std) / sigma
    return w, float(b_std - np.sum(w_std * mu / sigma))


def safe_learning_rate(X) -> float:
    """1 / (largest curvature of the loss). Any lr below 2 / curvature converges."""
    X = np.asarray(X, float)
    Xa = np.hstack([X, np.ones((len(X), 1))])
    curvature = np.linalg.eigvalsh((2.0 / len(X)) * Xa.T @ Xa).max()
    return float(1.0 / curvature)


def steps_to_converge(X, y, lr: float, tol: float = 0.01, max_steps: int = 500_000) -> Optional[int]:
    """How many steps until the loss is within `tol` of the best possible? None if it never gets there."""
    w_star, b_star = closed_form_fit(X, y)
    best = mse_loss_and_grads(w_star, b_star, X, y)[0]
    w, b = np.zeros(np.asarray(X).shape[1]), 0.0
    for step in range(max_steps):
        loss, dw, db = mse_loss_and_grads(w, b, X, y)
        if loss - best < tol:
            return step
        w, b = w - lr * dw, b - lr * db
    return None


def load_study_data():
    """study_hours (as a 1-column matrix) and score, with rows missing either value removed."""
    df = pd.read_csv(DATA).dropna(subset=["study_hours", "score"])
    return df[["study_hours"]].to_numpy(float), df["score"].to_numpy(float)


# ---- plots ---------------------------------------------------------------------------

def plot_paths(out_path) -> Path:
    cases = [(0.01, "too small: slow crawl"), (0.09, "good: zig-zags, then settles"), (0.11, "too big: diverges")]
    gx, gy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-2, 2, 200))
    z = gx ** 2 + 10 * gy ** 2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (lr, title) in zip(axes, cases):
        path = gradient_descent(valley_grad, [-3.5, 1.0], lr, 30)
        ax.contour(gx, gy, z, levels=[1, 3, 6, 10, 15, 25, 40, 60], colors="#aaaaaa", linewidths=0.8)
        ax.plot(path[:, 0], path[:, 1], "o-", ms=3, color="#c44e52")
        ax.plot(*path[0], "ks")
        ax.plot(0, 0, "g*", ms=14)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-2, 2)
        ax.set_title(f"lr = {lr}: {title}\nfinal loss {valley(path[-1]):.3g}", fontsize=10)
        ax.set_xlabel("x")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_scaling(out_path, steps: int = 3000) -> Path:
    X, y = load_study_data()
    w_star, b_star = closed_form_fit(X, y)
    best = mse_loss_and_grads(w_star, b_star, X, y)[0]
    Z, _, _ = standardize(X)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for features, label, color in ((X, "raw study_hours", "#c44e52"), (Z, "standardized", "#4c72b0")):
        _, _, losses = fit_linear_gd(features, y, safe_learning_rate(features), steps)
        ax.semilogy(np.maximum(losses - best, 1e-9), label=label, color=color)
    ax.set_xlabel("step")
    ax.set_ylabel("loss above the best possible")
    ax.set_title("Same data, same algorithm: scaling changes the speed")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    print("The valley f(x, y) = x^2 + 10y^2, start (-3.5, 1.0), 50 steps")
    for lr in (0.01, 0.09, 0.11):
        end = gradient_descent(valley_grad, [-3.5, 1.0], lr, 50)[-1]
        print(f"  lr={lr:<5}  final point ({end[0]:+.4g}, {end[1]:+.4g})   loss {valley(end):.4g}")

    print("\nBreak it #1: the double well, two different starting points")
    for x0 in (2.0, -2.0):
        end = gradient_descent(double_well_grad, [x0], 0.01, 500)[-1]
        print(f"  start x={x0:+.1f}  ends at x={end[0]:+.4f}   f = {double_well(end):+.4f}")

    X, y = load_study_data()
    print(f"\nFit score ~ study_hours on {len(y)} students (Phase 0 dataset)")
    w_cf, b_cf = closed_form_fit(X, y)
    print(f"  exact least squares  : slope {w_cf[0]:.4f}  intercept {b_cf:.4f}")

    Z, mu, sigma = standardize(X)
    lr_z = safe_learning_rate(Z)
    w_z, b_z, _ = fit_linear_gd(Z, y, lr_z, 500)
    w_gd, b_gd = unstandardize_params(w_z, b_z, mu, sigma)
    print(f"  gradient descent     : slope {w_gd[0]:.4f}  intercept {b_gd:.4f}   (standardized, 500 steps)")

    print("\nBreak it #2: feature scaling")
    lr_raw = safe_learning_rate(X)
    s_raw = steps_to_converge(X, y, lr_raw)
    s_std = steps_to_converge(Z, y, lr_z)
    print(f"  raw study_hours : safe lr {lr_raw:.5f}, steps until within 0.01 of best loss: {s_raw}")
    print(f"  standardized    : safe lr {lr_z:.5f}, steps until within 0.01 of best loss: {s_std}")
    if s_raw and s_std:
        print(f"  raw needs about {s_raw / max(s_std, 1):.0f}x as many steps")

    print("\nBreak it #3: a learning rate that is too big")
    _, _, losses = fit_linear_gd(Z, y, 1.2, 30)
    print("  lr=1.2 on standardized data, loss at steps 0, 5, 10, 20, 30:",
          [f"{losses[i]:.3g}" for i in (0, 5, 10, 20, 30)])

    plot_paths(IMAGES / "gd_paths.png")
    plot_scaling(IMAGES / "gd_scaling.png")
    print("\nsaved plots to", IMAGES.relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
