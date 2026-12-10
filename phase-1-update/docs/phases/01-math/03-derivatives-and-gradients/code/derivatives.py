"""Phase 1 / Lesson 03 - derivatives, gradients, and checking them numerically.

Run from the repository root:
    python docs/phases/01-math/03-derivatives-and-gradients/code/derivatives.py
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"


# ---- numerical derivatives (finite differences) --------------------------------------

def numerical_derivative(f: Callable[[float], float], x: float, h: float = 1e-5,
                         method: str = "central") -> float:
    """Estimate f'(x) by nudging x a tiny amount h.

    forward : (f(x+h) - f(x)) / h          error shrinks like h
    backward: (f(x) - f(x-h)) / h          error shrinks like h
    central : (f(x+h) - f(x-h)) / (2h)     error shrinks like h**2  (usually the best choice)
    """
    if method == "forward":
        return (f(x + h) - f(x)) / h
    if method == "backward":
        return (f(x) - f(x - h)) / h
    if method == "central":
        return (f(x + h) - f(x - h)) / (2 * h)
    raise ValueError(f"unknown method {method!r}")


def numerical_gradient(f: Callable[[np.ndarray], float], x, h: float = 1e-5) -> np.ndarray:
    """Gradient of a function of several variables: one central difference per coordinate."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step.flat[i] = h
        grad.flat[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad


def gradient_check(f, grad, x, h: float = 1e-5) -> float:
    """Largest relative difference between your gradient and the numerical one.

    About 1e-6 or smaller: your gradient is almost certainly right.
    About 1e-2 or larger: it is wrong.
    """
    num = numerical_gradient(f, x, h)
    ana = np.asarray(grad(np.asarray(x, dtype=float)), dtype=float)
    denom = np.maximum(np.maximum(np.abs(num), np.abs(ana)), 1e-8)
    return float(np.max(np.abs(num - ana) / denom))


# ---- some functions with known derivatives -------------------------------------------

def quadratic(p) -> float:
    """f(x, y) = x^2 + 3 y^2"""
    return float(p[0] ** 2 + 3 * p[1] ** 2)


def quadratic_grad(p) -> np.ndarray:
    """Gradient of the function above: (2x, 6y)."""
    return np.array([2 * p[0], 6 * p[1]])


def sigmoid(z):
    """1 / (1 + e^-z), computed so that huge negative or positive z cannot overflow."""
    scalar = np.isscalar(z)
    z = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return float(out[0]) if scalar else out


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


# ---- experiments for the lesson ------------------------------------------------------

def step_size_errors(f=math.sin, df=math.cos, x: float = 1.0, hs=None):
    """Absolute error of forward and central differences for a range of step sizes h."""
    hs = np.logspace(-1, -16, 16) if hs is None else np.asarray(hs, dtype=float)
    truth = df(x)
    fwd = np.array([abs(numerical_derivative(f, x, h, "forward") - truth) for h in hs])
    cen = np.array([abs(numerical_derivative(f, x, h, "central") - truth) for h in hs])
    return hs, fwd, cen


def kink_derivatives() -> tuple[float, float, float]:
    """|x| has a sharp corner at 0, so no derivative exists there. What do the estimates say?"""
    f, h = abs, 1e-6
    return (numerical_derivative(f, 0.0, h, "forward"),
            numerical_derivative(f, 0.0, h, "backward"),
            numerical_derivative(f, 0.0, h, "central"))


# ---- plots ---------------------------------------------------------------------------

def plot_tangent(out_path) -> Path:
    f = lambda x: x ** 2  # noqa: E731
    x0 = 1.5
    xs = np.linspace(-0.5, 3.2, 200)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(xs, f(xs), color="black", lw=2, label="f(x) = x^2")
    for h, color in ((1.0, "#c44e52"), (0.5, "#dd8452"), (0.1, "#55a868")):
        slope = (f(x0 + h) - f(x0)) / h
        ax.plot(xs, f(x0) + slope * (xs - x0), color=color, lw=1.2, label=f"secant, h={h}: slope {slope:.2f}")
    tangent = 2 * x0
    ax.plot(xs, f(x0) + tangent * (xs - x0), "--", color="#4c72b0", lw=2,
            label=f"tangent: slope {tangent:.2f}")
    ax.plot([x0], [f(x0)], "ko")
    ax.set_ylim(-1, 8)
    ax.set_xlim(-0.5, 3.2)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("As h shrinks, the secant slope approaches the derivative")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_step_size(out_path) -> Path:
    hs, fwd, cen = step_size_errors()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.loglog(hs, np.maximum(fwd, 1e-17), "o-", label="forward difference", color="#c44e52")
    ax.loglog(hs, np.maximum(cen, 1e-17), "s-", label="central difference", color="#4c72b0")
    ax.set_xlabel("step size h")
    ax.set_ylabel("absolute error of the estimate of cos(1)")
    ax.set_title("Too big: formula error. Too small: rounding error.")
    ax.invert_xaxis()
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    f = lambda x: x ** 2  # noqa: E731
    print("f(x) = x^2 at x = 3, true derivative 2x = 6")
    for method in ("forward", "backward", "central"):
        print(f"  {method:<8} h=1e-5 ->", round(numerical_derivative(f, 3.0, 1e-5, method), 8))

    p = [1.0, 2.0]
    print("\nf(x, y) = x^2 + 3y^2 at (1, 2)")
    print("  analytic gradient :", quadratic_grad(p).tolist())
    print("  numerical gradient:", numerical_gradient(quadratic, p).round(6).tolist())
    print("  gradient_check    :", f"{gradient_check(quadratic, quadratic_grad, p):.2e}")
    wrong = lambda q: np.array([2 * q[0], 3 * q[1]])  # noqa: E731  (forgot the 2 in 6y)
    print("  with a WRONG gradient (3y instead of 6y):", f"{gradient_check(quadratic, wrong, p):.2e}")

    print("\nBreak it #1: choosing the step size h (estimate cos(1) from sin)")
    print("       h     forward error   central error")
    hs, fwd, cen = step_size_errors(hs=[1e-1, 1e-3, 1e-5, 1e-8, 1e-11, 1e-14, 1e-16])
    for h, a, b in zip(hs, fwd, cen):
        print(f"  {h:8.0e}   {a:12.2e}   {b:12.2e}")

    print("\nBreak it #2: a corner. |x| at 0 has no derivative")
    fw, bw, ce = kink_derivatives()
    print(f"  forward {fw:+.1f}, backward {bw:+.1f}, central {ce:+.1f}")

    print("\nsigmoid(-1000), sigmoid(1000) with no overflow:", sigmoid(-1000.0), sigmoid(1000.0))

    plot_tangent(IMAGES / "tangent.png")
    plot_step_size(IMAGES / "step_size.png")
    print("saved plots to", IMAGES.relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
