"""Phase 1 / Lesson 02 - matrices as transformations, and the linear layer.

Run from the repository root:
    python docs/phases/01-math/02-matrices-and-transformations/code/matrix_ops.py
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"


# ---- matrix multiplication: slow way, then fast way ----------------------------------

def matmul_loops(A, B) -> list[list[float]]:
    """(m x n) times (n x p) -> (m x p). Entry (i, j) is row i of A dotted with column j of B."""
    m, n = len(A), len(A[0])
    n2, p = len(B), len(B[0])
    if n != n2:
        raise ValueError(f"shape mismatch: ({m}, {n}) cannot multiply ({n2}, {p})")
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(p)] for i in range(m)]


def matmul(A, B) -> np.ndarray:
    return np.asarray(A, dtype=float) @ np.asarray(B, dtype=float)


# ---- 2D transformations --------------------------------------------------------------

def rotation(theta_degrees: float) -> np.ndarray:
    """Rotate counter-clockwise about the origin."""
    t = math.radians(theta_degrees)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]])


def scaling(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0.0], [0.0, sy]])


def shear(k: float) -> np.ndarray:
    """Slide each point sideways in proportion to its height."""
    return np.array([[1.0, k], [0.0, 1.0]])


def apply_to_points(M, points) -> np.ndarray:
    """Transform many points at once. `points` has one point per ROW, shape (n, 2).

    Each point is a column vector in the maths (M @ p), so for rows we use points @ M.T.
    """
    return np.asarray(points, dtype=float) @ np.asarray(M, dtype=float).T


def det2(M) -> float:
    (a, b), (c, d) = np.asarray(M, dtype=float)
    return float(a * d - b * c)


def inverse2(M, tol: float = 1e-12) -> np.ndarray:
    """Inverse of a 2x2 matrix. Refuses singular matrices."""
    det = det2(M)
    if abs(det) < tol:
        raise ValueError(f"matrix is singular (determinant {det:g}); it has no inverse")
    (a, b), (c, d) = np.asarray(M, dtype=float)
    return np.array([[d, -b], [-c, a]]) / det


# ---- the building block of neural networks -------------------------------------------

def linear_layer(X, W, b) -> np.ndarray:
    """X (n, d_in) @ W (d_in, d_out) + b (d_out,) -> (n, d_out), with clear shape errors."""
    X, W, b = (np.asarray(v, dtype=float) for v in (X, W, b))
    if X.ndim != 2 or W.ndim != 2:
        raise ValueError(f"X and W must be 2-D, got {X.shape} and {W.shape}")
    if X.shape[1] != W.shape[0]:
        raise ValueError(f"X has {X.shape[1]} features but W expects {W.shape[0]}: "
                         f"shapes {X.shape} and {W.shape}")
    if b.shape != (W.shape[1],):
        raise ValueError(f"b must have shape ({W.shape[1]},), got {b.shape}")
    return X @ W + b


def condition_number(M) -> float:
    """How much the matrix can amplify small errors. Huge = nearly singular."""
    return float(np.linalg.cond(np.asarray(M, dtype=float)))


# ---- demonstrations for the lesson ---------------------------------------------------

def order_matters() -> tuple[list, list]:
    """Rotate-then-scale versus scale-then-rotate, applied to the point (1, 0)."""
    R, S = rotation(90), scaling(2, 1)
    p = np.array([1.0, 0.0])
    return (R @ S @ p).round(6).tolist(), (S @ R @ p).round(6).tolist()


def sensitivity_demo() -> tuple[list, list]:
    """A nearly singular system: a 1e-7 nudge to b changes the answer completely."""
    M = np.array([[1.0, 2.0], [2.0, 4.0000001]])
    x1 = np.linalg.solve(M, [3.0, 6.0000001])
    x2 = np.linalg.solve(M, [3.0, 6.0000002])
    return x1.round(3).tolist(), x2.round(3).tolist()


def plot_transformations(out_path) -> Path:
    shape = np.array([[0, 0], [1, 0], [1, 0.3], [0.3, 0.3], [0.3, 1], [0, 1], [0, 0]], dtype=float)
    cases = [
        ("identity", np.eye(2)),
        ("rotate 30 degrees", rotation(30)),
        ("scale (2, 0.5)", scaling(2, 0.5)),
        ("shear 0.8", shear(0.8)),
        ("singular [[1,2],[2,4]]", np.array([[1.0, 2.0], [2.0, 4.0]])),
    ]
    grid = [np.array([[x, y] for y in np.linspace(-0.5, 1.5, 21)]) for x in np.linspace(-0.5, 1.5, 5)]
    grid += [np.array([[x, y] for x in np.linspace(-0.5, 1.5, 21)]) for y in np.linspace(-0.5, 1.5, 5)]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    for ax, (title, M) in zip(axes, cases):
        for line in grid:
            t = apply_to_points(M, line)
            ax.plot(t[:, 0], t[:, 1], color="#cccccc", lw=0.8)
        t = apply_to_points(M, shape)
        ax.fill(t[:, 0], t[:, 1], color="#4c72b0", alpha=0.6)
        for e, color in ((np.array([1.0, 0.0]), "#c44e52"), (np.array([0.0, 1.0]), "#55a868")):
            v = M @ e
            ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2))
        ax.set_xlim(-1.5, 3)
        ax.set_ylim(-1.5, 4.5)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)
    fig.suptitle("Columns of the matrix are where the red and green arrows land")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main() -> None:
    A = [[1, 2], [3, 4]]
    B = [[0, 1], [1, 0]]
    print("A @ B (loops) :", matmul_loops(A, B))
    print("A @ B (numpy) :", matmul(A, B).tolist())

    print("\nrotation(90) @ (1, 0) :", (rotation(90) @ [1, 0]).round(6).tolist())
    print("det(scaling(2, 3))    :", det2(scaling(2, 3)))
    print("inverse of rotation(30) == its transpose :",
          bool(np.allclose(inverse2(rotation(30)), rotation(30).T)))

    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # 2 examples, 3 features
    W = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # 3 inputs -> 2 outputs
    print("\nlinear_layer output shape :", linear_layer(X, W, [0.5, -0.5]).shape)
    print(linear_layer(X, W, [0.5, -0.5]))

    print("\nBreak it #1: order matters")
    first, second = order_matters()
    print("  rotate(90) after scale(2,1) on (1,0):", first)
    print("  scale(2,1) after rotate(90) on (1,0):", second)

    print("\nBreak it #2: wrong shapes")
    try:
        linear_layer(np.ones((2, 3)), np.ones((4, 2)), np.zeros(2))
    except ValueError as e:
        print("  ValueError:", e)

    print("\nBreak it #3: singular and nearly singular matrices")
    S = [[1, 2], [2, 4]]
    print("  det([[1,2],[2,4]]) =", det2(S))
    try:
        inverse2(S)
    except ValueError as e:
        print("  ValueError:", e)
    try:
        np.linalg.inv(np.array(S, dtype=float))
    except np.linalg.LinAlgError as e:
        print("  numpy LinAlgError:", e)
    near = [[1.0, 2.0], [2.0, 4.0000001]]
    print(f"  condition number of the nearly singular matrix: {condition_number(near):.2e}")
    x1, x2 = sensitivity_demo()
    print("  solve with b=[3, 6.0000001] ->", x1)
    print("  solve with b=[3, 6.0000002] ->", x2, "(b changed by 1e-7)")

    plot_transformations(IMAGES / "transformations.png")
    print("\nsaved:", (IMAGES / "transformations.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
