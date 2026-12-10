"""Phase 1 / Lesson 01 - vectors, norms, dot products and cosine similarity.

Run from the repository root:
    python docs/phases/01-math/01-vectors-and-dot-products/code/vector_ops.py
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"


# ---- the basics, in plain Python ----------------------------------------------------

def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """a . b = a1*b1 + a2*b2 + ... Raises ValueError if the lengths differ."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    """Length of a vector: sqrt(a . a)."""
    return math.sqrt(dot(a, a))


def normalize(a: Sequence[float]) -> list[float]:
    """Scale a vector to length 1, keeping its direction."""
    n = norm(a)
    if n == 0:
        raise ValueError("cannot normalize the zero vector")
    return [x / n for x in a]


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """cos(angle between a and b): 1 = same direction, 0 = perpendicular, -1 = opposite."""
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine similarity is undefined for the zero vector")
    return dot(a, b) / (na * nb)


def angle_degrees(a: Sequence[float], b: Sequence[float]) -> float:
    c = max(-1.0, min(1.0, cosine_similarity(a, b)))  # clamp: rounding can give 1.0000000002
    return math.degrees(math.acos(c))


def project(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """The part of `a` that points along `b`: ((a . b) / (b . b)) * b."""
    bb = dot(b, b)
    if bb == 0:
        raise ValueError("cannot project onto the zero vector")
    k = dot(a, b) / bb
    return [k * x for x in b]


def predict(weights: Sequence[float], features: Sequence[float], bias: float = 0.0) -> float:
    """A linear model is just a dot product plus a bias: w . x + b."""
    return dot(weights, features) + bias


# ---- a tiny "search engine": bag-of-words vectors -----------------------------------

VOCAB = ["bank", "money", "loan", "cat", "dog", "fish", "food", "pet"]

CORPUS = [
    "bank loan",
    "bank bank bank money money money loan loan loan cat food pet",
    "cat food pet dog fish",
]


def bag_of_words(text: str, vocab: Sequence[str] = VOCAB) -> list[int]:
    """Count how often each vocabulary word appears: the text becomes a vector."""
    words = text.lower().split()
    return [words.count(v) for v in vocab]


def rank(query: str, corpus: Sequence[str], metric: str = "cosine") -> list[tuple[float, str]]:
    """Sort documents by similarity to the query, best first."""
    score_fn = {"dot": dot, "cosine": cosine_similarity}[metric]
    q = bag_of_words(query)
    scored = []
    for doc in corpus:
        d = bag_of_words(doc)
        scored.append((0.0 if norm(d) == 0 else score_fn(q, d), doc))
    return sorted(scored, key=lambda pair: -pair[0])


# ---- high dimensions behave strangely ------------------------------------------------

def random_pair_stats(d: int, n_pairs: int = 2000, seed: int = 0) -> dict:
    """Statistics for random pairs of vectors in d dimensions."""
    rng = np.random.default_rng(seed)
    A, B = rng.normal(size=(n_pairs, d)), rng.normal(size=(n_pairs, d))
    cos = (A * B).sum(axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    dist = np.linalg.norm(A - B, axis=1)
    return {"d": d, "cos_mean": float(cos.mean()), "cos_std": float(cos.std()),
            "dist_min_over_max": float(dist.min() / dist.max())}


# ---- plots ---------------------------------------------------------------------------

def plot_vectors(out_path) -> Path:
    a, b = np.array([4.0, 1.0]), np.array([2.0, 3.0])
    p = np.array(project(a, b))
    fig, ax = plt.subplots(figsize=(5, 5))
    for vec, color, label in [(a, "#4c72b0", "a = (4, 1)"), (b, "#c44e52", "b = (2, 3)")]:
        ax.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2))
        ax.text(vec[0] + 0.1, vec[1] + 0.1, label, color=color)
    ax.plot([0, p[0]], [0, p[1]], color="#55a868", lw=4, alpha=0.7, label="projection of a onto b")
    ax.plot([a[0], p[0]], [a[1], p[1]], "k--", lw=1)
    ax.set_xlim(-0.5, 5)
    ax.set_ylim(-0.5, 4)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title(f"angle = {angle_degrees(a, b):.1f} degrees, cosine = {cosine_similarity(a, b):.3f}")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_dimension_effect(out_path) -> Path:
    dims = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    stds = [random_pair_stats(d)["cos_std"] for d in dims]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(dims, stds, "o-", label="measured spread of cosine")
    ax.loglog(dims, [1 / math.sqrt(d) for d in dims], "k--", label="1 / sqrt(d)")
    ax.set_xlabel("number of dimensions d")
    ax.set_ylabel("std of cosine between random vectors")
    ax.set_title("In high dimensions, random vectors are almost perpendicular")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    a, b = [4.0, 1.0], [2.0, 3.0]
    print("a . b                :", dot(a, b))
    print("norm(a)              :", round(norm(a), 4))
    print("cosine(a, b)         :", round(cosine_similarity(a, b), 4))
    print("angle (degrees)      :", round(angle_degrees(a, b), 2))
    print("projection of a on b :", [round(x, 3) for x in project(a, b)])
    print("distance(a, b)       :", round(euclidean_distance(a, b), 4))
    print("numpy agrees         :", math.isclose(float(np.dot(a, b)), dot(a, b)),
          math.isclose(float(np.linalg.norm(a)), norm(a)))

    print("\nlinear model: w=[2, 0.5], x=[3, 4], b=1 ->", predict([2, 0.5], [3, 4], 1))

    query = "bank loan"
    print(f"\nBreak it #1: ranking documents for the query {query!r}")
    for metric in ("dot", "cosine"):
        print(f"  by {metric}:")
        for score, doc in rank(query, CORPUS, metric):
            print(f"    {score:6.3f}  {doc}")

    print("\nBreak it #2: random vectors in d dimensions")
    print("      d   cos_mean  cos_std  1/sqrt(d)  min_dist/max_dist")
    for d in (2, 10, 100, 1000):
        s = random_pair_stats(d)
        print(f"  {d:5d}   {s['cos_mean']:+.4f}   {s['cos_std']:.4f}   "
              f"{1 / math.sqrt(d):.4f}     {s['dist_min_over_max']:.3f}")

    print("\nBreak it #3: the zero vector")
    try:
        cosine_similarity([0, 0], [1, 2])
    except ValueError as e:
        print("  ValueError:", e)

    plot_vectors(IMAGES / "vectors.png")
    plot_dimension_effect(IMAGES / "dimensions.png")
    print("\nsaved plots to", IMAGES.relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
