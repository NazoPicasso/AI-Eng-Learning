"""Phase 0 / Lesson 01 - descriptive statistics from scratch in plain Python.

Run from the repository root:
    python docs/phases/00-foundations/01-python-toolkit/code/stats_toolkit.py
"""
from __future__ import annotations

import math
from typing import Sequence


def mean(xs: Sequence[float]) -> float:
    """Arithmetic mean. Raises ValueError on empty input."""
    if len(xs) == 0:
        raise ValueError("mean() needs at least one value")
    return sum(xs) / len(xs)


def variance(xs: Sequence[float], ddof: int = 0) -> float:
    """Two-pass variance: first find the mean, then average squared distances.

    ddof=0 -> population variance, ddof=1 -> sample variance.
    """
    n = len(xs)
    if n - ddof <= 0:
        raise ValueError("not enough values for the requested ddof")
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (n - ddof)


def variance_naive(xs: Sequence[float]) -> float:
    """The textbook shortcut E[x^2] - E[x]^2. Looks fine, can fail badly.

    Kept on purpose for the 'Break it' experiment in the lesson.
    """
    n = len(xs)
    return sum(x * x for x in xs) / n - (sum(xs) / n) ** 2


def std(xs: Sequence[float], ddof: int = 0) -> float:
    return math.sqrt(variance(xs, ddof))


def standardize(xs: Sequence[float]) -> list[float]:
    """Rescale to mean 0 and standard deviation 1 (a 'z-score')."""
    s = std(xs)
    if s == 0:
        raise ValueError("cannot standardize constant data (std is 0)")
    m = mean(xs)
    return [(x - m) / s for x in xs]


def main() -> None:
    heights_cm = [150.0, 160.0, 165.0, 170.0, 185.0]
    print("data         :", heights_cm)
    print("mean         :", mean(heights_cm))
    print("variance     :", variance(heights_cm))
    print("std          :", round(std(heights_cm), 4))
    print("standardized :", [round(z, 3) for z in standardize(heights_cm)])

    # Break it: the same data shifted by a huge constant. The true variance
    # does not change, because shifting does not change spread.
    shifted = [1e9 + d for d in (4.0, 7.0, 13.0, 16.0)]
    print("\nshifted data, true variance is 22.5")
    print("two-pass     :", variance(shifted))
    print("naive        :", variance_naive(shifted))

    try:
        import numpy as np
    except ImportError:
        print("\n(install numpy to run the comparison: pip install -r requirements.txt)")
        return
    print("\nnumpy agrees :", math.isclose(np.var(heights_cm), variance(heights_cm)))


if __name__ == "__main__":
    main()
