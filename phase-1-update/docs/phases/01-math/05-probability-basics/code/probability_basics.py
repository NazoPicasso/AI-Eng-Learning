"""Phase 1 / Lesson 05 - probability: sampling, Bayes' rule, the normal distribution, likelihood.

Run from the repository root:
    python docs/phases/01-math/05-probability-basics/code/probability_basics.py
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


# ---- sampling and the law of large numbers ------------------------------------------

def simulate_coin(p: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """n flips of a coin that lands heads (1) with probability p."""
    return (rng.random(n) < p).astype(int)


def running_mean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.cumsum(x) / np.arange(1, len(x) + 1)


# ---- Bayes' rule ---------------------------------------------------------------------

def bayes_posterior(prior: float, sensitivity: float, specificity: float) -> float:
    """P(sick | positive test).

    sensitivity = P(positive | sick)        specificity = P(negative | healthy)
    """
    p_positive = sensitivity * prior + (1 - specificity) * (1 - prior)
    return sensitivity * prior / p_positive


def simulate_screening(prior: float, sensitivity: float, specificity: float,
                       n: int, seed: int = 0) -> float:
    """Check Bayes by brute force: what fraction of positive tests are truly sick?"""
    rng = np.random.default_rng(seed)
    sick = rng.random(n) < prior
    positive = np.where(sick, rng.random(n) < sensitivity, rng.random(n) < (1 - specificity))
    return float(sick[positive].mean())


# ---- the normal distribution ---------------------------------------------------------

def normal_pdf(x, mu: float = 0.0, sigma: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def box_muller(n: int, rng: np.random.Generator) -> np.ndarray:
    """Standard normal samples built from nothing but uniform random numbers.

    If u1, u2 are uniform on (0, 1], then
        sqrt(-2 ln u1) * cos(2 pi u2)   and   sqrt(-2 ln u1) * sin(2 pi u2)
    are two independent standard normal values.
    """
    m = (n + 1) // 2
    u1 = 1.0 - rng.random(m)  # in (0, 1], so log() is safe
    u2 = rng.random(m)
    r = np.sqrt(-2.0 * np.log(u1))
    z = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])
    return z[:n]


def fraction_within(z, k: float) -> float:
    """Fraction of values within k standard deviations of 0."""
    return float(np.mean(np.abs(np.asarray(z)) <= k))


# ---- central limit theorem -----------------------------------------------------------

def sample_means(n_terms: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Average n_terms Uniform(0, 1) numbers, n_samples times."""
    return rng.random((n_samples, n_terms)).mean(axis=1)


# ---- likelihood ----------------------------------------------------------------------

def bernoulli_log_likelihood(p: float, data) -> float:
    """log P(data | p) for coin flips: k log p + (n - k) log (1 - p)."""
    data = np.asarray(data)
    k, n = int(data.sum()), len(data)
    return k * math.log(p) + (n - k) * math.log(1 - p)


def naive_likelihood(p: float, data) -> float:
    """The same quantity WITHOUT logs: p^k (1-p)^(n-k). Underflows for large n."""
    data = np.asarray(data)
    k, n = int(data.sum()), len(data)
    return (p ** k) * ((1 - p) ** (n - k))


def mle_grid(data, grid=None) -> float:
    """Find the p with the highest log-likelihood by trying many values."""
    grid = np.linspace(0.001, 0.999, 999) if grid is None else np.asarray(grid)
    scores = [bernoulli_log_likelihood(float(p), data) for p in grid]
    return float(grid[int(np.argmax(scores))])


# ---- plot ----------------------------------------------------------------------------

def plot_overview(out_path) -> Path:
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]  # law of large numbers
    for _ in range(5):
        ax.plot(running_mean(simulate_coin(0.3, 2000, rng)), lw=1)
    ax.axhline(0.3, color="black", ls="--", label="true p = 0.3")
    ax.set_xscale("log")
    ax.set_xlabel("number of flips")
    ax.set_ylabel("fraction of heads so far")
    ax.set_title("Law of large numbers")
    ax.legend()

    ax = axes[1]  # central limit theorem
    means = sample_means(30, 20000, rng)
    ax.hist(means, bins=50, density=True, color="#8fb0d9", edgecolor="white")
    xs = np.linspace(means.min(), means.max(), 300)
    ax.plot(xs, normal_pdf(xs, 0.5, math.sqrt(1 / 12 / 30)), color="#c44e52", lw=2, label="normal curve")
    ax.set_xlabel("average of 30 uniform numbers")
    ax.set_title("Central limit theorem")
    ax.legend()

    ax = axes[2]  # likelihood
    data = simulate_coin(0.3, 100, rng)
    grid = np.linspace(0.01, 0.99, 400)
    ax.plot(grid, [bernoulli_log_likelihood(float(p), data) for p in grid], color="#4c72b0")
    best = mle_grid(data)
    ax.axvline(best, color="#c44e52", ls="--", label=f"maximum at p = {best:.2f}")
    ax.set_xlabel("candidate p")
    ax.set_ylabel("log-likelihood of the data")
    ax.set_title(f"Likelihood ({int(data.sum())} heads in 100 flips)")
    ax.legend()

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main() -> None:
    rng = np.random.default_rng(1)
    print("Law of large numbers: estimating p = 0.3 from coin flips")
    for n in (10, 100, 10_000):
        est = simulate_coin(0.3, n, rng).mean()
        print(f"  n={n:6d}   estimate {est:.4f}   error {abs(est - 0.3):.4f}")

    print("\nBreak it #1: Bayes' rule and the base-rate fallacy")
    print("  disease affects 1% of people; the test is 99% sensitive and 99% specific")
    print(f"  P(sick | positive) by Bayes : {bayes_posterior(0.01, 0.99, 0.99):.4f}")
    print(f"  by simulation (1M people)   : {simulate_screening(0.01, 0.99, 0.99, 1_000_000):.4f}")
    print(f"  rarer disease (0.1%)        : {bayes_posterior(0.001, 0.99, 0.99):.4f}")

    print("\nNormal samples built from uniform numbers (Box-Muller)")
    z = box_muller(200_000, np.random.default_rng(2))
    print(f"  mean {z.mean():+.4f}   std {z.std():.4f}")
    for k, expected in ((1, 0.6827), (2, 0.9545), (3, 0.9973)):
        print(f"  within {k} sigma: {fraction_within(z, k):.4f}   (theory {expected})")

    print("\nCentral limit theorem: average of 30 uniform numbers")
    means = sample_means(30, 50_000, np.random.default_rng(3))
    print(f"  mean {means.mean():.4f}   std {means.std():.4f}   predicted std {math.sqrt(1 / 12 / 30):.4f}")

    data = simulate_coin(0.3, 100, np.random.default_rng(4))
    print("\nMaximum likelihood for a coin")
    print(f"  {int(data.sum())} heads in {len(data)} flips; sample mean {data.mean():.3f}; best p on the grid {mle_grid(data):.3f}")

    print("\nBreak it #2: multiplying many probabilities underflows")
    big = simulate_coin(0.3, 2000, np.random.default_rng(5))
    print("  likelihood, plain product :", naive_likelihood(0.3, big))
    print("  log-likelihood            :", round(bernoulli_log_likelihood(0.3, big), 2))

    plot_overview(IMAGES / "probability.png")
    print("\nsaved:", (IMAGES / "probability.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
