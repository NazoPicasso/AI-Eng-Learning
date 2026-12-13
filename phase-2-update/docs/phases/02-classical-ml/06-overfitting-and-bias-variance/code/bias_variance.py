"""Phase 2 / Lesson 06 - overfitting, and the bias-variance tradeoff, measured.

We fit polynomials to noisy samples of a curve we know exactly (sin(2 pi x)), so we can measure
how wrong each model is on average, and why.

Design note: the training inputs are evenly spaced (think of a sensor reading at regular times) and
only the noise is redrawn for each new training set. With randomly placed inputs, two points that
land very close together make high-degree polynomials swing wildly, and a few such accidents swamp
every average. Evenly spaced inputs keep the experiment stable and the numbers readable.

Run from the repository root:
    python docs/phases/02-classical-ml/06-overfitting-and-bias-variance/code/bias_variance.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"
NOISE = 0.3          # standard deviation of the noise added to every target


def true_function(x):
    return np.sin(2 * np.pi * np.asarray(x, dtype=float))


def make_data(n: int, noise: float, rng: np.random.Generator):
    """n evenly spaced inputs in [0, 1] with freshly drawn noisy targets."""
    x = np.linspace(0.0, 1.0, n)
    return x, true_function(x) + rng.normal(0.0, noise, n)


def make_test_data(rng: np.random.Generator, noise: float, n: int = 1000):
    """A dense grid of inputs with fresh noisy targets: stands in for 'new data from the same process'."""
    x = np.linspace(0.0, 1.0, n)
    return x, true_function(x) + rng.normal(0.0, noise, n)


def design_matrix(x, degree: int) -> np.ndarray:
    """Columns 1, z, z^2, ..., z^degree where z = 2x - 1 maps [0, 1] to [-1, 1] (much better conditioned)."""
    return np.vander(2 * np.asarray(x, dtype=float) - 1, degree + 1, increasing=True)


def fit_polynomial(x, y, degree: int, alpha: float = 0.0) -> np.ndarray:
    """Least-squares polynomial of the given degree. alpha > 0 adds a ridge penalty (never on the constant term)."""
    Phi = design_matrix(x, degree)
    if alpha == 0:
        return np.linalg.lstsq(Phi, np.asarray(y, dtype=float), rcond=None)[0]
    penalty = alpha * np.eye(degree + 1)
    penalty[0, 0] = 0.0
    return np.linalg.solve(Phi.T @ Phi + penalty, Phi.T @ np.asarray(y, dtype=float))


def predict_polynomial(coef, x) -> np.ndarray:
    return design_matrix(x, len(coef) - 1) @ coef


def mse(y, pred) -> float:
    return float(np.mean((np.asarray(y, float) - np.asarray(pred, float)) ** 2))


# ---- experiments ---------------------------------------------------------------------

def train_test_errors(degrees, n_train: int = 20, n_trials: int = 100, noise: float = NOISE, seed: int = 0):
    """Average training and test error for each degree. Returns [(degree, train MSE, test MSE), ...]."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in degrees:
        tr, te = [], []
        for _ in range(n_trials):
            x, y = make_data(n_train, noise, rng)
            x_te, y_te = make_test_data(rng, noise)
            c = fit_polynomial(x, y, d)
            tr.append(mse(y, predict_polynomial(c, x)))
            te.append(mse(y_te, predict_polynomial(c, x_te)))
        rows.append((d, float(np.mean(tr)), float(np.mean(te))))
    return rows


def bias_variance(degree: int, n_train: int = 30, n_trials: int = 400, noise: float = NOISE,
                  alpha: float = 0.0, seed: int = 0) -> dict:
    """Train on many different random training sets and watch how the predictions vary.

    bias^2   : how far the AVERAGE prediction is from the truth (systematic error)
    variance : how much predictions scatter from one training set to the next
    noise^2  : irreducible randomness in the targets themselves
    """
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, 200)
    truth = true_function(grid)
    preds, empirical = [], []
    for _ in range(n_trials):
        x, y = make_data(n_train, noise, rng)
        p = predict_polynomial(fit_polynomial(x, y, degree, alpha), grid)
        preds.append(p)
        fresh_targets = truth + rng.normal(0.0, noise, len(grid))      # a new noisy test set
        empirical.append(mse(fresh_targets, p))
    preds = np.array(preds)
    bias2 = float(np.mean((preds.mean(axis=0) - truth) ** 2))
    variance = float(np.mean(preds.var(axis=0)))
    return {"degree": degree, "bias2": bias2, "variance": variance, "noise2": noise ** 2,
            "sum": bias2 + variance + noise ** 2, "empirical_test_mse": float(np.mean(empirical))}


def learning_curve(degree: int, sizes, n_trials: int = 60, noise: float = NOISE, alpha: float = 0.0, seed: int = 0):
    """[(n_train, train MSE, test MSE), ...]: how a fixed model behaves as it gets more data."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        tr, te = [], []
        for _ in range(n_trials):
            x, y = make_data(n, noise, rng)
            x_te, y_te = make_test_data(rng, noise)
            c = fit_polynomial(x, y, degree, alpha)
            tr.append(mse(y, predict_polynomial(c, x)))
            te.append(mse(y_te, predict_polynomial(c, x_te)))
        rows.append((n, float(np.mean(tr)), float(np.mean(te))))
    return rows


def ridge_sweep(degree: int = 15, alphas=(0.0, 1e-6, 1e-4, 1e-2, 1.0, 100.0), n_train: int = 20,
                n_trials: int = 100, noise: float = NOISE, seed: int = 0):
    """[(alpha, train MSE, test MSE), ...] for a flexible model with increasing regularisation."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in alphas:
        tr, te = [], []
        for _ in range(n_trials):
            x, y = make_data(n_train, noise, rng)
            x_te, y_te = make_test_data(rng, noise)
            c = fit_polynomial(x, y, degree, a)
            tr.append(mse(y, predict_polynomial(c, x)))
            te.append(mse(y_te, predict_polynomial(c, x_te)))
        rows.append((a, float(np.mean(tr)), float(np.mean(te))))
    return rows


def tune_alpha_with_cv(x, y, degree: int, alphas, k: int = 5, seed: int = 0) -> float:
    """Choose the ridge strength by k-fold cross-validation on the TRAINING data only."""
    x, y = np.asarray(x), np.asarray(y)
    folds = np.array_split(np.random.default_rng(seed).permutation(len(x)), k)
    best_alpha, best_err = None, np.inf
    for a in alphas:
        errs = []
        for i in range(k):
            val = folds[i]
            tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
            errs.append(mse(y[val], predict_polynomial(fit_polynomial(x[tr], y[tr], degree, a), x[val])))
        if np.mean(errs) < best_err:
            best_alpha, best_err = a, float(np.mean(errs))
    return float(best_alpha)


def tuned_vs_untuned(degree: int = 15, n_train: int = 20, n_trials: int = 60, noise: float = NOISE, seed: int = 0):
    """Average test MSE with no regularisation vs. a ridge strength chosen by cross-validation."""
    alphas = (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0)
    rng = np.random.default_rng(seed)
    plain, tuned, chosen = [], [], []
    for _ in range(n_trials):
        x, y = make_data(n_train, noise, rng)
        x_te, y_te = make_test_data(rng, noise)
        a = tune_alpha_with_cv(x, y, degree, alphas, seed=int(rng.integers(1 << 30)))
        chosen.append(a)
        plain.append(mse(y_te, predict_polynomial(fit_polynomial(x, y, degree), x_te)))
        tuned.append(mse(y_te, predict_polynomial(fit_polynomial(x, y, degree, a), x_te)))
    return float(np.mean(plain)), float(np.mean(tuned)), chosen


# ---- plot ----------------------------------------------------------------------------

def plot_overview(out_path) -> Path:
    rng = np.random.default_rng(3)
    x, y = make_data(20, NOISE, rng)
    grid = np.linspace(0, 1, 300)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.4))
    ax1.plot(grid, true_function(grid), "k--", label="true curve")
    ax1.scatter(x, y, color="black", s=18, zorder=3, label="20 training points")
    for d, color, label in ((1, "#c44e52", "degree 1 (too simple)"), (4, "#55a868", "degree 4 (about right)"),
                            (15, "#4c72b0", "degree 15 (too flexible)")):
        ax1.plot(grid, predict_polynomial(fit_polynomial(x, y, d), grid), color=color, label=label)
    ax1.set_ylim(-2.5, 2.5)
    ax1.set_title("Three models, same 20 points")
    ax1.legend(fontsize=8, loc="lower left")
    rows = train_test_errors(range(1, 17))
    ax2.semilogy([r[0] for r in rows], [r[1] for r in rows], "o-", label="training error", color="#4c72b0")
    ax2.semilogy([r[0] for r in rows], [r[2] for r in rows], "s-", label="test error", color="#dd8452")
    ax2.axhline(NOISE ** 2, color="black", ls=":", label="noise floor")
    ax2.set_xlabel("polynomial degree (model complexity)")
    ax2.set_ylabel("mean squared error")
    ax2.set_title("Training error keeps falling; test error does not")
    ax2.legend()
    degs = list(range(1, 13))
    parts = [bias_variance(d, n_trials=150) for d in degs]
    ax3.semilogy(degs, [p["bias2"] for p in parts], "o-", label="bias squared", color="#c44e52")
    ax3.semilogy(degs, [p["variance"] for p in parts], "s-", label="variance", color="#4c72b0")
    ax3.axhline(NOISE ** 2, color="black", ls=":", label="noise squared")
    ax3.set_xlabel("polynomial degree")
    ax3.set_title("Bias falls, variance rises")
    ax3.legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main() -> None:
    print(f"True curve: sin(2 pi x). Noise sd {NOISE}, so the best possible test MSE is {NOISE ** 2:.3f}\n")

    print("Underfitting to overfitting: 20 evenly spaced training points, averaged over 100 noise draws")
    print("  degree   train MSE    test MSE")
    for d, tr, te in train_test_errors((0, 1, 2, 3, 4, 6, 9, 12, 15)):
        print(f"  {d:>6}   {tr:>9.4f}   {te:>10.4f}")

    print("\nBias and variance (30 training points, 400 noise draws)")
    print("  degree    bias^2   variance   noise^2      sum   measured test MSE")
    for d in (1, 3, 5, 9, 15):
        p = bias_variance(d)
        print(f"  {d:>6}   {p['bias2']:>7.4f}   {p['variance']:>8.4f}   {p['noise2']:>7.3f}   {p['sum']:>6.3f}   {p['empirical_test_mse']:>10.3f}")

    print("\nBreak it #1: a flexible model on little data (degree 15, 20 points)")
    n20 = learning_curve(15, [20], n_trials=100)[0]
    print(f"  training MSE {n20[1]:.4f}   test MSE {n20[2]:.3f}   ({n20[2] / n20[1]:.0f} times worse on new data)")

    print("\nBreak it #2: more data tames the same flexible model (degree 15)")
    print("  training points   train MSE    test MSE")
    for n, tr, te in learning_curve(15, [20, 40, 100, 1000], n_trials=60):
        print(f"  {n:>15}   {tr:>9.4f}   {te:>10.4f}")

    print("\nBreak it #3: regularization (degree 15, 20 points)")
    print("      alpha   train MSE    test MSE")
    for a, tr, te in ridge_sweep():
        print(f"  {a:>9g}   {tr:>9.4f}   {te:>10.4f}")
    plain, tuned, chosen = tuned_vs_untuned()
    print(f"  alpha chosen by 5-fold cross-validation on each training set: test MSE {tuned:.3f} vs {plain:.3f} with no penalty")

    plot_overview(IMAGES / "overview.png")
    print("\nsaved:", (IMAGES / "overview.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
