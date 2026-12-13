"""Phase 2 / Lesson 01 - what machine learning actually is.

Learn from examples, then judge the result on examples the model has never seen.

Run from the repository root:
    python docs/phases/02-classical-ml/01-what-is-ml/code/ml_basics.py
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
# The synthetic dataset from Phase 0, lesson 05.
DATA = LESSON_DIR.parents[1] / "00-foundations" / "05-data-and-plots" / "data" / "study_sessions.csv"


def load_study_hours_scores():
    """Study hours (the feature) and exam score (the target), rows with both present."""
    df = pd.read_csv(DATA).dropna(subset=["study_hours", "score"])
    return df["study_hours"].to_numpy(float), df["score"].to_numpy(float)


# ---- the split: the most important habit in machine learning -----------------------

def train_test_split(x, y, test_fraction: float = 0.25, seed: int = 0):
    """Shuffle, then hold out a fraction as a test set the model must never see while learning."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    idx = np.random.default_rng(seed).permutation(len(x))
    n_test = max(1, int(round(len(x) * test_fraction)))
    test, train = idx[:n_test], idx[n_test:]
    return x[train], x[test], y[train], y[test]


# ---- metrics -----------------------------------------------------------------------

def mse(y, pred) -> float:
    return float(np.mean((np.asarray(y, float) - np.asarray(pred, float)) ** 2))


def mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(pred, float))))


def r2_score(y, pred) -> float:
    """1 = perfect, 0 = no better than always predicting the mean, negative = worse than that."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        raise ValueError("r2 is undefined when all targets are identical")
    return 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot


# ---- four "models", from no learning to pure memorising ----------------------------

class RuleModel:
    """No learning at all: a rule of thumb written by a person."""

    name = "hand-written rule"

    def fit(self, x, y):
        return self

    def predict(self, x):
        return 50.0 + 4.0 * np.asarray(x, float)


class MeanBaseline:
    """Always predict the average training target. Any real model must beat this."""

    name = "mean baseline"

    def fit(self, x, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(np.asarray(x)), self.mean_)


class LineModel:
    """Learn two numbers (slope and intercept) by least squares."""

    name = "learned line"

    def fit(self, x, y):
        self.slope_, self.intercept_ = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)
        return self

    def predict(self, x):
        return self.slope_ * np.asarray(x, float) + self.intercept_


class Memorizer:
    """1-nearest-neighbour: copy the answer of the closest training example.

    Where several training points are equally close, average their answers.
    """

    name = "memorizer (1-NN)"

    def fit(self, x, y):
        self.x_, self.y_ = np.asarray(x, float), np.asarray(y, float)
        return self

    def predict(self, x):
        out = []
        for value in np.asarray(x, float):
            dist = np.abs(self.x_ - value)
            out.append(self.y_[dist == dist.min()].mean())
        return np.array(out)


MODELS = (RuleModel, MeanBaseline, LineModel, Memorizer)


def compare_models(seed: int = 0, test_fraction: float = 0.25) -> dict:
    """{model name: {'train_mse', 'test_mse', 'test_r2'}} on one split."""
    x, y = load_study_hours_scores()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_fraction, seed)
    out = {}
    for cls in MODELS:
        model = cls().fit(x_tr, y_tr)
        out[model.name] = {
            "train_mse": mse(y_tr, model.predict(x_tr)),
            "test_mse": mse(y_te, model.predict(x_te)),
            "test_r2": r2_score(y_te, model.predict(x_te)),
        }
    return out


def error_over_seeds(n_seeds: int = 20) -> np.ndarray:
    """Test MSE of the learned line for many different random splits."""
    x, y = load_study_hours_scores()
    errs = []
    for seed in range(n_seeds):
        x_tr, x_te, y_tr, y_te = train_test_split(x, y, 0.25, seed)
        errs.append(mse(y_te, LineModel().fit(x_tr, y_tr).predict(x_te)))
    return np.array(errs)


# ---- plot ----------------------------------------------------------------------------

def plot_overview(out_path) -> Path:
    x, y = load_study_hours_scores()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, 0.25, 0)
    grid = np.linspace(x.min(), x.max(), 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.scatter(x_tr, y_tr, color="#4c72b0", label="training data", alpha=0.8)
    ax1.scatter(x_te, y_te, color="#dd8452", marker="s", label="test data (never seen)", alpha=0.9)
    ax1.plot(grid, LineModel().fit(x_tr, y_tr).predict(grid), color="black", lw=2, label="learned line")
    ax1.step(grid, Memorizer().fit(x_tr, y_tr).predict(grid), color="#c44e52", lw=1.2, where="mid",
             label="memorizer")
    ax1.set_xlabel("study hours per day")
    ax1.set_ylabel("exam score")
    ax1.set_title("Two models fitted to the same training data")
    ax1.legend(fontsize=8)
    results = compare_models(0)
    names = list(results)
    pos = np.arange(len(names))
    ax2.bar(pos - 0.2, [results[n]["train_mse"] for n in names], 0.4, label="training error", color="#4c72b0")
    ax2.bar(pos + 0.2, [results[n]["test_mse"] for n in names], 0.4, label="test error", color="#dd8452")
    ax2.set_xticks(pos)
    ax2.set_xticklabels([n.replace(" (", "\n(").replace("hand-written ", "hand-written\n") for n in names], fontsize=8)
    ax2.set_ylabel("mean squared error (lower is better)")
    ax2.set_title("Judge a model on data it has not seen")
    ax2.legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    x, y = load_study_hours_scores()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, 0.25, 0)
    print(f"{len(x)} students: {len(x_tr)} for training, {len(x_te)} held out for testing\n")

    results = compare_models(0)
    print(f"{'model':<20} {'train MSE':>10} {'test MSE':>10} {'test R2':>9}")
    for name, r in results.items():
        print(f"{name:<20} {r['train_mse']:>10.2f} {r['test_mse']:>10.2f} {r['test_r2']:>9.3f}")

    mem, line = results["memorizer (1-NN)"], results["learned line"]
    print("\nBreak it #1: judging a model on the data it learned from")
    print(f"  memorizer training error {mem['train_mse']:.2f} (looks excellent)")
    print(f"  memorizer test error     {mem['test_mse']:.2f}  vs the learned line {line['test_mse']:.2f}")

    errs = error_over_seeds(20)
    print("\nBreak it #2: one split is one roll of the dice (learned line, 20 different random splits)")
    print(f"  test MSE: min {errs.min():.2f}, mean {errs.mean():.2f}, max {errs.max():.2f}, std {errs.std():.2f}")

    plot_overview(IMAGES / "overview.png")
    print("\nsaved:", (IMAGES / "overview.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
