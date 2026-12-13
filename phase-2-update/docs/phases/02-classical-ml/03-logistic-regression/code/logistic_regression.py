"""Phase 2 / Lesson 03 - logistic regression and classification, from scratch.

Run from the repository root:
    python docs/phases/02-classical-ml/03-logistic-regression/code/logistic_regression.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402  (only used to LOAD the data)

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"


def sigmoid(z):
    """1 / (1 + e^-z), safe for very large positive or negative z."""
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def log_loss(y, p, eps: float = 1e-12) -> float:
    """Average cross-entropy. Probabilities are clipped away from 0 and 1 so log() is finite."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(y, pred) -> float:
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def loss_and_grads(w, b, X, y, l2: float = 0.0):
    """loss = mean log-loss + (l2 / 2) * ||w||^2   (the bias is not penalised).

    The key fact from Phase 1, lesson 04: d(log-loss)/dz = p - y.
    """
    n = len(y)
    p = sigmoid(X @ w + b)
    dz = p - y
    loss = log_loss(y, p) + 0.5 * l2 * float(w @ w)
    return loss, X.T @ dz / n + l2 * w, float(dz.mean())


class LogisticRegression:
    """Binary classifier: P(y = 1 | x) = sigmoid(x . w + b), trained by gradient descent."""

    def __init__(self, lr: float = 0.1, steps: int = 2000, l2: float = 0.0):
        if lr <= 0 or steps < 1 or l2 < 0:
            raise ValueError("need lr > 0, steps >= 1 and l2 >= 0")
        self.lr, self.steps, self.l2 = lr, steps, l2

    def fit(self, X, y) -> "LogisticRegression":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D with one row per label")
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError("labels must be 0 or 1")
        w, b = np.zeros(X.shape[1]), 0.0
        self.loss_history_, self.weight_norm_history_ = [], []
        for _ in range(self.steps):
            loss, dw, db = loss_and_grads(w, b, X, y, self.l2)
            self.loss_history_.append(loss)
            self.weight_norm_history_.append(float(np.linalg.norm(w)))
            w, b = w - self.lr * dw, b - self.lr * db
        self.coef_, self.intercept_ = w, float(b)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probability of class 1 for each row."""
        return sigmoid(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


# ---- data helpers --------------------------------------------------------------------

def make_blobs(n: int = 200, separation: float = 2.0, seed: int = 0):
    """Two 2-D Gaussian clouds: class 0 around (-s/2, -s/2), class 1 around (+s/2, +s/2)."""
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(float)
    centers = np.where(y[:, None] == 1, separation / 2, -separation / 2)
    return centers + rng.normal(size=(n, 2)), y


def standardize_fit(X):
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    return mu, np.where(sigma == 0, 1.0, sigma)


def train_test_split(X, y, test_fraction: float = 0.25, seed: int = 0):
    idx = np.random.default_rng(seed).permutation(len(X))
    n_test = int(round(len(X) * test_fraction))
    te, tr = idx[:n_test], idx[n_test:]
    return X[tr], X[te], y[tr], y[te]


def load_cancer():
    """Breast cancer measurements (569 tumours, 30 features); class 1 = benign. Bundled with scikit-learn."""
    X, y = load_breast_cancer(return_X_y=True)
    return X.astype(float), y.astype(float)


# ---- experiments ---------------------------------------------------------------------

def scaling_experiment(steps: int = 500, lr: float = 0.1, seed: int = 0) -> dict:
    """Same model, same learning rate: raw features versus standardized features."""
    X, y = load_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, 0.25, seed)
    mu, sigma = standardize_fit(X_tr)
    out = {}
    for name, (a, b) in {"raw": (X_tr, X_te), "standardized": ((X_tr - mu) / sigma, (X_te - mu) / sigma)}.items():
        m = LogisticRegression(lr=lr, steps=steps).fit(a, y_tr)
        out[name] = {"final_loss": m.loss_history_[-1], "test_accuracy": accuracy(y_te, m.predict(b)),
                     "history": m.loss_history_}
    return out


def separable_experiment(step_counts=(100, 1000, 10000), l2: float = 0.1) -> list:
    """Four points that a line separates perfectly. Without a penalty the weight never stops growing.

    Returns rows of (steps, |w| without penalty, its training loss, |w| with penalty, its accuracy).
    """
    X = np.array([[-1.0], [-0.5], [0.5], [1.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    rows = []
    for steps in step_counts:
        plain = LogisticRegression(lr=0.5, steps=steps).fit(X, y)
        penalised = LogisticRegression(lr=0.5, steps=steps, l2=l2).fit(X, y)
        rows.append((steps, float(np.linalg.norm(plain.coef_)), plain.loss_history_[-1],
                     float(np.linalg.norm(penalised.coef_)), accuracy(y, plain.predict(X))))
    return rows


def sklearn_logistic(C: float, **kwargs):
    """scikit-learn's LogisticRegression with penalty strength C (smaller C = stronger penalty).

    Newer releases (1.10 and later) deprecate `C` in favour of `alpha = 1 / C`, and older releases
    have no `alpha`, so ask the installed version which spelling it understands.
    """
    import inspect

    from sklearn.linear_model import LogisticRegression as SkLogisticRegression

    if "alpha" in inspect.signature(SkLogisticRegression).parameters:
        return SkLogisticRegression(alpha=1.0 / C, **kwargs)
    return SkLogisticRegression(C=C, **kwargs)


def compare_with_sklearn(steps: int = 10000, seed: int = 0) -> dict:
    """Our gradient descent against scikit-learn on the standardized breast cancer data.

    scikit-learn minimises  C * sum(log-loss) + 0.5 * ||w||^2.  Dividing by C * n gives OUR objective
    (mean log-loss + (l2 / 2) * ||w||^2) with l2 = 1 / (C * n), so the two should agree.
    """
    X, y = load_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, 0.25, seed)
    mu, sigma = standardize_fit(X_tr)
    A, B = (X_tr - mu) / sigma, (X_te - mu) / sigma
    n = len(y_tr)
    ours = LogisticRegression(lr=0.5, steps=steps, l2=1.0 / n).fit(A, y_tr)           # matches C = 1
    ref = sklearn_logistic(1.0, max_iter=10000, tol=1e-10).fit(A, y_tr)
    barely_penalised = sklearn_logistic(1e6, max_iter=10000).fit(A, y_tr)             # almost no penalty
    return {
        "max_coef_difference": float(np.max(np.abs(ours.coef_ - ref.coef_[0]))),
        "label_agreement": float(np.mean(ours.predict(B) == ref.predict(B))),
        "ours_accuracy": accuracy(y_te, ours.predict(B)),
        "sklearn_accuracy": accuracy(y_te, ref.predict(B)),
        "weight_norm_penalised": float(np.linalg.norm(ref.coef_)),
        "weight_norm_barely_penalised": float(np.linalg.norm(barely_penalised.coef_)),
        "accuracy_barely_penalised": accuracy(y_te, barely_penalised.predict(B)),
    }


# ---- plot ----------------------------------------------------------------------------

def plot_overview(out_path) -> Path:
    X, y = make_blobs(200, 2.0, 0)
    m = LogisticRegression(lr=0.5, steps=500).fit(X, y)
    gx, gy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-4, 4, 200))
    prob = m.predict_proba(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    cs = ax1.contourf(gx, gy, prob, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35)
    ax1.contour(gx, gy, prob, levels=[0.5], colors="black", linewidths=2)
    ax1.scatter(*X[y == 0].T, color="#4c72b0", label="class 0", edgecolor="white")
    ax1.scatter(*X[y == 1].T, color="#c44e52", label="class 1", edgecolor="white")
    fig.colorbar(cs, ax=ax1, label="P(class 1)")
    ax1.set_title("Decision boundary: where the probability is 0.5")
    ax1.legend(loc="upper left")
    res = scaling_experiment(300)
    for name, color in (("raw", "#c44e52"), ("standardized", "#4c72b0")):
        ax2.plot(res[name]["history"], label=name, color=color)
    ax2.set_xlabel("gradient descent step")
    ax2.set_ylabel("log-loss on training data")
    ax2.set_title("Breast cancer data: scaling the features")
    ax2.legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    X, y = make_blobs(200, 2.0, 0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, 0.25, 0)
    m = LogisticRegression(lr=0.5, steps=500).fit(X_tr, y_tr)
    print("Two overlapping clouds (2-D, synthetic)")
    print(f"  weights {m.coef_.round(3).tolist()}, bias {m.intercept_:.3f}")
    print(f"  test accuracy {accuracy(y_te, m.predict(X_te)):.3f}   log-loss {log_loss(y_te, m.predict_proba(X_te)):.3f}")
    print("  first 3 test probabilities:", m.predict_proba(X_te[:3]).round(3).tolist(), "labels:", y_te[:3].tolist())

    Xc, yc = load_cancer()
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, 0.25, 0)
    mu, sigma = standardize_fit(Xc_tr)
    cancer = LogisticRegression(lr=0.1, steps=500).fit((Xc_tr - mu) / sigma, yc_tr)
    acc = accuracy(yc_te, cancer.predict((Xc_te - mu) / sigma))
    print(f"\nBreast cancer data: {len(Xc)} tumours, {Xc.shape[1]} features")
    print(f"  test accuracy {acc:.3f}   (always guessing the majority class: {max(yc_te.mean(), 1 - yc_te.mean()):.3f})")

    print("\nBreak it #1: forgetting to scale the features (500 steps, learning rate 0.1)")
    res = scaling_experiment()
    for name, r in res.items():
        print(f"  {name:<13} final training loss {r['final_loss']:>8.4f}   test accuracy {r['test_accuracy']:.3f}")

    print("\nBreak it #2: perfectly separable data (4 points). Does training ever finish?")
    print("     steps   |w| no penalty    loss       |w| with penalty (l2=0.1)")
    for steps, norm_plain, loss, norm_pen, _ in separable_experiment((100, 1000, 10000, 100000)):
        print(f"  {steps:>8}   {norm_plain:>12.3f}   {loss:.6f}   {norm_pen:>10.3f}")

    print("\nUse it: scikit-learn on the standardized breast cancer data")
    c = compare_with_sklearn()
    print(f"  our l2 = 1/(C*n) vs sklearn C=1: largest coefficient difference {c['max_coef_difference']:.5f}")
    print(f"  label agreement {c['label_agreement']:.3f}   accuracy: ours {c['ours_accuracy']:.3f}, sklearn {c['sklearn_accuracy']:.3f}")
    print(f"  sklearn with almost no penalty (C=1e6): |w| = {c['weight_norm_barely_penalised']:.0f} "
          f"(vs {c['weight_norm_penalised']:.1f}), test accuracy {c['accuracy_barely_penalised']:.3f}")

    plot_overview(IMAGES / "overview.png")
    print("\nsaved:", (IMAGES / "overview.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
