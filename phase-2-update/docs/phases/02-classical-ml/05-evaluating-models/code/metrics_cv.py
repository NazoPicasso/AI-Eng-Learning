"""Phase 2 / Lesson 05 - evaluating models: metrics, ROC/AUC, cross-validation, and leakage.

Run from the repository root:
    python docs/phases/02-classical-ml/05-evaluating-models/code/metrics_cv.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402  (only used to LOAD data)

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"


# ---- classification metrics ----------------------------------------------------------

def confusion_counts(y_true, y_pred, positive=1) -> dict:
    """True/false positives and negatives, treating `positive` as the class we care about."""
    t = np.asarray(y_true) == positive
    p = np.asarray(y_pred) == positive
    return {"tp": int(np.sum(t & p)), "fp": int(np.sum(~t & p)), "tn": int(np.sum(~t & ~p)), "fn": int(np.sum(t & ~p))}


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0        # convention: 0 when there is nothing to divide by


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision(y_true, y_pred, positive=1) -> float:
    """Of everything flagged positive, what fraction really was?"""
    c = confusion_counts(y_true, y_pred, positive)
    return _div(c["tp"], c["tp"] + c["fp"])


def recall(y_true, y_pred, positive=1) -> float:
    """Of everything that really was positive, what fraction did we catch?"""
    c = confusion_counts(y_true, y_pred, positive)
    return _div(c["tp"], c["tp"] + c["fn"])


def specificity(y_true, y_pred, positive=1) -> float:
    """Of everything that really was negative, what fraction did we correctly leave alone?"""
    c = confusion_counts(y_true, y_pred, positive)
    return _div(c["tn"], c["tn"] + c["fp"])


def f1_score(y_true, y_pred, positive=1) -> float:
    """Harmonic mean of precision and recall: high only when BOTH are high."""
    p, r = precision(y_true, y_pred, positive), recall(y_true, y_pred, positive)
    return _div(2 * p * r, p + r)


# ---- ROC curve and AUC ---------------------------------------------------------------

def roc_curve(y_true, scores):
    """False-positive rate and true-positive rate at every distinct score threshold."""
    y, s = np.asarray(y_true).astype(int), np.asarray(scores, dtype=float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC needs both classes to be present")
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    last_of_each_score = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]     # ties move together
    return np.r_[0.0, fps[last_of_each_score] / n_neg], np.r_[0.0, tps[last_of_each_score] / n_pos]


def auc(fpr, tpr) -> float:
    """Area under a curve by the trapezoid rule."""
    fpr, tpr = np.asarray(fpr), np.asarray(tpr)
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


def roc_auc_score(y_true, scores) -> float:
    """Probability that a random positive gets a higher score than a random negative."""
    return auc(*roc_curve(y_true, scores))


# ---- cross-validation ----------------------------------------------------------------

def kfold_indices(n: int, k: int = 5, seed: int = 0):
    """Split n examples into k folds. Returns [(train_idx, test_idx), ...]; each example is tested exactly once."""
    if not 2 <= k <= n:
        raise ValueError("need 2 <= k <= n")
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    return [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]) for i in range(k)]


def stratified_kfold_indices(y, k: int = 5, seed: int = 0):
    """Like kfold_indices, but every fold keeps (about) the same class proportions as the whole."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(y), dtype=int)
    offset = 0
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        assignment[idx] = (np.arange(len(idx)) + offset) % k           # deal round-robin
        offset += len(idx)
    all_idx = np.arange(len(y))
    return [(all_idx[assignment != i], all_idx[assignment == i]) for i in range(k)]


def cross_val_scores(make_model: Callable, X, y, k: int = 5, metric: Callable = accuracy,
                     seed: int = 0, stratified: bool = True) -> list:
    """Train a FRESH model on each training part, score it on the held-out part. Returns k scores."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    folds = stratified_kfold_indices(y, k, seed) if stratified else kfold_indices(len(y), k, seed)
    scores = []
    for tr, te in folds:
        model = make_model().fit(X[tr], y[tr])
        scores.append(metric(y[te], model.predict(X[te])))
    return scores


# ---- small models used for the experiments -------------------------------------------

class MajorityClassifier:
    """Always predicts the most common training class. The baseline to beat."""

    def fit(self, X, y):
        vals, counts = np.unique(y, return_counts=True)
        self.label_ = vals[np.argmax(counts)]
        return self

    def predict(self, X):
        return np.full(len(X), self.label_)


class NearestCentroid:
    """Predict the class whose training average is closest. Binary labels 0 and 1."""

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.centroids_ = np.array([X[y == c].mean(axis=0) for c in (0, 1)])
        return self

    def decision_scores(self, X):
        """Higher = more like class 1: (distance to class 0's centroid) - (distance to class 1's)."""
        d = np.linalg.norm(np.asarray(X, float)[:, None, :] - self.centroids_[None], axis=2)
        return d[:, 0] - d[:, 1]

    def predict(self, X, threshold: float = 0.0):
        return (self.decision_scores(X) > threshold).astype(int)


class StandardizedCentroid(NearestCentroid):
    """Standardize using ONLY the training rows, then classify. Preprocessing belongs inside the fold."""

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu_, self.sigma_ = X.mean(axis=0), np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
        return super().fit((X - self.mu_) / self.sigma_, y)

    def decision_scores(self, X):
        return super().decision_scores((np.asarray(X, float) - self.mu_) / self.sigma_)


def select_top_k(X, y, k: int) -> np.ndarray:
    """Indices of the k features most correlated (in absolute value) with the labels."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    corr = np.abs(Xc.T @ yc) / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc) + 1e-12)
    return np.argsort(-corr)[:k]


class SelectThenCentroid(NearestCentroid):
    """Pick the k best features from the training rows only, then classify."""

    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, X, y):
        self.keep_ = select_top_k(X, y, self.k)
        return super().fit(np.asarray(X, float)[:, self.keep_], y)

    def decision_scores(self, X):
        return super().decision_scores(np.asarray(X, float)[:, self.keep_])


# ---- data and experiments ------------------------------------------------------------

def load_cancer_malignant():
    """Breast cancer data with labels flipped so 1 = MALIGNANT, the class we want to catch."""
    d = load_breast_cancer()
    return d.data.astype(float), (1 - d.target).astype(int)


def imbalanced_demo(n: int = 1000, positive_rate: float = 0.01, seed: int = 0) -> dict:
    """A rare event. 'Always say no' scores brilliantly on accuracy and catches nothing."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < positive_rate).astype(int)
    always_no = np.zeros(n, dtype=int)
    flagged = np.where(y == 1, rng.random(n) < 0.8, rng.random(n) < 0.04).astype(int)   # a model with real skill
    out = {}
    for name, pred in (("always says no", always_no), ("flags 80% of cases, 4% false alarms", flagged)):
        out[name] = {"accuracy": accuracy(y, pred), "precision": precision(y, pred), "recall": recall(y, pred),
                     "f1": f1_score(y, pred), "positives": int(y.sum())}
    return out


def threshold_sweep(thresholds=(-3.0, -1.0, 0.0, 1.0, 3.0), seed: int = 0) -> list:
    """Precision and recall for malignant tumours as the decision threshold moves."""
    X, y = load_cancer_malignant()
    idx = np.random.default_rng(seed).permutation(len(y))
    te, tr = idx[:142], idx[142:]
    model = StandardizedCentroid().fit(X[tr], y[tr])
    scores = model.decision_scores(X[te])
    return [(t, precision(y[te], (scores > t).astype(int)), recall(y[te], (scores > t).astype(int)),
             int((scores > t).sum())) for t in thresholds]


def single_split_vs_cv(n_splits: int = 30, k: int = 5):
    """Test accuracy from many different random splits, next to one 5-fold cross-validation."""
    X, y = load_cancer_malignant()
    singles = []
    for seed in range(n_splits):
        idx = np.random.default_rng(seed).permutation(len(y))
        te, tr = idx[:142], idx[142:]
        singles.append(accuracy(y[te], StandardizedCentroid().fit(X[tr], y[tr]).predict(X[te])))
    cv = cross_val_scores(StandardizedCentroid, X, y, k=k, seed=0)
    return np.array(singles), np.array(cv)


def leakage_demo(n: int = 50, d: int = 1000, k: int = 10, n_repeats: int = 10, seed: int = 0):
    """Pure noise: random features, random labels, so the honest answer is about 50%.

    leaky : pick the k best-looking features using ALL the rows, THEN cross-validate.
    honest: pick the features inside each training fold only.
    """
    leaky, honest = [], []
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + r)
        X = rng.normal(size=(n, d))
        y = rng.permutation(np.arange(n) % 2)
        keep = select_top_k(X, y, k)
        leaky.append(np.mean(cross_val_scores(NearestCentroid, X[:, keep], y, k=5, seed=r)))
        honest.append(np.mean(cross_val_scores(lambda: SelectThenCentroid(k), X, y, k=5, seed=r)))
    return float(np.mean(leaky)), float(np.mean(honest))


# ---- plot ----------------------------------------------------------------------------

def plot_overview(out_path) -> Path:
    X, y = load_cancer_malignant()
    idx = np.random.default_rng(0).permutation(len(y))
    te, tr = idx[:142], idx[142:]
    scores = StandardizedCentroid().fit(X[tr], y[tr]).decision_scores(X[te])
    fpr, tpr = roc_curve(y[te], scores)
    singles, cv = single_split_vs_cv()
    leaky, honest = leakage_demo()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3))
    ax1.plot(fpr, tpr, color="#4c72b0", lw=2, label=f"model (AUC = {auc(fpr, tpr):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", label="coin flip (AUC = 0.5)")
    ax1.set_xlabel("false positive rate")
    ax1.set_ylabel("true positive rate (recall)")
    ax1.set_title("ROC curve: every possible threshold")
    ax1.legend(loc="lower right")
    ax2.hist(singles, bins=10, color="#8fb0d9", edgecolor="white")
    ax2.axvline(cv.mean(), color="#c44e52", lw=2, label=f"5-fold CV mean {cv.mean():.3f}")
    ax2.set_xlabel("test accuracy of one random split")
    ax2.set_ylabel("number of splits (of 30)")
    ax2.set_title("One split is one roll of the dice")
    ax2.legend()
    ax3.bar(["leaky\n(select first)", "honest\n(select in fold)"], [leaky, honest], color=["#c44e52", "#4c72b0"])
    ax3.axhline(0.5, color="black", ls="--", label="chance")
    ax3.set_ylim(0, 1)
    ax3.set_ylabel("cross-validated accuracy on pure noise")
    ax3.set_title("Leakage invents skill that does not exist")
    ax3.legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main() -> None:
    y_true = [1, 1, 0, 0, 1, 0, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0, 0, 0]
    print("A tiny confusion matrix", confusion_counts(y_true, y_pred))
    print(f"  accuracy {accuracy(y_true, y_pred):.2f}  precision {precision(y_true, y_pred):.2f}  "
          f"recall {recall(y_true, y_pred):.2f}  specificity {specificity(y_true, y_pred):.2f}  f1 {f1_score(y_true, y_pred):.2f}")

    print("\nBreak it #1: the accuracy paradox (1,000 cases, about 1% positive)")
    for name, m in imbalanced_demo().items():
        print(f"  {name:<38} accuracy {m['accuracy']:.3f}  recall {m['recall']:.2f}  precision {m['precision']:.2f}  "
              f"(positives in data: {m['positives']})")

    print("\nBreak it #2: the threshold is a dial (breast cancer, positive = malignant, 142 test tumours)")
    print("   threshold   flagged   precision   recall")
    for t, p, r, flagged in threshold_sweep():
        print(f"  {t:>9.1f}   {flagged:>7}   {p:>9.3f}   {r:>6.3f}")

    X, y = load_cancer_malignant()
    idx = np.random.default_rng(0).permutation(len(y))
    te, tr = idx[:142], idx[142:]
    model = StandardizedCentroid().fit(X[tr], y[tr])
    print(f"\n  AUC on the test set: {roc_auc_score(y[te], model.decision_scores(X[te])):.3f}")

    singles, cv = single_split_vs_cv()
    print("\nBreak it #3: one split versus cross-validation (nearest centroid, standardized)")
    print(f"  30 random splits : accuracy from {singles.min():.3f} to {singles.max():.3f} (std {singles.std():.3f})")
    print(f"  5-fold CV        : {np.round(cv, 3).tolist()}  mean {cv.mean():.3f}  std {cv.std():.3f}")
    base = cross_val_scores(MajorityClassifier, X, y)
    print(f"  majority-class baseline, 5-fold CV mean: {np.mean(base):.3f}")

    leaky, honest = leakage_demo()
    print("\nBreak it #4: leakage on pure noise (50 rows, 1,000 random features, random labels)")
    print(f"  select 10 features on ALL rows, then cross-validate : accuracy {leaky:.3f}")
    print(f"  select 10 features inside each training fold        : accuracy {honest:.3f}")
    print("  the true accuracy of any model here is 0.5")

    plot_overview(IMAGES / "overview.png")
    print("\nsaved:", (IMAGES / "overview.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
