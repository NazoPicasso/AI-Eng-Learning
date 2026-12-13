"""Phase 2 / Lesson 07 - your first end-to-end machine learning pipeline, with honest evaluation.

The recipe: lock away a test set, build a baseline, choose between models using ONLY the
training data (cross-validation), refit the winner, and look at the test set exactly once.

Run from the repository root:
    python docs/phases/02-classical-ml/07-first-ml-pipeline/code/pipeline_demo.py
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402  (only used to LOAD data)

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"
OUTPUTS = LESSON_DIR / "outputs"


# ---- 1. data and the split -----------------------------------------------------------

def load_data():
    """Breast cancer measurements. Labels are flipped so 1 = MALIGNANT, the class we must not miss."""
    d = load_breast_cancer()
    return d.data.astype(float), (1 - d.target).astype(int), list(d.feature_names)


def stratified_split(y, test_fraction: float = 0.25, seed: int = 0):
    """Shuffle within each class so both parts keep the class balance. Returns (train_idx, test_idx)."""
    y = np.asarray(y)
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    train, test = [], []
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        n_test = int(round(len(idx) * test_fraction))
        test.append(idx[:n_test])
        train.append(idx[n_test:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


# ---- 2. preprocessing that cannot leak -----------------------------------------------

class Standardizer:
    """Learns mean and spread from the rows it is FITTED on, and applies those same numbers to everything."""

    def fit(self, X) -> "Standardizer":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)        # a constant column becomes zeros, not NaN
        return self

    def transform(self, X) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)


# ---- 3. models: a baseline, a simple one, a standard one -----------------------------

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


class MajorityClassifier:
    """The baseline: always predict the most common training class."""

    def fit(self, X, y):
        vals, counts = np.unique(y, return_counts=True)
        self.label_ = int(vals[np.argmax(counts)])
        return self

    def scores(self, X):
        return np.full(len(X), float(self.label_))

    def predict(self, X):
        return np.full(len(X), self.label_)


class NearestCentroid:
    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.centroids_ = np.array([X[y == c].mean(axis=0) for c in (0, 1)])
        return self

    def scores(self, X):
        d = np.linalg.norm(np.asarray(X, float)[:, None, :] - self.centroids_[None], axis=2)
        return d[:, 0] - d[:, 1]                          # higher = closer to the positive class

    def predict(self, X):
        return (self.scores(X) > 0).astype(int)


class LogisticRegression:
    """Gradient-descent logistic regression with an L2 penalty (see lesson 03)."""

    def __init__(self, l2: float = 0.0, lr: float = 0.5, steps: int = 500):
        self.l2, self.lr, self.steps = l2, lr, steps

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        w, b = np.zeros(X.shape[1]), 0.0
        for _ in range(self.steps):
            dz = sigmoid(X @ w + b) - y
            w = w - self.lr * (X.T @ dz / len(y) + self.l2 * w)
            b = b - self.lr * dz.mean()
        self.coef_, self.intercept_ = w, float(b)
        return self

    def scores(self, X):
        return sigmoid(np.asarray(X, float) @ self.coef_ + self.intercept_)

    def predict(self, X):
        return (self.scores(X) >= 0.5).astype(int)


class Pipeline:
    """Standardizer followed by a model. fit() learns EVERYTHING from the rows it is given and nothing else."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.scaler_ = Standardizer().fit(X)
        self.model.fit(self.scaler_.transform(X), y)
        return self

    def scores(self, X):
        return self.model.scores(self.scaler_.transform(X))

    def predict(self, X):
        return self.model.predict(self.scaler_.transform(X))


CANDIDATES = {
    "majority baseline": lambda: Pipeline(MajorityClassifier()),
    "nearest centroid": lambda: Pipeline(NearestCentroid()),
    "logistic, no penalty": lambda: Pipeline(LogisticRegression(l2=0.0)),
    "logistic, l2 = 0.01": lambda: Pipeline(LogisticRegression(l2=0.01)),
    "logistic, l2 = 0.1": lambda: Pipeline(LogisticRegression(l2=0.1)),
}


# ---- 4. metrics -----------------------------------------------------------------------

def confusion(y_true, y_pred) -> dict:
    t, p = np.asarray(y_true) == 1, np.asarray(y_pred) == 1
    return {"tp": int(np.sum(t & p)), "fp": int(np.sum(~t & p)), "tn": int(np.sum(~t & ~p)), "fn": int(np.sum(t & ~p))}


def metrics(y_true, y_pred) -> dict:
    c = confusion(y_true, y_pred)
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
            "precision": prec, "recall": rec, "f1": f1, **c}


def roc_auc(y_true, scores) -> float:
    """Probability that a random positive outscores a random negative (ties count half)."""
    y, s = np.asarray(y_true).astype(int), np.asarray(scores, dtype=float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0     # ranks 1..n, ties share their average rank
    ranks = avg_rank[inverse]
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ---- 5. choosing a model with the TRAINING data only ---------------------------------

def stratified_folds(y, k: int = 5, seed: int = 0):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    offset = 0
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        fold_of[idx] = (np.arange(len(idx)) + offset) % k
        offset += len(idx)
    everything = np.arange(len(y))
    return [(everything[fold_of != i], everything[fold_of == i]) for i in range(k)]


def cv_f1_scores(make_model, X, y, k: int = 5, seed: int = 0) -> list:
    X, y = np.asarray(X, float), np.asarray(y)
    return [metrics(y[te], make_model().fit(X[tr], y[tr]).predict(X[te]))["f1"] for tr, te in stratified_folds(y, k, seed)]


def select_model(X_train, y_train, candidates=CANDIDATES, k: int = 5, seed: int = 0):
    """Return (best name, {name: (mean cv f1, std)}). It is given ONLY training data, so it cannot peek."""
    table = {}
    for name, make in candidates.items():
        s = cv_f1_scores(make, X_train, y_train, k, seed)
        table[name] = (float(np.mean(s)), float(np.std(s)))
    best = max(table, key=lambda n: table[n][0])
    return best, table


def run_experiment(seed: int = 0, test_fraction: float = 0.25, k: int = 5) -> dict:
    X, y, _ = load_data()
    tr, te = stratified_split(y, test_fraction, seed)
    X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]

    baseline = CANDIDATES["majority baseline"]().fit(X_tr, y_tr)
    best, table = select_model(X_tr, y_tr, k=k, seed=seed)           # no test data in sight
    final = CANDIDATES[best]().fit(X_tr, y_tr)                        # refit the winner on all training data

    # The ONE look at the test set.
    result = {
        "seed": seed,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "malignant_fraction_train": float(y_tr.mean()), "malignant_fraction_test": float(y_te.mean()),
        "cv_f1_by_model": {n: {"mean": m, "std": s} for n, (m, s) in table.items()},
        "selected_model": best,
        "baseline_test_accuracy": float(np.mean(baseline.predict(X_te) == y_te)),
        "test": metrics(y_te, final.predict(X_te)),
        "test_auc": roc_auc(y_te, final.scores(X_te)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    return result


def save_report(result: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return path


def sklearn_comparison(seed: int = 0) -> dict:
    """The same split and the same recipe with scikit-learn's Pipeline, StandardScaler and LogisticRegression."""
    from sklearn.linear_model import LogisticRegression as SkLogReg
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, _ = load_data()
    tr, te = stratified_split(y, 0.25, seed)
    model = make_pipeline(StandardScaler(), SkLogReg(max_iter=1000)).fit(X[tr], y[tr])
    m = metrics(y[te], model.predict(X[te]))
    return {"accuracy": m["accuracy"], "recall": m["recall"], "f1": m["f1"],
            "auc": float(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))}


# ---- 6. ways the evaluation goes wrong -----------------------------------------------

def winners_curse(n_models: int = 50, n_test: int = 60, n_repeats: int = 300, seed: int = 0):
    """Every 'model' here is a coin flip, so each one is truly 50% accurate.

    Peeking: score all of them on the test set and report the best one's score.
    Returns (mean best accuracy, all the best accuracies).
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=(n_repeats, 1, n_test))
    guesses = rng.integers(0, 2, size=(n_repeats, n_models, n_test))
    best = (guesses == y).mean(axis=2).max(axis=1)
    return float(best.mean()), best


def duplicate_leak_demo(n: int = 200, d: int = 20, seed: int = 0) -> dict:
    """Random features, random labels: no model can truly beat 50%. A 1-nearest-neighbour memoriser can
    still score well if some 'test' rows are secretly copies of training rows."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(n, d)), rng.integers(0, 2, n)
    half = n // 2
    X_tr, y_tr = X[:half], y[:half]
    X_clean, y_clean = X[half:], y[half:]
    X_leaky = np.vstack([X_clean[: half // 2], X_tr[: half // 2]])
    y_leaky = np.concatenate([y_clean[: half // 2], y_tr[: half // 2]])

    def one_nn(Xq):
        dist = np.linalg.norm(Xq[:, None, :] - X_tr[None], axis=2)
        return y_tr[dist.argmin(axis=1)]

    return {"clean_test_accuracy": float(np.mean(one_nn(X_clean) == y_clean)),
            "leaky_test_accuracy": float(np.mean(one_nn(X_leaky) == y_leaky))}


def accuracy_over_seeds(n_seeds: int = 20) -> dict:
    """Run the whole pipeline on many different splits. The headline number is a distribution."""
    runs = [run_experiment(s) for s in range(n_seeds)]
    f1 = np.array([r["test"]["f1"] for r in runs])
    rec = np.array([r["test"]["recall"] for r in runs])
    return {"f1": f1, "recall": rec, "selected": [r["selected_model"] for r in runs]}


# ---- plot ----------------------------------------------------------------------------

def plot_overview(out_path) -> Path:
    r = run_experiment(0)
    mean_best, best = winners_curse()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))
    names = list(r["cv_f1_by_model"])
    means = [r["cv_f1_by_model"][n]["mean"] for n in names]
    stds = [r["cv_f1_by_model"][n]["std"] for n in names]
    colors = ["#c44e52" if n == r["selected_model"] else "#8fb0d9" for n in names]
    ax1.barh(range(len(names)), means, xerr=stds, color=colors)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=8)
    ax1.set_xlabel("cross-validated F1 (training data only)")
    ax1.set_title("Choosing a model without touching the test set")
    t = r["test"]
    cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    ax2.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax2.text(j, i, str(v), ha="center", va="center", fontsize=16, color="white" if v > cm.max() / 2 else "black")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["predicted\nbenign", "predicted\nmalignant"])
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["actually\nbenign", "actually\nmalignant"])
    ax2.set_title(f"One look at the test set (recall {t['recall']:.2f})")
    ax3.hist(best, bins=12, color="#8fb0d9", edgecolor="white")
    ax3.axvline(0.5, color="black", ls="--", label="true accuracy of every model: 0.5")
    ax3.axvline(mean_best, color="#c44e52", lw=2, label=f"average 'best' score: {mean_best:.2f}")
    ax3.set_xlabel("best test accuracy among 50 useless models")
    ax3.set_title("Peeking at the test set: the winner's curse")
    ax3.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main() -> None:
    X, y, _ = load_data()
    tr, te = stratified_split(y, 0.25, 0)
    print(f"{len(y)} tumours, {X.shape[1]} features, {y.sum()} malignant ({y.mean():.1%})")
    print(f"split: {len(tr)} train / {len(te)} test; malignant share train {y[tr].mean():.3f}, test {y[te].mean():.3f}\n")

    r = run_experiment(0)
    print("Step 1: choose a model with 5-fold cross-validation on the TRAINING data only")
    print(f"  {'model':<22} {'cv F1 mean':>10} {'std':>7}")
    for name, v in r["cv_f1_by_model"].items():
        flag = "  <- selected" if name == r["selected_model"] else ""
        print(f"  {name:<22} {v['mean']:>10.3f} {v['std']:>7.3f}{flag}")

    t = r["test"]
    print(f"\nStep 2: one look at the test set with '{r['selected_model']}'")
    print(f"  baseline (always benign) accuracy : {r['baseline_test_accuracy']:.3f}")
    print(f"  accuracy {t['accuracy']:.3f}   precision {t['precision']:.3f}   recall {t['recall']:.3f}   "
          f"F1 {t['f1']:.3f}   AUC {r['test_auc']:.3f}")
    print(f"  confusion: tp={t['tp']} fp={t['fp']} tn={t['tn']} fn={t['fn']}  (fn = malignant tumours we missed)")

    sk = sklearn_comparison(0)
    print("\nUse it: scikit-learn's Pipeline(StandardScaler, LogisticRegression) on the same split")
    print(f"  accuracy {sk['accuracy']:.3f}   recall {sk['recall']:.3f}   F1 {sk['f1']:.3f}   AUC {sk['auc']:.3f}")

    mean_best, best = winners_curse()
    print("\nBreak it #1: choosing among many models by their TEST score (50 coin-flip models, 60 test cases)")
    print(f"  every model truly scores 0.500; the best of 50 scores {mean_best:.3f} on average (up to {best.max():.2f})")

    d = duplicate_leak_demo()
    print("\nBreak it #2: test rows that are secretly copies of training rows (pure noise, 1-nearest-neighbour)")
    print(f"  honest test set      : accuracy {d['clean_test_accuracy']:.3f}")
    print(f"  half the rows leaked : accuracy {d['leaky_test_accuracy']:.3f}")

    s = accuracy_over_seeds(20)
    print("\nBreak it #3: the same pipeline on 20 different random splits")
    print(f"  test F1     : mean {s['f1'].mean():.3f}, min {s['f1'].min():.3f}, max {s['f1'].max():.3f}")
    print(f"  test recall : mean {s['recall'].mean():.3f}, min {s['recall'].min():.3f}, max {s['recall'].max():.3f}")

    path = save_report(r, OUTPUTS / "report.json")
    plot_overview(IMAGES / "overview.png")
    print("\nsaved:", path.relative_to(LESSON_DIR.parents[3]), "and", (IMAGES / "overview.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
