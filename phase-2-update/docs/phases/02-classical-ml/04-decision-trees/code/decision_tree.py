"""Phase 2 / Lesson 04 - decision trees from scratch.

Run from the repository root:
    python docs/phases/02-classical-ml/04-decision-trees/code/decision_tree.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import load_breast_cancer, load_iris  # noqa: E402  (only used to LOAD data)

LESSON_DIR = Path(__file__).resolve().parent.parent
IMAGES = LESSON_DIR / "images"


# ---- impurity: how mixed is a group? --------------------------------------------------

def gini_from_counts(counts) -> float:
    """Gini impurity = 1 - sum(p_k^2). 0 means pure (one class); 0.5 is the worst for two classes."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    return 0.0 if total == 0 else float(1.0 - np.sum((counts / total) ** 2))


def gini(y) -> float:
    _, counts = np.unique(np.asarray(y), return_counts=True)
    return gini_from_counts(counts)


def best_split(X, y_idx, n_classes: int, min_samples_leaf: int = 1):
    """Try every feature and every cut point; return (feature, threshold, gain) of the best.

    gain = parent impurity - weighted impurity of the two children. None if no valid split exists.
    """
    n, d = X.shape
    onehot = np.eye(n_classes)[y_idx]
    total = onehot.sum(axis=0)
    parent = gini_from_counts(total)
    best = None
    for f in range(d):
        order = np.argsort(X[:, f], kind="stable")
        xs = X[order, f]
        left = np.cumsum(onehot[order], axis=0)[:-1]          # class counts left of each cut point
        n_left = np.arange(1, n)
        n_right = n - n_left
        right = total - left
        valid = (xs[:-1] != xs[1:]) & (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
        if not valid.any():
            continue
        g_left = 1.0 - np.sum((left / n_left[:, None]) ** 2, axis=1)
        g_right = 1.0 - np.sum((right / n_right[:, None]) ** 2, axis=1)
        weighted = np.where(valid, (n_left * g_left + n_right * g_right) / n, np.inf)
        i = int(np.argmin(weighted))
        gain = parent - float(weighted[i])
        if best is None or gain > best[2] + 1e-12:
            threshold = (xs[i] + xs[i + 1]) / 2.0
            if threshold >= xs[i + 1]:                          # neighbours so close the midpoint rounds up
                threshold = xs[i]
            best = (f, float(threshold), gain)
    return best


@dataclass
class Node:
    counts: np.ndarray
    n: int
    impurity: float
    feature: int = -1
    threshold: float = 0.0
    gain: float = 0.0
    left: Optional["Node"] = None
    right: Optional["Node"] = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


class DecisionTreeClassifier:
    """Greedy, top-down classification tree using Gini impurity.

    max_depth        : stop growing below this depth (None = no limit)
    min_samples_split: do not split a group smaller than this
    min_samples_leaf : every leaf must keep at least this many examples
    """

    def __init__(self, max_depth: Optional[int] = None, min_samples_split: int = 2, min_samples_leaf: int = 1):
        self.max_depth, self.min_samples_split, self.min_samples_leaf = max_depth, min_samples_split, min_samples_leaf

    def fit(self, X, y, feature_names=None) -> "DecisionTreeClassifier":
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D with one row per label")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_ = X.shape[1]
        self.feature_names_ = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(X.shape[1])]
        self._n_train = len(y)
        self._importance = np.zeros(self.n_features_)
        self.root_ = self._build(X, y_idx, 0)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        return self

    def _build(self, X, y_idx, depth: int) -> Node:
        counts = np.bincount(y_idx, minlength=len(self.classes_))
        node = Node(counts=counts, n=len(y_idx), impurity=gini_from_counts(counts))
        if (node.impurity == 0 or len(y_idx) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        split = best_split(X, y_idx, len(self.classes_), self.min_samples_leaf)
        if split is None or split[2] <= 1e-12:
            return node
        node.feature, node.threshold, node.gain = split
        mask = X[:, node.feature] <= node.threshold
        node.left = self._build(X[mask], y_idx[mask], depth + 1)
        node.right = self._build(X[~mask], y_idx[~mask], depth + 1)
        self._importance[node.feature] += node.n / self._n_train * node.gain
        return node

    def _leaf(self, row) -> Node:
        node = self.root_
        while not node.is_leaf:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = []
        for row in X:
            c = self._leaf(row).counts
            out.append(c / c.sum())
        return np.array(out)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def depth_(self) -> int:
        def depth(node):
            return 0 if node.is_leaf else 1 + max(depth(node.left), depth(node.right))
        return depth(self.root_)

    @property
    def n_leaves_(self) -> int:
        def leaves(node):
            return 1 if node.is_leaf else leaves(node.left) + leaves(node.right)
        return leaves(self.root_)

    def export_text(self, class_names=None) -> str:
        """The tree as indented if/else rules."""
        names = list(class_names) if class_names is not None else [str(c) for c in self.classes_]
        lines: list[str] = []

        def walk(node, indent):
            pad = "|   " * indent
            if node.is_leaf:
                lines.append(f"{pad}|--- class: {names[int(np.argmax(node.counts))]}   (n={node.n})")
                return
            name = self.feature_names_[node.feature]
            lines.append(f"{pad}|--- {name} <= {node.threshold:.2f}")
            walk(node.left, indent + 1)
            lines.append(f"{pad}|--- {name} >  {node.threshold:.2f}")
            walk(node.right, indent + 1)

        walk(self.root_, 0)
        return "\n".join(lines)


# ---- data helpers --------------------------------------------------------------------

def accuracy(y, pred) -> float:
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def train_test_split(X, y, test_fraction: float = 0.25, seed: int = 0):
    idx = np.random.default_rng(seed).permutation(len(X))
    n_test = int(round(len(X) * test_fraction))
    te, tr = idx[:n_test], idx[n_test:]
    return X[tr], X[te], y[tr], y[te]


def load_iris_data():
    d = load_iris()
    return d.data.astype(float), d.target, list(d.feature_names), list(d.target_names)


def load_cancer_data():
    d = load_breast_cancer()
    return d.data.astype(float), d.target, list(d.feature_names)


# ---- experiments ---------------------------------------------------------------------

def depth_sweep(depths=(1, 2, 3, 4, 5, 6, 8, None), seed: int = 0) -> list:
    """(max_depth, train accuracy, test accuracy, leaves, actual depth) on the breast cancer data."""
    X, y, _ = load_cancer_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, 0.25, seed)
    rows = []
    for d in depths:
        t = DecisionTreeClassifier(max_depth=d).fit(X_tr, y_tr)
        rows.append((d, accuracy(y_tr, t.predict(X_tr)), accuracy(y_te, t.predict(X_te)), t.n_leaves_, t.depth_))
    return rows


def instability_demo(n_drop: int = 10, n_repeats: int = 5, seed: int = 0) -> list:
    """Retrain after deleting a few random training rows. Returns
    [(root feature, root threshold, leaves, % of test predictions that changed), ...]; the first row is the baseline."""
    X, y, names = load_cancer_data()
    X_tr, X_te, y_tr, _ = train_test_split(X, y, 0.25, seed)
    base = DecisionTreeClassifier(max_depth=4).fit(X_tr, y_tr, names)
    base_pred = base.predict(X_te)
    rows = [(names[base.root_.feature], base.root_.threshold, base.n_leaves_, 0.0)]
    rng = np.random.default_rng(seed + 1)
    for _ in range(n_repeats):
        keep = np.sort(rng.choice(len(y_tr), len(y_tr) - n_drop, replace=False))
        t = DecisionTreeClassifier(max_depth=4).fit(X_tr[keep], y_tr[keep], names)
        rows.append((names[t.root_.feature], t.root_.threshold, t.n_leaves_, float(np.mean(t.predict(X_te) != base_pred))))
    return rows


def diagonal_demo(depths=(1, 2, 4, 8, 12), seed: int = 0) -> list:
    """Noise-free data where the true rule is the diagonal line x0 + x1 > 0. Returns (depth, test accuracy, leaves)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(2000, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    X_tr, X_te, y_tr, y_te = X[:1000], X[1000:], y[:1000], y[1000:]
    rows = []
    for d in depths:
        t = DecisionTreeClassifier(max_depth=d).fit(X_tr, y_tr)
        rows.append((d, accuracy(y_te, t.predict(X_te)), t.n_leaves_))
    return rows


# ---- plot ----------------------------------------------------------------------------

def plot_overview(out_path) -> Path:
    X, y, names, classes = load_iris_data()
    cols = [2, 3]                                     # petal length and petal width
    tree = DecisionTreeClassifier(max_depth=3).fit(X[:, cols], y, [names[c] for c in cols])
    gx, gy = np.meshgrid(np.linspace(0.8, 7.2, 300), np.linspace(0, 2.7, 300))
    zz = tree.predict(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.contourf(gx, gy, zz, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#cfe0f3", "#fbe3c8", "#d5ecd0"])
    for k, color in enumerate(["#4c72b0", "#dd8452", "#55a868"]):
        ax1.scatter(X[y == k, 2], X[y == k, 3], color=color, edgecolor="white", label=classes[k])
    ax1.set_xlabel("petal length (cm)")
    ax1.set_ylabel("petal width (cm)")
    ax1.set_title("A depth-3 tree cuts the plane into rectangles")
    ax1.legend(loc="upper left")
    rows = depth_sweep(depths=tuple(range(1, 11)) + (None,))
    xs = [r[0] if r[0] is not None else 11 for r in rows]
    ax2.plot(xs, [r[1] for r in rows], "o-", label="training accuracy", color="#4c72b0")
    ax2.plot(xs, [r[2] for r in rows], "s-", label="test accuracy", color="#dd8452")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(r[0]) if r[0] is not None else "none" for r in rows])
    ax2.set_xlabel("max_depth")
    ax2.set_ylabel("accuracy")
    ax2.set_title("Breast cancer data: deeper is not better")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    print("Gini impurity examples")
    for label, group in (("pure group [1,1,1,1]", [1, 1, 1, 1]), ("half and half [0,0,1,1]", [0, 0, 1, 1]),
                         ("three to one [0,0,0,1]", [0, 0, 0, 1])):
        print(f"  {label:<26} {gini(group):.3f}")

    X, y, names, classes = load_iris_data()
    tree = DecisionTreeClassifier(max_depth=2).fit(X, y, names)
    print("\nIris flowers (150, 4 measurements), a tree with max_depth=2:")
    print(tree.export_text(classes))
    print(f"  training accuracy {accuracy(y, tree.predict(X)):.3f}")
    imp = tree.feature_importances_
    print("  feature importances:", {n.replace(' (cm)', ''): round(float(v), 3) for n, v in zip(names, imp)})

    print("\nBreak it #1: growing the tree as deep as it will go (breast cancer data, 75/25 split)")
    print("  max_depth   leaves   train accuracy   test accuracy")
    for d, tr, te, leaves, _ in depth_sweep():
        print(f"  {str(d):>9}   {leaves:>6}   {tr:>14.3f}   {te:>13.3f}")

    n_train = len(train_test_split(*load_cancer_data()[:2], 0.25, 0)[2])
    print(f"\nBreak it #2: delete 10 of the {n_train} training rows and refit (depth-4 trees)")
    print("  root feature (and cut)                   leaves   test predictions that changed")
    for i, (feat, thr, leaves, changed) in enumerate(instability_demo()):
        label = "baseline" if i == 0 else f"drop #{i}"
        print(f"  {label:<9} {feat:<22} <= {thr:>8.3f}   {leaves:>3}   {changed * 100:>6.1f}%")

    print("\nBreak it #3: a diagonal boundary (true rule: x0 + x1 > 0, no noise)")
    print("  max_depth   leaves   test accuracy")
    for d, acc, leaves in diagonal_demo():
        print(f"  {d:>9}   {leaves:>6}   {acc:>13.3f}")
    print("  (a straight diagonal line would score 1.000 with two numbers)")

    plot_overview(IMAGES / "overview.png")
    print("\nsaved:", (IMAGES / "overview.png").relative_to(LESSON_DIR.parents[3]))


if __name__ == "__main__":
    main()
