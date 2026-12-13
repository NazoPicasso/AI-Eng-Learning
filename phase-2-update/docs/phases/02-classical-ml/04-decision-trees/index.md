# 04 · Decision trees

**Time:** ~8 h including the mastery gate · **Prereqs:** [03 Logistic regression](../03-logistic-regression/index.md) · **You'll keep:** `decision_tree.py`, a complete decision-tree classifier built from nothing but sorting and counting, and an intuition for why deep trees memorise

## 1. The problem

Linear models draw one straight boundary and need numeric, well-scaled inputs. Real data is often messier: thresholds ("approve the loan if income is above X *and* debt is below Y"), categories, interactions between features. People already reason this way, as a flowchart of yes/no questions. A **decision tree** learns that flowchart from data.

Trees are also unusually easy to explain. You can print the learned model as a list of if/else rules and show it to a doctor, a customer or a regulator. They need no feature scaling. And they are the building block of the most successful methods on tabular data (random forests and gradient boosting, which you will meet later in your career).

## 2. Intuition

### The tree

At each step, ask one question about one feature: "is `petal length <= 2.45`?" Records answering yes go left, the rest go right. Then ask another question of each group. Stop when a group is pure enough (or some limit is reached) and make it a **leaf** that predicts its majority class.

The learning problem is choosing, at each node, **which feature and which cut point** to ask about.

### Impurity: how mixed is a group?

A good question splits a mixed group into two purer ones. We need a number for "mixed". The **Gini impurity** of a group, with \(p_k\) the fraction of class \(k\), is

\[
G = 1 - \sum_k p_k^2
\]

- A pure group (one class) has \(G = 0\).
- A 50/50 two-class group has \(G = 0.5\), the worst possible for two classes.
- Three of one class and one of another has \(G = 1 - (0.75^2 + 0.25^2) = 0.375\).

### Choosing a split: impurity decrease (gain)

For a candidate question, the two children have impurities \(G_L\) and \(G_R\) and sizes \(n_L\) and \(n_R\). Their **weighted** impurity is \((n_L G_L + n_R G_R)/n\), and the **gain** is how much that is below the parent's impurity. The tree picks the question with the largest gain.

To try every possible cut for a feature, sort the values and consider the midpoint between each pair of neighbouring distinct values. Sorting once and keeping running class counts makes this fast: the code evaluates all cut points of a feature in one vectorised sweep.

### The algorithm is greedy

The procedure, recursive and top-down:

1. If the group is pure, too small, or the tree is at its depth limit, make a leaf.
2. Otherwise find the best split. If it gives no gain, make a leaf.
3. Split the rows and repeat on each half.

It is **greedy**: each split is the best *right now*, with no look-ahead. That is fast, usually good, and not guaranteed optimal.

### Controlling the size

| Setting | Effect |
|---|---|
| `max_depth` | no path from root to leaf longer than this |
| `min_samples_split` | do not split a group smaller than this |
| `min_samples_leaf` | every leaf must keep at least this many examples |

Left unrestricted, a tree keeps splitting until every training example is classified correctly. That is memorisation, as Break it #1 shows. These settings are **hyperparameters**, chosen with validation data, never on the test set.

### Feature importance

Add up, for each feature, the impurity decrease of every split that used it (weighted by how many examples reached that split) and normalise. Features that did the most work get the highest importance. It is a quick way to see what the tree relied on, with the usual caution that it describes the model and not necessarily the world.

## 3. Build it

All the code is in [`code/decision_tree.py`](code/decision_tree.py).

```python
def best_split(X, y_idx, n_classes, min_samples_leaf=1):
    onehot = np.eye(n_classes)[y_idx]
    total, parent = onehot.sum(axis=0), gini_from_counts(onehot.sum(axis=0))
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f], kind="stable")
        left = np.cumsum(onehot[order], axis=0)[:-1]        # class counts left of every cut point
        ...                                                  # vectorised Gini for both sides
```

`best_split` returns `(feature, threshold, gain)` for the best cut, or `None`. It never cuts between two identical values, and it includes a guard for neighbours so close that their midpoint rounds up to the larger one (a bug that is easy to ship and very hard to find). `DecisionTreeClassifier` then builds the tree recursively, predicts by walking each row down to a leaf, can return class probabilities (the fractions in the leaf), and can print itself as text.

The classic iris data (150 flowers, three species, four measurements), with `max_depth=2`:

```text
Iris flowers (150, 4 measurements), a tree with max_depth=2:
|--- petal length (cm) <= 2.45
|   |--- class: setosa   (n=50)
|--- petal length (cm) >  2.45
|   |--- petal width (cm) <= 1.75
|   |   |--- class: versicolor   (n=54)
|   |--- petal width (cm) >  1.75
|   |   |--- class: virginica   (n=46)
  training accuracy 0.960
  feature importances: {'sepal length': 0.0, 'sepal width': 0.0, 'petal length': 0.562, 'petal width': 0.438}
```

The first question separates one species (setosa) perfectly, and the second splits the remaining two. Gini examples for reference:

```text
Gini impurity examples
  pure group [1,1,1,1]       0.000
  half and half [0,0,1,1]    0.500
  three to one [0,0,0,1]     0.375
```

![Left: iris flowers plotted by petal length and petal width, background coloured in three rectangles by a depth-3 tree. Right: training accuracy climbing to 1.0 while test accuracy peaks at depth 2 then falls, for the breast cancer data.](images/overview.png)

The left panel shows what a tree actually is: it cuts the plane into **axis-aligned rectangles**. The right panel previews Break it #1.

## 4. Use it

The tests compare our tree to scikit-learn's `DecisionTreeClassifier` on iris: the best first split achieves the **same impurity decrease**, and training accuracy agrees within 2 points. (They can choose different features when two splits tie exactly, which on iris happens between two petal measurements that both isolate setosa, so the test compares the gain and not the feature.)

| You built | scikit-learn |
|---|---|
| `DecisionTreeClassifier(max_depth, min_samples_split, min_samples_leaf)` | same names, in `sklearn.tree` |
| `.export_text(class_names)` | `sklearn.tree.export_text` |
| `.feature_importances_` | `.feature_importances_` |

One difference to know: scikit-learn will split a node even when the best split has *zero* gain if the node is impure, which can matter on contrived data such as perfectly balanced XOR patterns. Ours stops when no split reduces impurity. Either choice is defensible, and it is a good reminder that "the" algorithm has details.

## 5. Break it

### Break it #1: growing the tree as deep as it will go

```text
Break it #1: growing the tree as deep as it will go (breast cancer data, 75/25 split)
  max_depth   leaves   train accuracy   test accuracy
          1        2            0.925           0.894
          2        4            0.958           0.958
          3        7            0.965           0.937
          4       12            0.977           0.923
          5       17            0.991           0.894
          6       21            0.998           0.901
          8       22            1.000           0.901
       None       22            1.000           0.901
```

Training accuracy rises steadily to 100%: the tree learns to carve out every training point. Test accuracy **peaks at depth 2 and then gets worse**, ending about 6 points below its peak and barely better than a tree with a single question. The extra splits are fitting noise particular to the training sample. This is overfitting, and the table is the pattern to remember: *as capacity rises, training error always falls, but test error falls and then rises.* Lesson 06 measures exactly why.

### Break it #2: trees are unstable

Delete just 10 random rows from the 427 training rows and refit a depth-4 tree:

```text
Break it #2: delete 10 of the 427 training rows and refit (depth-4 trees)
  root feature (and cut)                   leaves   test predictions that changed
  baseline  worst concave points   <=    0.145    12      0.0%
  drop #1   worst concave points   <=    0.145    12      4.2%
  drop #2   mean concave points    <=    0.056    10      9.2%
  drop #3   worst concave points   <=    0.145    12      2.8%
  drop #4   mean concave points    <=    0.056    11     12.7%
  drop #5   worst concave points   <=    0.145    12      4.2%
```

The tree's very first question can change completely (here, from one feature to another), along with the number of leaves and a few test predictions. A small change in the data produces a visibly different model. This **high variance** is the main weakness of single trees, and it is exactly what ensembles of many trees (random forests) are designed to average away.

### Break it #3: diagonal boundaries

The true rule is the diagonal line \(x_0 + x_1 > 0\), with no noise at all:

```text
Break it #3: a diagonal boundary (true rule: x0 + x1 > 0, no noise)
  max_depth   leaves   test accuracy
          1        2           0.706
          2        4           0.855
          4       15           0.942
          8       37           0.974
         12       37           0.974
  (a straight diagonal line would score 1.000 with two numbers)
```

A tree can only ask axis-aligned questions, so it approximates a diagonal line with a staircase: depth 1 is poor, and reaching 97% takes a tree with 37 leaves. A linear model like logistic regression represents that boundary exactly with two numbers. **No model family is best for everything.** Matching the model's shape to the problem's shape is part of the craft.

## Check yourself

1. Compute the Gini impurity of the group `[0, 0, 0, 1, 1, 1, 1, 1]`.
2. How does a tree choose which question to ask at a node?
3. Why does an unrestricted tree always reach 100% training accuracy, and why is that not good news?
4. Why does deleting a few rows sometimes change the first split?
5. Why does a decision tree need no feature scaling, while logistic regression does?
6. When would you choose logistic regression over a tree, and when the reverse?

## Evidence

- **Command:** `python docs/phases/02-classical-ml/04-decision-trees/code/decision_tree.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
Gini impurity examples
  pure group [1,1,1,1]       0.000
  half and half [0,0,1,1]    0.500
  three to one [0,0,0,1]     0.375

Iris flowers (150, 4 measurements), a tree with max_depth=2:
|--- petal length (cm) <= 2.45
|   |--- class: setosa   (n=50)
|--- petal length (cm) >  2.45
|   |--- petal width (cm) <= 1.75
|   |   |--- class: versicolor   (n=54)
|   |--- petal width (cm) >  1.75
|   |   |--- class: virginica   (n=46)
  training accuracy 0.960
  feature importances: {'sepal length': 0.0, 'sepal width': 0.0, 'petal length': 0.562, 'petal width': 0.438}

Break it #1: growing the tree as deep as it will go (breast cancer data, 75/25 split)
  max_depth   leaves   train accuracy   test accuracy
          1        2            0.925           0.894
          2        4            0.958           0.958
          3        7            0.965           0.937
          4       12            0.977           0.923
          5       17            0.991           0.894
          6       21            0.998           0.901
          8       22            1.000           0.901
       None       22            1.000           0.901

Break it #2: delete 10 of the 427 training rows and refit (depth-4 trees)
  root feature (and cut)                   leaves   test predictions that changed
  baseline  worst concave points   <=    0.145    12      0.0%
  drop #1   worst concave points   <=    0.145    12      4.2%
  drop #2   mean concave points    <=    0.056    10      9.2%
  drop #3   worst concave points   <=    0.145    12      2.8%
  drop #4   mean concave points    <=    0.056    11     12.7%
  drop #5   worst concave points   <=    0.145    12      4.2%

Break it #3: a diagonal boundary (true rule: x0 + x1 > 0, no noise)
  max_depth   leaves   test accuracy
          1        2           0.706
          2        4           0.855
          4       15           0.942
          8       37           0.974
         12       37           0.974
  (a straight diagonal line would score 1.000 with two numbers)

saved: docs/phases/02-classical-ml/04-decision-trees/images/overview.png
```

- **Tests:** `pytest docs/phases/02-classical-ml/04-decision-trees -q` gives `17 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Could you have computed a Gini gain by hand before running the code? What did the first printed tree teach you? Where would a staircase boundary be good enough for you, and where not? -->

## References

- The scikit-learn user guide, "Decision Trees".
- StatQuest with Josh Starmer (video): decision trees, and the follow-ups on random forests.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, chapter 9.2 (tree-based methods).

Next: [05 Evaluating models: metrics and cross-validation](../05-evaluating-models/index.md).
