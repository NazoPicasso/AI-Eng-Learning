# 01 · What machine learning actually is

**Time:** ~6 h including the mastery gate · **Prereqs:** [Phase 1](../../01-math/index.md), especially [gradient descent](../../01-math/06-gradient-descent/index.md) · **You'll keep:** `ml_basics.py` (a train/test split, three metrics and four tiny models), and the one habit that separates real machine learning from self-deception: judging a model on data it has not seen

## 1. The problem

Suppose you want a program that predicts a student's exam score from the hours they study. You could write a rule by hand: "50 points, plus 4 for every hour". But where did 50 and 4 come from? You guessed, and your guess will be wrong in ways you cannot see. Now imagine a rule for recognising spam, diagnosing a tumour, or recommending a film. Nobody can write those rules down.

**Machine learning replaces hand-written rules with rules found from examples.** You show the computer many (input, correct answer) pairs, and it adjusts a handful of numbers until its own answers match the examples well. Phase 1 gave you the tool, gradient descent. This phase gives you the models and, more importantly, the discipline to tell whether they work.

The central difficulty is not fitting the examples. It is that **fitting the examples you have is not the same as doing well on the examples you will meet next**. Everything in this phase is about that gap.

## 2. Intuition

### The vocabulary

| Term | Meaning | In the study-hours example |
|---|---|---|
| **Example** (row) | one thing we have data about | one student |
| **Feature** (input, `x`) | a measurement we feed the model | hours studied |
| **Target** (label, output, `y`) | the answer we want predicted | exam score |
| **Model** | a function from features to a prediction | `score = slope * hours + intercept` |
| **Parameters** | the numbers inside the model, learned from data | the slope and the intercept |
| **Hyperparameters** | settings *you* choose before training | learning rate, tree depth, penalty strength |
| **Loss** | a number measuring how wrong the predictions are | mean squared error |
| **Training** | choosing the parameters that make the loss small | least squares, gradient descent |

### Kinds of machine learning

- **Supervised learning:** every training example has a correct answer. If the answer is a *number* it is **regression** (predict a score). If it is a *category* it is **classification** (spam or not). Most of this phase.
- **Unsupervised learning:** no answers, only inputs. The goal is to find structure, such as groups of similar customers.
- **Reinforcement learning:** an agent learns by trial and reward. Not covered in this course.
- **Self-supervised learning:** the data supplies its own labels, for example "predict the next word". This is how language models are trained, and Phase 4 returns to it.

### The workflow

```mermaid
flowchart LR
  A["Define the problem<br/>and the metric"] --> B["Get and<br/>clean data"]
  B --> C["Split off a<br/>test set"]
  C --> D["Build a<br/>baseline"]
  D --> E["Train and<br/>compare models"]
  E --> F["Evaluate on<br/>the test set"]
  F --> G["Deploy and<br/>monitor"]
```

Notice the **split comes early**, before any modelling. Lesson 07 builds this whole recipe end to end.

### Three datasets, three jobs

Think of preparing for an exam:

| Set | Exam analogy | Used for |
|---|---|---|
| **Training set** | practice problems you study from | learning the parameters |
| **Validation set** (or cross-validation) | a mock exam you take to see what to revise | choosing between models and hyperparameters |
| **Test set** | the real exam | one final, honest estimate of performance |

The rule that matters most: **the test set must not influence any decision**, not the parameters, not the choice of model, not the tuning. The moment you look at it and change something, it stops being a fair exam and becomes more practice. Lesson 05 shows how badly this goes wrong.

### Baselines: how good is "good"?

A score means nothing without something to compare it to. A **baseline** is the simplest sensible predictor, for regression "always predict the average". A useful model must clearly beat it.

The metric **R²** builds this comparison in. It is 1 for perfect predictions, 0 for a model no better than always predicting the mean, and **negative** if it is worse than that. In the code, `r2_score` computes it as `1 - (model's squared error) / (squared error of the mean predictor)`.

### Generalization

A model **generalizes** when it performs well on new data from the same source. The gap between training error and test error is the **generalization gap**. A model can drive its training error to nearly zero simply by memorising, which says nothing about how it will do tomorrow. This is **overfitting**, and lesson 06 studies it properly.

An unstated assumption sits underneath all of this: the data you will see in future looks like the data you trained on. When it does not (a new kind of customer, a different camera), performance can collapse even though the test score was excellent.

### When not to use machine learning

If the rule is simple and known (a tax formula), write the rule. If you have no data, or the data does not contain the signal, no algorithm can invent it. If a wrong answer is costly and nobody checks it, be very careful. Machine learning is a tool for problems where rules are unknown and examples are plentiful.

## 3. Build it

All the code is in [`code/ml_basics.py`](code/ml_basics.py), using the synthetic study-hours dataset from [Phase 0, lesson 05](../../00-foundations/05-data-and-plots/index.md) (78 students with both hours and score recorded).

**The split.** Shuffle the row numbers, set some aside as the test set, and keep every (x, y) pair together:

```python
def train_test_split(x, y, test_fraction=0.25, seed=0):
    idx = np.random.default_rng(seed).permutation(len(x))
    n_test = max(1, int(round(len(x) * test_fraction)))
    test, train = idx[:n_test], idx[n_test:]
    return x[train], x[test], y[train], y[test]
```

The seed makes the split reproducible. `mse`, `mae` and `r2_score` are one-liners from Phase 0.

**Four models**, from no learning at all to pure memorisation:

| Model | What it does |
|---|---|
| `RuleModel` | a hand-written rule, `50 + 4 * hours`; learns nothing |
| `MeanBaseline` | always predicts the average training score |
| `LineModel` | learns a slope and an intercept by least squares |
| `Memorizer` | 1-nearest-neighbour: copies the answer of the closest training student |

All four share the interface you will see throughout the phase: `fit(x, y)` learns from data and `predict(x)` answers new questions. `compare_models` trains each on the training rows and scores each on both parts:

```text
model                 train MSE   test MSE   test R2
hand-written rule         83.80      65.73    -0.244
mean baseline             60.97      58.71    -0.111
learned line              18.45      19.32     0.634
memorizer (1-NN)           8.01      32.10     0.393
```

![Left: a scatter plot of study hours against score with a learned straight line and a jagged step function (the memorizer) fitted to the training points. Right: bars of training and test error for the four models.](images/overview.png)

Read the right-hand panel. The hand-written rule and the mean baseline are poor on both sets. The learned line has similar, low error on both, which is what a healthy model looks like. The memorizer has the *lowest* training error and a much higher test error.

## 4. Use it

Scikit-learn provides all of these, and you will meet it throughout the phase:

| You built | scikit-learn |
|---|---|
| `train_test_split` | `sklearn.model_selection.train_test_split` |
| `mse`, `mae`, `r2_score` | `mean_squared_error`, `mean_absolute_error`, `r2_score` |
| `MeanBaseline` | `DummyRegressor` |
| `LineModel` | `LinearRegression` (lesson 02) |
| `Memorizer` | `KNeighborsRegressor(n_neighbors=1)` |

The tests confirm that your `mse` and `r2_score` agree with scikit-learn's. Every model in the library follows the same `fit` and `predict` pattern you just used, which is why code written against one model is easy to switch to another.

## 5. Break it

### Break it #1: judging a model on the data it learned from

```text
Break it #1: judging a model on the data it learned from
  memorizer training error 8.01 (looks excellent)
  memorizer test error     32.10  vs the learned line 19.32
```

On the data it has already seen, the memorizer looks excellent, with less than half the line's training error. (It is not exactly zero because several students share the same rounded study hours but have different scores, so no model can copy all of them.) On the held-out students it is clearly worse than the plain learned line. **If we had only reported training error, we would have chosen the wrong model.** This is the single most common way beginners fool themselves, and the reason the test set exists.

### Break it #2: one split is one roll of the dice

```text
Break it #2: one split is one roll of the dice (learned line, 20 different random splits)
  test MSE: min 12.16, mean 17.96, max 29.76, std 4.50
```

With 78 students and only 20 held out, the test score depends heavily on *which* 20 happened to be chosen. The same model on 20 different random splits produces a wide range of errors. A single number from a single split is an estimate with real uncertainty, and with small data that uncertainty is large. Lesson 05 introduces cross-validation, which averages over many splits, and lesson 07 shows how to report the spread honestly.

## Check yourself

1. In your own words, what is the difference between *fitting* the training data and *generalizing*?
2. What are the roles of the training, validation and test sets? Which one must never influence any decision?
3. A model has R² = -0.2 on the test set. What does that tell you?
4. Why did the memorizer have lower training error than the learned line, and why does that not make it the better model?
5. Why is a baseline necessary before you can call a score "good"?

## Evidence

- **Command:** `python docs/phases/02-classical-ml/01-what-is-ml/code/ml_basics.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output** (random splits come from NumPy's generator, so exact figures can differ slightly between NumPy versions, but the conclusions should not):

```text
78 students: 58 for training, 20 held out for testing

model                 train MSE   test MSE   test R2
hand-written rule         83.80      65.73    -0.244
mean baseline             60.97      58.71    -0.111
learned line              18.45      19.32     0.634
memorizer (1-NN)           8.01      32.10     0.393

Break it #1: judging a model on the data it learned from
  memorizer training error 8.01 (looks excellent)
  memorizer test error     32.10  vs the learned line 19.32

Break it #2: one split is one roll of the dice (learned line, 20 different random splits)
  test MSE: min 12.16, mean 17.96, max 29.76, std 4.50

saved: docs/phases/02-classical-ml/01-what-is-ml/images/overview.png
```

- **Tests:** `pytest docs/phases/02-classical-ml/01-what-is-ml -q` gives `18 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Had you ever judged a model on its own training data without realising? Which dataset (training, validation, test) was hardest to keep separate in your head? What baseline would you use for a problem you care about? -->

## References

- Andrew Ng's *Machine Learning* course (Stanford and Coursera) for the standard introduction to this vocabulary.
- The scikit-learn user guide, "Cross-validation: evaluating estimator performance", for the train/validation/test idea.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (free online), chapters 1 and 7.

Next: [02 Linear regression from scratch](../02-linear-regression/index.md).
