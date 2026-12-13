# 06 · Overfitting and bias versus variance

**Time:** ~8 h including the mastery gate · **Prereqs:** [02 Linear regression](../02-linear-regression/index.md), [05 Evaluating models](../05-evaluating-models/index.md) · **You'll keep:** `bias_variance.py`, an experiment that splits test error into bias, variance and noise, plus a cross-validated way to choose a regularization strength

## 1. The problem

Every model you build will be too simple or too flexible, and it is hard to tell which from the training score alone. A model that is too simple misses real patterns (**underfitting**). A model that is too flexible learns the accidents of its particular training sample (**overfitting**) and fails on new data. Lessons 01 and 04 showed the symptoms. This lesson explains the mechanism, measures it exactly, and gives you the standard remedies.

To measure it precisely we need to know the truth, so we use a toy world: the true curve is \(\sin(2\pi x)\), the training data is that curve plus noise (standard deviation 0.3), and we fit polynomials of increasing **degree**. Degree is a clean dial for model flexibility: degree 1 is a straight line, degree 15 can wiggle 14 times.

## 2. Intuition

### Underfitting and overfitting

| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| Model | too simple | about right | too flexible |
| Training error | high | low | very low |
| Test error | high | low | **high** |
| Symptom | both errors high | both low and close | large gap between them |

The key regularity: **as model flexibility increases, training error keeps falling, but test error falls and then rises** (a U shape). The best model sits near the bottom of the U, and you find it with validation data, never by looking at training error.

### The decomposition

Imagine repeating the experiment many times: draw a fresh training set, fit the model, and record its predictions. Averaged over all those training sets, the expected squared error at a point splits into three parts:

\[
\text{expected test error} = \underbrace{\text{bias}^2}_{\text{systematic miss}} + \underbrace{\text{variance}}_{\text{jumpiness}} + \underbrace{\sigma^2}_{\text{irreducible noise}}
\]

- **Bias²** is how far the model's *average* prediction (over many training sets) sits from the truth. A straight line fitted to a sine wave has high bias however much data you give it: it *cannot* represent the curve.
- **Variance** is how much the predictions change from one training set to the next. A very flexible model bends to each sample's quirks, so its predictions scatter.
- **Noise (σ²)** is randomness in the targets themselves. No model can remove it. It is the floor under every test error.

This is the **bias-variance tradeoff**: simple models have high bias and low variance, flexible ones the reverse, and the total is lowest somewhere in between.

### Remedies

| Remedy | What it does |
|---|---|
| **More training data** | reduces variance; the flexible model has less room to chase noise |
| **A simpler model** (lower degree, shallower tree) | trades variance for bias |
| **Regularization** (a penalty on size, for example ridge) | restrains a flexible model without changing its shape |
| **Early stopping** | stop gradient descent before the model memorises |
| **Cross-validation** | choose the flexibility or penalty from held-out data |
| **Ensembling** | average many high-variance models (for example random forests) |

### Regularization chosen by cross-validation

Ridge regression (lesson 02) adds \(\alpha \sum w^2\). With \(\alpha = 0\) a degree-15 polynomial is free to wiggle. With a huge \(\alpha\) the weights are crushed to zero and the model underfits. Somewhere between is best, and you find it by trying several values of \(\alpha\) and keeping the one with the lowest **cross-validated** error. Note what this is: another hyperparameter chosen on validation data, with the test set untouched.

## 3. Build it

All the code is in [`code/bias_variance.py`](code/bias_variance.py).

```python
def design_matrix(x, degree):
    # columns 1, z, z^2, ..., z^degree where z = 2x - 1 maps [0, 1] to [-1, 1]
    return np.vander(2 * np.asarray(x, dtype=float) - 1, degree + 1, increasing=True)

def fit_polynomial(x, y, degree, alpha=0.0):
    Phi = design_matrix(x, degree)
    if alpha == 0:
        return np.linalg.lstsq(Phi, y, rcond=None)[0]
    penalty = alpha * np.eye(degree + 1)
    penalty[0, 0] = 0.0                                  # never penalise the constant term
    return np.linalg.solve(Phi.T @ Phi + penalty, Phi.T @ y)
```

A polynomial regression is **just linear regression on new features** (the powers of `x`), so lesson 02's machinery does all the work. Rescaling `x` to [-1, 1] first keeps the matrix well conditioned (Phase 1 lesson 02).

The central function, `bias_variance`, trains on many freshly drawn training sets and records the predictions on a fixed grid. Bias² is the squared distance of the *average* prediction from the truth, variance is the *spread* of the predictions, and noise² is known (0.09):

```text
Bias and variance (30 training points, 400 noise draws)
  degree    bias^2   variance   noise^2      sum   measured test MSE
       1    0.2022     0.0056     0.090    0.298        0.297
       3    0.0048     0.0111     0.090    0.106        0.105
       5    0.0001     0.0161     0.090    0.106        0.105
       9    0.0001     0.0270     0.090    0.117        0.116
      15    0.0001     0.0584     0.090    0.148        0.148
```

The last two columns are the point. The three parts add up (`sum`) to the **independently measured** test error, to within a thousandth. The decomposition is an accounting identity you can check, not a metaphor.

!!! note "Two details in the experiment"
    **The training inputs are evenly spaced**, with only the noise redrawn each time. With randomly placed inputs, two points that happen to land close together make high-degree polynomials swing wildly, and a few such accidents dominate every average, producing absurd numbers like test errors in the millions. Fixing the input positions keeps the experiment stable and the numbers readable. **Bias² moves in pairs:** degrees 1 and 2 give the same bias (0.2022), as do 3 and 4 (0.0048) and 5 and 6 (0.00006), which the tests verify. That is because \(\sin(2\pi x)\) is antisymmetric around \(x = 0.5\), so adding an *even* power cannot help represent it. Structure in the true function shows up in the experiment.

![Left: 20 noisy points, the true sine curve, and fitted polynomials of degree 1, 4 and 15. Middle: training error falls with degree while test error rises sharply at high degree. Right: bias squared collapses while variance rises as degree increases.](images/overview.png)

## 4. Use it

In scikit-learn, polynomial regression is a pipeline of `PolynomialFeatures` followed by `LinearRegression` or `Ridge`, and the penalty strength is usually chosen with `RidgeCV` or `GridSearchCV`. The function `tune_alpha_with_cv` does the same by hand: for each candidate \(\alpha\), run k-fold cross-validation on the **training data only**, and keep the \(\alpha\) with the lowest validation error.

| You built | scikit-learn |
|---|---|
| `design_matrix` | `PolynomialFeatures(degree)` |
| `fit_polynomial(..., alpha)` | `Ridge(alpha)` |
| `tune_alpha_with_cv` | `RidgeCV`, `GridSearchCV` |
| learning curve experiment | `sklearn.model_selection.learning_curve` |

## 5. Break it

### The ladder from underfitting to overfitting

```text
Underfitting to overfitting: 20 evenly spaced training points, averaged over 100 noise draws
  degree   train MSE    test MSE
       0      0.5527       0.5944
       1      0.3103       0.3019
       2      0.3124       0.3052
       3      0.0720       0.1119
       4      0.0733       0.1161
       6      0.0581       0.1168
       9      0.0479       0.1327
      12      0.0321       0.1628
      15      0.0177       1.0054
```

Reading down: degree 0 (a flat line at the average) and degree 1 are poor on both sets (**underfitting**). Degrees 3 to 6 sit just above the noise floor of 0.09, the best any model could do. From degree 9 upward, the training error keeps shrinking while the test error climbs, and at degree 15 the test error is many times the training error. The best test error is nowhere near the best training error.

### Break it #1: a flexible model on little data

```text
Break it #1: a flexible model on little data (degree 15, 20 points)
  training MSE 0.0201   test MSE 0.899   (45 times worse on new data)
```

With 20 points and 16 free parameters, the degree-15 polynomial nearly threads every training point, so its training error is tiny, and it swings between them, so its test error is many times larger. This is overfitting in its purest form.

### Break it #2: more data tames the same model

```text
Break it #2: more data tames the same flexible model (degree 15)
  training points   train MSE    test MSE
               20      0.0185       0.7477
               40      0.0549       0.1240
              100      0.0769       0.1040
             1000      0.0892       0.0909
```

Same degree-15 model, same noise, only the amount of data changes. With 1,000 points the test error is essentially the noise floor of 0.09, and training and test errors converge. **More data reduces variance**, which is why the first question to ask about a struggling model is whether more data is available. A learning curve like this one also tells you whether to *collect* more (curves still converging) or to *simplify* (curves flat and both high).

### Break it #3: regularization

```text
Break it #3: regularization (degree 15, 20 points)
      alpha   train MSE    test MSE
          0      0.0201       0.8993
      1e-06      0.0372       0.1538
     0.0001      0.0480       0.1300
       0.01      0.0530       0.1182
          1      0.1642       0.2046
        100      0.5225       0.5568
  alpha chosen by 5-fold cross-validation on each training set: test MSE 0.145 vs 0.867 with no penalty
```

Degree 15 on 20 points, increasing the ridge penalty \(\alpha\) from nothing to huge. A tiny penalty already cuts the test error dramatically, because it stops the coefficients exploding. Training error *rises* steadily as \(\alpha\) grows (the model is being restrained), yet test error **falls first and then rises again**: too little penalty overfits, too much underfits. The last line shows the practical recipe: choose \(\alpha\) by cross-validation inside each training set, and the result (0.145) is far better than no penalty (0.867) and not far from the best fixed value in the sweep (0.118), with no peeking at the test data.

## Check yourself

1. What is the difference between underfitting and overfitting, and what does each look like in the training and test errors?
2. Define bias², variance and noise in your own words. Which can you reduce by collecting more data?
3. Why does training error never go up as you add polynomial degree, while test error does?
4. Why does a straight line have high bias for a sine-wave target, whatever the training set size?
5. How does a ridge penalty reduce variance? What goes wrong if \(\alpha\) is too large?
6. Why must the penalty strength be chosen with cross-validation rather than on the test set?

## Evidence

- **Command:** `python docs/phases/02-classical-ml/06-overfitting-and-bias-variance/code/bias_variance.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
True curve: sin(2 pi x). Noise sd 0.3, so the best possible test MSE is 0.090

Underfitting to overfitting: 20 evenly spaced training points, averaged over 100 noise draws
  degree   train MSE    test MSE
       0      0.5527       0.5944
       1      0.3103       0.3019
       2      0.3124       0.3052
       3      0.0720       0.1119
       4      0.0733       0.1161
       6      0.0581       0.1168
       9      0.0479       0.1327
      12      0.0321       0.1628
      15      0.0177       1.0054

Bias and variance (30 training points, 400 noise draws)
  degree    bias^2   variance   noise^2      sum   measured test MSE
       1    0.2022     0.0056     0.090    0.298        0.297
       3    0.0048     0.0111     0.090    0.106        0.105
       5    0.0001     0.0161     0.090    0.106        0.105
       9    0.0001     0.0270     0.090    0.117        0.116
      15    0.0001     0.0584     0.090    0.148        0.148

Break it #1: a flexible model on little data (degree 15, 20 points)
  training MSE 0.0201   test MSE 0.899   (45 times worse on new data)

Break it #2: more data tames the same flexible model (degree 15)
  training points   train MSE    test MSE
               20      0.0185       0.7477
               40      0.0549       0.1240
              100      0.0769       0.1040
             1000      0.0892       0.0909

Break it #3: regularization (degree 15, 20 points)
      alpha   train MSE    test MSE
          0      0.0201       0.8993
      1e-06      0.0372       0.1538
     0.0001      0.0480       0.1300
       0.01      0.0530       0.1182
          1      0.1642       0.2046
        100      0.5225       0.5568
  alpha chosen by 5-fold cross-validation on each training set: test MSE 0.145 vs 0.867 with no penalty

saved: docs/phases/02-classical-ml/06-overfitting-and-bias-variance/images/overview.png
```

- **Tests:** `pytest docs/phases/02-classical-ml/06-overfitting-and-bias-variance -q` gives `15 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Where in your own work have you seen a gap between training and test performance? Did the paired steps in the bias column make sense once explained? How would you decide between collecting more data and simplifying the model? -->

## References

- Scott Fortmann-Roe, "Understanding the Bias-Variance Tradeoff" (a widely read illustrated essay).
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, chapter 7 ("Model Assessment and Selection").
- scikit-learn user guide, "Validation curves and learning curves".

Next: [07 Your first end-to-end pipeline](../07-first-ml-pipeline/index.md).
