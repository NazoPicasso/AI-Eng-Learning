# 02 · Linear regression from scratch

**Time:** ~8 h including the mastery gate · **Prereqs:** [01 What machine learning actually is](../01-what-is-ml/index.md), [Phase 1 lessons 02 and 06](../../01-math/06-gradient-descent/index.md) · **You'll keep:** `linear_regression.py` with a `LinearRegression` class that fits by two different methods and supports a ridge penalty

## 1. The problem

You want to predict a number from several measurements: a score from study hours, sleep and group; a house price from size and age; a delivery time from distance and traffic. The simplest model that is still useful is a **weighted sum**:

\[
\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b
\]

It is lesson 01 of Phase 1's dot product plus a bias, written `X @ w + b` for all examples at once. The question is how to choose the weights `w` and the bias `b`. This lesson answers it two ways, then shows where the model misleads you.

## 2. Intuition

### What "best" means

For each example the **residual** is the gap between truth and prediction, \(r_i = y_i - \hat{y}_i\). Linear regression picks the weights that minimise the **mean squared error**:

\[
L(w, b) = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2
\]

Squaring makes every error positive, punishes big misses much more than small ones, and makes the loss a smooth bowl with exactly one lowest point (it is *convex*, as in Phase 1 lesson 06).

### Two ways to reach the bottom of the bowl

**1. Solve for it.** Because the loss is a perfect bowl, setting its gradient to zero gives equations you can solve directly. Add a column of ones to `X` (so the bias becomes just another weight, \(\theta\)) and the solution satisfies the **normal equations**:

\[
(X^{\top}X)\,\theta = X^{\top}y
\]

One step, exact answer. The code calls `np.linalg.lstsq`, which solves the same problem in a numerically safer way than inverting \(X^{\top}X\).

**2. Walk down.** Use the gradient you derived in Phase 1 lesson 04, \(\frac{2}{n}X^{\top}(Xw+b-y)\), and run gradient descent. It takes many steps but works for any model, which is why you learned it. For this convex loss both methods reach the same point.

### Interpreting the weights

A weight says: *holding the other features fixed, one more unit of this feature changes the prediction by this much.* If the study-hours weight is about 5.5, each extra hour of study is associated with about 5.5 more points. Two cautions: that describes the model and the data, not necessarily a cause; and the comparison is only fair when the other features really are held fixed.

### Is the fit any good? R² and residuals

**R²** is the fraction of the variation in `y` the model explains (1 is perfect, 0 is no better than predicting the mean). Always look at the **residuals** too. If the model is right, the residuals scatter randomly around zero with no pattern. A curve, a funnel or a cluster of outliers in the residual plot means an assumption is failing.

### The assumptions, briefly

Linear regression works best when the true relationship is roughly linear, the errors are independent with similar size everywhere, and the features are not near-copies of each other. Each of those can fail, and the **Break it** section shows three ways.

### A preview of regularization: ridge

Add a penalty on the size of the weights to the loss:

\[
L_{\text{ridge}} = \sum_i (\hat{y}_i - y_i)^2 + \alpha \sum_j w_j^2
\]

The strength \(\alpha\) is a **hyperparameter**. A larger \(\alpha\) shrinks the weights toward zero. This sounds like it should hurt, and on the training data it does. It helps on *new* data when the model would otherwise chase noise, and lesson 06 shows it in action. The constant term `b` is never penalised.

## 3. Build it

All the code is in [`code/linear_regression.py`](code/linear_regression.py). It uses the synthetic dataset from [Phase 0 lesson 05](../../00-foundations/05-data-and-plots/index.md), now with three features: `study_hours`, `sleep_hours` and whether the student is in group B. Because we wrote the generator in Phase 0, we **know the true rule** (before noise with standard deviation 4):

\[
\text{score} = 35 + 5.5 \cdot \text{study} + 2.0 \cdot \text{sleep} + 3.0 \cdot [\text{group B}]
\]

That lets us check whether the fit recovers it.

```python
class LinearRegression:
    def __init__(self, method="normal", alpha=0.0, lr=0.1, steps=5000): ...

    def fit(self, X, y):
        ...
        if self.method == "normal":
            Xa = np.hstack([X, np.ones((n, 1))])            # a column of ones carries the intercept
            if self.alpha == 0:
                theta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
            else:
                penalty = self.alpha * np.eye(Xa.shape[1])
                penalty[-1, -1] = 0.0                       # do not shrink the intercept
                theta = np.linalg.solve(Xa.T @ Xa + penalty, Xa.T @ y)
            ...
        else:                                               # method == "gd"
            for _ in range(self.steps):
                residual = X @ w + b - y
                w = w - self.lr * (2.0 / n) * (X.T @ residual + self.alpha * w)
                b = b - self.lr * (2.0 / n) * residual.sum()
```

`fit`, `predict` and `score` (R²) follow the same pattern as every model in this phase. The class also validates input and raises clear errors, for example when `predict` receives the wrong number of features.

Recovering the hidden rule:

```text
Recovering the hidden rule (normal equation)
                estimated     true
  study_hours        5.49      5.5
  sleep_hours        1.35      2.0
  group_B            3.13      3.0
  intercept         39.38     35.0
  R2 on the training data: 0.756   RMSE: 3.84   (noise sd in the data: 4.0)
```

The study-hours weight (5.49 against a true 5.5) and the group weight come out close. The sleep weight and the intercept are further off, and **that is expected, not a bug**. Sleep varies little between students, so its effect is hard to pin down from 72 noisy examples, and the intercept compensates for whatever the sleep weight gets wrong. Notice also the RMSE: 3.84 against a noise standard deviation of 4.0. The model has essentially reached the **noise floor**, the best any model could do on this data. No amount of cleverness will push the error below the randomness in the data itself.

![Left: a scatter of exam score against study hours with the fitted line. Right: residuals plotted against predicted score, scattered randomly around zero.](images/fit.png)

The residuals on the right show no pattern, which is what a healthy fit looks like.

## 4. Use it

Compare the two solving methods, on standardized features (Phase 0's standardization, which matters for gradient descent as Phase 1 lesson 06 showed):

```text
Normal equation vs gradient descent (standardized features)
  normal: [6.2744, 1.2152, 1.5645] 78.1792
  gd    : [6.2744, 1.2152, 1.5645] 78.1792
```

Identical to four decimal places. The tests also confirm that `LinearRegression` and `LinearRegression(alpha=50)` match scikit-learn's `LinearRegression` and `Ridge` exactly, coefficients and predictions.

| You built | scikit-learn |
|---|---|
| `LinearRegression()` | `sklearn.linear_model.LinearRegression` |
| `LinearRegression(alpha=a)` | `sklearn.linear_model.Ridge(alpha=a)` |
| `.score(X, y)` | `.score(X, y)` (also R²) |

For ordinary least squares the direct solution is the right tool. Gradient descent is here because the same loop later trains models that have no closed form.

## 5. Break it

### Break it #1: nearly identical features

Two features that are almost copies of each other, with the true relationship being `y ≈ 3 · x1`. Fit on four different resamples of the same data:

```text
Break it #1: two nearly identical features (true coefficients 3 and 0, or any pair adding to 3)
  resample 1: plain least squares [-141.4, 144.4]   ridge [1.47, 1.48]
  resample 2: plain least squares [40.9, -37.9]   ridge [1.49, 1.49]
  resample 3: plain least squares [-19.9, 22.9]   ridge [1.48, 1.48]
  resample 4: plain least squares [15.8, -12.8]   ridge [1.49, 1.49]
```

Plain least squares returns coefficients like `[-141, 144]` and `[41, -38]`: enormous, offsetting values that change wildly from resample to resample, even though their *sum* stays near 3 and the predictions are fine. The model cannot tell which feature deserves the credit, so it splits it arbitrarily. This is the near-singular matrix of Phase 1 lesson 02 appearing in a real model. If you tried to *interpret* these weights, you would draw absurd conclusions. **Ridge** fixes it by preferring the evenly split answer, around 1.5 each, resample after resample.

### Break it #2: one wrong data point

```text
Break it #2: one wrong data point (3 hours, score 100)
  slope without it 5.66, with it 4.95
```

Squaring the errors means a single far-off point exerts enormous pull. One mistaken record changes the slope noticeably. Always plot your data, and check for outliers before trusting a fit.

### Break it #3: extrapolating

```text
Break it #3: extrapolating far outside the data (hours studied: 2 to 8)
  predicted score for 20 hours a day: 162.5  (the maximum possible is 100)
```

The data covers 2 to 8 hours of study. Asked about 20 hours a day, the line happily predicts a score of over 160 out of 100, an impossible value. Nothing in the model knows that scores stop at 100, or that nobody can study 20 hours a day. A fitted model is only trustworthy **inside the range of data it has seen**. Outside it, the line keeps going because that is all a line can do.

## Check yourself

1. Write the linear regression model for 3 features, and say what each weight means.
2. Why do we square the residuals? What would go wrong with just summing them?
3. What does it mean that the loss is convex? Why does that guarantee gradient descent and the normal equations agree?
4. Two features are almost identical. What happens to the individual coefficients, and what happens to the predictions?
5. Why can no model beat an RMSE of about 4 on the study-hours data, however clever?

## Evidence

- **Command:** `python docs/phases/02-classical-ml/02-linear-regression/code/linear_regression.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
72 students, features: ['study_hours', 'sleep_hours', 'group_B']

Recovering the hidden rule (normal equation)
                estimated     true
  study_hours        5.49      5.5
  sleep_hours        1.35      2.0
  group_B            3.13      3.0
  intercept         39.38     35.0
  R2 on the training data: 0.756   RMSE: 3.84   (noise sd in the data: 4.0)

Normal equation vs gradient descent (standardized features)
  normal: [6.2744, 1.2152, 1.5645] 78.1792
  gd    : [6.2744, 1.2152, 1.5645] 78.1792

Break it #1: two nearly identical features (true coefficients 3 and 0, or any pair adding to 3)
  resample 1: plain least squares [-141.4, 144.4]   ridge [1.47, 1.48]
  resample 2: plain least squares [40.9, -37.9]   ridge [1.49, 1.49]
  resample 3: plain least squares [-19.9, 22.9]   ridge [1.48, 1.48]
  resample 4: plain least squares [15.8, -12.8]   ridge [1.49, 1.49]

Break it #2: one wrong data point (3 hours, score 100)
  slope without it 5.66, with it 4.95

Break it #3: extrapolating far outside the data (hours studied: 2 to 8)
  predicted score for 20 hours a day: 162.5  (the maximum possible is 100)

saved: docs/phases/02-classical-ml/02-linear-regression/images/fit.png
```

- **Tests:** `pytest docs/phases/02-classical-ml/02-linear-regression -q` gives `13 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Did the normal equations feel like magic or like algebra? When did a coefficient mislead you? What residual pattern would tell you the model is wrong? -->

## References

- 3Blue1Brown, *Essence of linear algebra* (projections and least squares intuition).
- scikit-learn user guide, "Linear Models".
- James, Witten, Hastie and Tibshirani, *An Introduction to Statistical Learning* (free online), chapter 3.

Next: [03 Logistic regression and classification](../03-logistic-regression/index.md).
