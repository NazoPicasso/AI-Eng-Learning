# 03 · Logistic regression and classification

**Time:** ~8 h including the mastery gate · **Prereqs:** [02 Linear regression](../02-linear-regression/index.md), [Phase 1 lessons 04 and 06](../../01-math/04-chain-rule/index.md) · **You'll keep:** `logistic_regression.py` with a classifier trained by gradient descent, and the understanding that a regularization penalty is what stops it chasing perfection forever

## 1. The problem

Many questions have a category for an answer, not a number: is this email spam, is this tumour benign or malignant, will this customer cancel? That is **classification**. We could try to reuse linear regression and predict 0 or 1, but a straight line happily predicts -3 or 7, which are not probabilities, and squared error is the wrong way to score a yes/no answer.

**Logistic regression** fixes both problems. It keeps the weighted sum from lesson 02 but passes it through a function that squashes any number into the range 0 to 1, and it scores the result with the loss you met in Phase 1 lesson 04. Despite the word "regression" in its name, it is a classifier, and one of the most widely used.

## 2. Intuition

### From a score to a probability

Compute a score as before, \(z = x \cdot w + b\). Then apply the **sigmoid**:

\[
p = \sigma(z) = \frac{1}{1 + e^{-z}}
\]

Large positive scores give probabilities near 1, large negative ones give probabilities near 0, and a score of exactly 0 gives 0.5. The output \(p\) is the model's estimate of **P(class 1 given the features)**. To turn it into a decision, compare it to a **threshold**, normally 0.5.

### The decision boundary

The model predicts class 1 whenever \(p \ge 0.5\), which happens exactly when \(z \ge 0\). The set of points where \(x \cdot w + b = 0\) is a straight line in two dimensions (a plane in three, and so on). So logistic regression draws a **linear decision boundary**. Points further from the boundary get more extreme probabilities.

### The loss: log-loss (cross-entropy)

For a true label \(y \in \{0, 1\}\) and predicted probability \(p\), the loss for one example is

\[
-\big[\,y \ln p + (1 - y)\ln(1 - p)\,\big]
\]

If the truth is 1, the loss is \(-\ln p\): tiny when \(p\) is near 1, and growing without limit as \(p\) approaches 0. The model is punished far more for a *confident wrong* answer than for an unsure one. This is the negative log-likelihood from Phase 1 lesson 05, so training the model means choosing the weights that make the observed labels most probable.

### Training

You already derived the gradient in Phase 1 lesson 04: the derivative of the loss with respect to the score is simply **prediction minus truth**, \(p - y\). So for \(n\) examples:

\[
\frac{\partial L}{\partial w} = \frac{1}{n} X^{\top}(p - y), \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i)
\]

Run gradient descent, exactly as in lesson 06 of Phase 1. Unlike linear regression there is no closed-form solution, which is the real reason you learned gradient descent first.

### Regularization with L2

Add \(\tfrac{\lambda}{2}\lVert w \rVert^2\) to the loss and the gradient gains a term \(\lambda w\). The parameter `l2` in our class is this \(\lambda\). The penalty discourages large weights. Break it #2 shows why that matters even when the model is already perfect.

### Beyond two classes

For more than two classes, use one score per class and the **softmax** function to turn them into probabilities that sum to 1. It generalises the sigmoid, and Phase 3 builds it. The ideas here carry over unchanged.

## 3. Build it

All the code is in [`code/logistic_regression.py`](code/logistic_regression.py).

```python
def loss_and_grads(w, b, X, y, l2=0.0):
    n = len(y)
    p = sigmoid(X @ w + b)
    dz = p - y                                          # the key fact from Phase 1, lesson 04
    loss = log_loss(y, p) + 0.5 * l2 * float(w @ w)
    return loss, X.T @ dz / n + l2 * w, float(dz.mean())

class LogisticRegression:
    def fit(self, X, y):
        w, b = np.zeros(X.shape[1]), 0.0
        for _ in range(self.steps):
            loss, dw, db = loss_and_grads(w, b, X, y, self.l2)
            w, b = w - self.lr * dw, b - self.lr * db
        ...
    def predict_proba(self, X): return sigmoid(X @ self.coef_ + self.intercept_)
    def predict(self, X, threshold=0.5): return (self.predict_proba(X) >= threshold).astype(int)
```

The sigmoid is written to be numerically stable for very large inputs, and `log_loss` clips probabilities away from exactly 0 and 1 so a single confident mistake gives a huge but finite loss. The tests check the gradient against a numerical one (Phase 1 lesson 03), with and without the penalty.

On two overlapping clouds of synthetic points:

```text
Two overlapping clouds (2-D, synthetic)
  weights [2.184, 2.038], bias 0.325
  test accuracy 0.860   log-loss 0.307
  first 3 test probabilities: [1.0, 0.0, 0.005] labels: [1.0, 0.0, 0.0]
```

![Left: two clouds of points, one blue and one red, with a straight black line where the predicted probability is 0.5 and shading showing probability. Right: training loss against step for raw and standardized features.](images/overview.png)

On a real dataset, 569 tumours with 30 measurements each, bundled with scikit-learn:

```text
Breast cancer data: 569 tumours, 30 features
  test accuracy 0.979   (always guessing the majority class: 0.648)
```

Note the comparison with "always guess the majority class". An accuracy number only means something next to it. (In this lesson, class 1 is scikit-learn's own label, **benign**. Lesson 05 flips it so 1 means malignant, the thing we must not miss, and explains why the choice of "positive" class matters.)

## 4. Use it

Scikit-learn's `LogisticRegression` solves the same problem, but it expresses regularization differently: it minimises \(C \sum \text{log-loss} + \tfrac12 \lVert w \rVert^2\), where a **smaller `C` means a stronger penalty**. Divide by \(Cn\) and it becomes our objective with \(\lambda = 1/(Cn)\). Setting our `l2` to that value should therefore reproduce scikit-learn's answer:

```text
Use it: scikit-learn on the standardized breast cancer data
  our l2 = 1/(C*n) vs sklearn C=1: largest coefficient difference 0.00000
  label agreement 1.000   accuracy: ours 0.979, sklearn 0.979
  sklearn with almost no penalty (C=1e6): |w| = 1406 (vs 3.5), test accuracy 0.944
```

The coefficients agree to within the precision shown, not just the predictions. That settles what the library is doing, and the tests assert the same.

!!! note "A version detail worth knowing"
    scikit-learn **1.10 deprecates `C`** and replaces it with `alpha = 1 / C`, which gives identical results (`C` is scheduled for removal in 1.14). Older versions have no `alpha`. The helper `sklearn_logistic(C)` in the lesson code asks the installed version which spelling it accepts, and a test fails if a deprecation warning ever appears. Library parameters do change between releases, which is one reason to pin versions in a real project and to read release notes before upgrading.

| You built | scikit-learn |
|---|---|
| `LogisticRegression(l2=...)` | `LogisticRegression(C=1/(l2 * n))`, or `alpha=l2 * n` in scikit-learn 1.10 and later |
| `.predict_proba(X)` | `.predict_proba(X)[:, 1]` |
| `.predict(X, threshold)` | `.predict(X)` (threshold fixed at 0.5; apply your own to `predict_proba`) |

## 5. Break it

### Break it #1: forgetting to scale the features

```text
Break it #1: forgetting to scale the features (500 steps, learning rate 0.1)
  raw           final training loss   2.3943   test accuracy 0.873
  standardized  final training loss   0.0716   test accuracy 0.979
```

Same model, same data, same learning rate, same number of steps. On raw features the training loss ends more than 30 times higher and the test accuracy is clearly lower, while on standardized features the model learns well. The raw-feature model is not useless, since it still beats the majority-class guess, but it is far from the best this model can do. The raw breast cancer features range from fractions of a unit to thousands (the area measurements), so the loss surface is a hugely stretched valley and a learning rate of 0.1 overshoots wildly. The right-hand plot above shows the raw loss thrashing up and down instead of falling. This is Phase 1 lesson 06's lesson again, and it matters for every gradient-trained model. **Standardize your features**, and fit the standardizer on training data only.

### Break it #2: perfectly separable data never finishes training

Four points that a straight line separates perfectly. Accuracy is 100% almost immediately, but watch the weight:

```text
Break it #2: perfectly separable data (4 points). Does training ever finish?
     steps   |w| no penalty    loss       |w| with penalty (l2=0.1)
       100          4.378   0.059841        1.608
      1000          8.417   0.007499        1.608
     10000         12.898   0.000792        1.608
    100000         17.484   0.000080        1.608
```

Without a penalty the loss keeps shrinking and the weight keeps growing, by roughly the same amount for every tenfold increase in steps, because making the model *more confident* always lowers the loss further. The loss approaches zero but never reaches it. With a small L2 penalty the weight settles at a finite value. This is not a curiosity: the 30-feature breast cancer data is nearly separable too. Scikit-learn with almost no penalty (`C=1e6`, which is `alpha=1e-6` in newer versions) learns huge weights and scores *worse* on the test set than the default-regularized model, as the Use it output above shows. The lesson: **regularization is not only for fixing bad fits, it is what makes the answer well defined.** (Our gradient descent also stops after a fixed number of steps, which is itself a mild form of regularization called *early stopping*.)

## Check yourself

1. Why can't we just use linear regression to predict a 0/1 label?
2. What does the sigmoid do, and where is the decision boundary?
3. Why does log-loss punish a confident wrong answer so heavily?
4. What is the gradient of the loss with respect to the score `z`, and where did you derive it?
5. On perfectly separable data, why do the weights grow forever without a penalty?
6. Lowering the decision threshold from 0.5 to 0.2 does what to the number of examples predicted as class 1?

## Evidence

- **Command:** `python docs/phases/02-classical-ml/03-logistic-regression/code/logistic_regression.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
Two overlapping clouds (2-D, synthetic)
  weights [2.184, 2.038], bias 0.325
  test accuracy 0.860   log-loss 0.307
  first 3 test probabilities: [1.0, 0.0, 0.005] labels: [1.0, 0.0, 0.0]

Breast cancer data: 569 tumours, 30 features
  test accuracy 0.979   (always guessing the majority class: 0.648)

Break it #1: forgetting to scale the features (500 steps, learning rate 0.1)
  raw           final training loss   2.3943   test accuracy 0.873
  standardized  final training loss   0.0716   test accuracy 0.979

Break it #2: perfectly separable data (4 points). Does training ever finish?
     steps   |w| no penalty    loss       |w| with penalty (l2=0.1)
       100          4.378   0.059841        1.608
      1000          8.417   0.007499        1.608
     10000         12.898   0.000792        1.608
    100000         17.484   0.000080        1.608

Use it: scikit-learn on the standardized breast cancer data
  our l2 = 1/(C*n) vs sklearn C=1: largest coefficient difference 0.00000
  label agreement 1.000   accuracy: ours 0.979, sklearn 0.979
  sklearn with almost no penalty (C=1e6): |w| = 1406 (vs 3.5), test accuracy 0.944

saved: docs/phases/02-classical-ml/03-logistic-regression/images/overview.png
```

- **Tests:** `pytest docs/phases/02-classical-ml/03-logistic-regression -q` gives `13 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Did "regression" in the name mislead you? How did you picture the decision boundary in 30 dimensions? What surprised you about the unpenalised weights? -->

## References

- 3Blue1Brown and StatQuest (Josh Starmer) videos on logistic regression and cross-entropy.
- scikit-learn user guide, "Logistic regression" (the objective with `C` is written out there).
- James, Witten, Hastie and Tibshirani, *An Introduction to Statistical Learning*, chapter 4.

Next: [04 Decision trees](../04-decision-trees/index.md).
