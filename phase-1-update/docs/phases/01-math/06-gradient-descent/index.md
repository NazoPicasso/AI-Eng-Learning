# 06 · Gradient descent

**Time:** ~8 h including the mastery gate · **Prereqs:** [03](../03-derivatives-and-gradients/index.md), [04](../04-chain-rule/index.md), and Phase 0's [standardization](../../00-foundations/01-python-toolkit/index.md) · **You'll keep:** `gradient_descent.py`, a working linear-regression trainer, and a feel for learning rates

## 1. The problem

We can now compute a loss and its gradient. The remaining question is how to use the gradient to actually *find* good parameters.

For a few simple models there is a closed-form formula for the best answer. For almost every interesting model, including every neural network, there is not. What we have instead is a way to take a small step that makes the loss lower. Repeating that step many times is **gradient descent**, the algorithm that trains nearly every model in this course.

## 2. Intuition

### The algorithm

Stand somewhere on a hilly landscape in thick fog. You cannot see the valley, but you can feel the slope under your feet. Step downhill, check the slope again, step again. The update rule is one line:

\[
\theta \leftarrow \theta - \eta\,\nabla L(\theta)
\]

- \(\theta\) holds all the parameters,
- \(\nabla L(\theta)\) is the gradient: the direction of steepest *increase* of the loss,
- \(\eta\) (eta) is the **learning rate**, the size of each step. Subtracting moves you *downhill*.

### The learning rate is the most important setting

| Learning rate | What happens |
|---|---|
| Too small | stable but painfully slow |
| About right | steady progress toward the minimum |
| Too big | overshoots the valley, bounces back and forth, and can **diverge** to infinity |

There is a precise limit. For a bowl-shaped loss whose steepest curvature is \(\lambda\), the update shrinks the error every step only if

\[
\eta < \frac{2}{\lambda}
\]

For our test valley \(f(x,y) = x^2 + 10y^2\), the curvatures (second derivatives) are 2 and 20, so the limit is \(2/20 = 0.1\). Below that you converge. Above it, you diverge.

![Three contour plots of a long narrow valley with gradient descent paths: a slow crawl, a good zigzag that settles, and a divergent path that explodes](images/gd_paths.png)

The three panels use learning rates 0.01, 0.09 and 0.11 on that valley:

- **0.01:** every step is safe but tiny. After 30 steps it has barely moved along the shallow direction.
- **0.09:** just under the limit. It zig-zags across the steep direction while making progress along the shallow one, then settles at the minimum.
- **0.11:** just over the limit. Each step overshoots the steep walls by more than it came from, so the path explodes.

### Terrain matters

- **Convex** landscapes (a single bowl) have one minimum, and gradient descent finds it. Linear regression's loss is convex.
- **Non-convex** landscapes, which include neural networks, have many valleys, flat regions and saddle points. Where you end up can depend on where you start.
- **Elongated valleys** (steep one way, shallow the other) are slow: a step size small enough to be safe on the steep side crawls along the shallow side. This is called **poor conditioning**, and it is why feature scaling matters.

### Feature scaling

If one feature is measured in the hundreds and another between 0 and 1, the loss surface is a very stretched valley. **Standardizing** the features (subtract the mean, divide by the standard deviation, as in Phase 0) turns it into a round bowl where one well-chosen step size works in every direction.

### Mini-batches, in one paragraph

We computed the gradient over the whole dataset every step. For millions of examples that is expensive, so in practice we estimate the gradient from a small random **mini-batch** at each step. That is **stochastic gradient descent** (SGD). The estimate is noisy but cheap, and it works very well. Phase 3 builds it properly, along with refinements like momentum and Adam.

## 3. Build it

All the code is in [`code/gradient_descent.py`](code/gradient_descent.py).

```python
def gradient_descent(grad, x0, lr, steps):
    x = np.asarray(x0, dtype=float).copy()
    path = [x.copy()]
    for _ in range(steps):
        x = x - lr * np.asarray(grad(x))
        path.append(x.copy())
    return np.array(path)
```

Eight lines, and it minimises anything you can differentiate. It returns the whole **path**, not just the endpoint, because the path is what you inspect and plot.

**Fitting a real line.** `fit_linear_gd` uses the regression gradients from lesson 04 to fit `score ~ study_hours` on the dataset from Phase 0, lesson 05. To check our answer we also compute the exact least-squares fit with `np.linalg.lstsq` (`closed_form_fit`).

**A learning rate you can compute.** For a least-squares problem the loss is a perfect quadratic, so the steepest curvature is the largest eigenvalue of \(\tfrac{2}{n}X_a^{\top}X_a\), where \(X_a\) is `X` with a column of ones for the bias. `safe_learning_rate` returns `1 / curvature`, a step size that is guaranteed to converge.

## 4. Use it

Compare gradient descent with the exact answer on the real dataset:

```text
Fit score ~ study_hours on 78 students (Phase 0 dataset)
  exact least squares  : slope 5.5469  intercept 49.7627
  gradient descent     : slope 5.5469  intercept 49.7627   (standardized, 500 steps)
```

Gradient descent on standardized data recovers the same slope and intercept as the exact solution, to four decimal places. (Because we trained on standardized features, `unstandardize_params` converts the learned numbers back into the original hours-and-score units.)

In real libraries:

| You built | Real tool |
|---|---|
| exact `closed_form_fit` | scikit-learn `LinearRegression` (least squares) |
| `fit_linear_gd` with mini-batches | scikit-learn `SGDRegressor`, or PyTorch `torch.optim.SGD` (Phase 3) |
| a fixed learning rate | learning-rate schedules and adaptive optimisers such as Adam (Phase 3) |

A closed form exists for linear regression, so you would not normally use gradient descent for it. We use it here because the same loop, unchanged, trains every model later in the course.

## 5. Break it

### Break it #1: where you start decides where you end

The function \(f(x) = x^4 - 3x^2 + x\) has two valleys, and only one is the lowest:

```text
Break it #1: the double well, two different starting points
  start x=+2.0  ends at x=+1.1309   f = -1.0702
  start x=-2.0  ends at x=-1.3008   f = -3.5139
```

Both runs use the same algorithm and the same learning rate, and they find different answers. The start at `+2` rolls into the shallower valley and gets stuck, because the gradient there is zero and descent has no way to know a deeper valley exists. This is a local minimum. In neural-network training this is why initialisation, randomness and repeated runs matter.

### Break it #2: unscaled features

On the study-hours data, with the largest safe learning rate for each version:

```text
Break it #2: feature scaling
  raw study_hours : safe lr 0.01800, steps until within 0.01 of best loss: 2670
  standardized    : safe lr 0.50000, steps until within 0.01 of best loss: 1
  raw needs about 2670x as many steps
```

![Log plot of loss above the best possible against step: the raw-feature curve slopes slowly downward over 3000 steps while the standardized curve drops to the floor of the plot in a single step](images/gd_scaling.png)

On raw `study_hours` (values around 2 to 8, plus a bias) the loss surface is a stretched valley, and gradient descent needs thousands of steps. On standardized data the surface is a perfect round bowl, so the safe learning rate lands almost exactly on the minimum in **one step**. The standardized curve in the plot drops straight to the bottom of the chart. Same algorithm, same data, and the only change is a subtraction and a division. Always scale your features.

### Break it #3: a learning rate that is too big

```text
Break it #3: a learning rate that is too big
  lr=1.2 on standardized data, loss at steps 0, 5, 10, 20, 30: ['6.11e+03', '1.76e+05', '5.09e+06', '4.26e+09', '3.57e+12']
```

On perfectly standardized data, a learning rate of 1.2 (well over the limit of 1.0 for that problem) makes the loss grow by a factor of about 29 every five steps. If you ever see the loss climbing, or turning into `nan`, the first suspect is the learning rate.

## Check yourself

1. Write the gradient descent update rule and explain each symbol.
2. Why do we subtract the gradient?
3. What goes wrong with a learning rate that is too small? Too large?
4. For \(f(x,y) = x^2 + 10y^2\), why does learning rate 0.11 diverge while 0.09 converges?
5. Why does standardizing features make gradient descent faster?
6. Why can two runs of gradient descent on the same non-convex function end in different places?

## Evidence

- **Command:** `python docs/phases/01-math/06-gradient-descent/code/gradient_descent.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
The valley f(x, y) = x^2 + 10y^2, start (-3.5, 1.0), 50 steps
  lr=0.01   final point (-1.275, +1.427e-05)   loss 1.625
  lr=0.09   final point (-0.0001717, +1.427e-05)   loss 3.152e-08
  lr=0.11   final point (-1.409e-05, +9100)   loss 8.282e+08

Break it #1: the double well, two different starting points
  start x=+2.0  ends at x=+1.1309   f = -1.0702
  start x=-2.0  ends at x=-1.3008   f = -3.5139

Fit score ~ study_hours on 78 students (Phase 0 dataset)
  exact least squares  : slope 5.5469  intercept 49.7627
  gradient descent     : slope 5.5469  intercept 49.7627   (standardized, 500 steps)

Break it #2: feature scaling
  raw study_hours : safe lr 0.01800, steps until within 0.01 of best loss: 2670
  standardized    : safe lr 0.50000, steps until within 0.01 of best loss: 1
  raw needs about 2670x as many steps

Break it #3: a learning rate that is too big
  lr=1.2 on standardized data, loss at steps 0, 5, 10, 20, 30: ['6.11e+03', '1.76e+05', '5.09e+06', '4.26e+09', '3.57e+12']

saved plots to docs/phases/01-math/06-gradient-descent/images
```

- **Tests:** `pytest docs/phases/01-math/06-gradient-descent -q` gives `13 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Did the fog-on-a-hill picture match what the plots show? How did you find a learning rate before you knew the 2/curvature rule? What would you tell someone whose loss turns into nan? -->

## References

- 3Blue1Brown, *Neural networks* series: the chapter on gradient descent.
- Sebastian Ruder, "An overview of gradient descent optimization algorithms" (a classic survey, for later).
- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*, chapter 7.

Next: the [Phase 1 project, a gradient descent visualizer](../project/index.md), then Phase 2.
