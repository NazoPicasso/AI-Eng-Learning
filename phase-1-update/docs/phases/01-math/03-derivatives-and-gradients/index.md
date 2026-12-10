# 03 · Derivatives and gradients

**Time:** ~7 h including the mastery gate · **Prereqs:** [01](../01-vectors-and-dot-products/index.md), [02](../02-matrices-and-transformations/index.md) · **You'll keep:** `derivatives.py`, a numerical `gradient_check` you will reuse in Phases 2 and 3, and a feel for what a gradient is

## 1. The problem

A model has parameters, numbers such as the weights in lesson 01's `w . x + b`. A **loss** is a single number that says how wrong the model currently is. Training means changing the parameters to make the loss smaller.

But which way should each parameter move, and by how much? Guessing does not scale to millions of parameters. We need to know, for every parameter, **how the loss responds if we nudge it a little**. That rate of change is the derivative, and the collection of them for all parameters is the gradient. Gradient descent (lesson 06) and backpropagation (Phase 3) are built on nothing else.

## 2. Intuition

### The derivative is a slope

For a function \(f(x)\), the **derivative** \(f'(x)\) is the slope of the curve at the point `x`: how much `f` changes per unit change in `x`, for an infinitely small change. Its definition is the limit of the slopes of ever-shorter secant lines:

\[
f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
\]

![The curve x squared, with secant lines of slope 4, 3.5 and 3.1 through the point x equals 1.5 approaching the tangent of slope 3](images/tangent.png)

For \(f(x) = x^2\) at \(x = 1.5\), the secant slopes for `h = 1`, `0.5` and `0.1` are 4.0, 3.5 and 3.1, and they close in on the tangent slope of 3.0, which equals \(2x\).

The sign tells you the direction. Positive slope means `f` goes up as `x` increases, negative means it goes down, and zero means a flat spot, which is where minima live.

### Rules you will use

| Function | Derivative |
|---|---|
| constant `c` | 0 |
| \(x^n\) | \(n x^{n-1}\) |
| \(c \cdot f(x)\) | \(c \cdot f'(x)\) |
| \(f(x) + g(x)\) | \(f'(x) + g'(x)\) |
| \(e^x\) | \(e^x\) |
| \(\ln x\) | \(1/x\) |
| \(\sin x\) | \(\cos x\) |
| sigmoid \(\sigma(z) = \frac{1}{1+e^{-z}}\) | \(\sigma(z)\,(1-\sigma(z))\) |

You will not memorise all calculus. You will mostly need these, plus the chain rule from the next lesson.

### Several variables: partial derivatives and the gradient

A loss usually depends on many parameters. The **partial derivative** \(\partial f / \partial x\) is the slope when you move only `x` and hold the rest fixed. Collect all of them into a vector and you have the **gradient**:

\[
\nabla f = \left( \frac{\partial f}{\partial x_1},\; \frac{\partial f}{\partial x_2},\; \dots \right)
\]

For example, \(f(x, y) = x^2 + 3y^2\) has gradient \((2x,\; 6y)\). At the point `(1, 2)` that is `(2, 12)`: the surface rises 12 per unit step in `y` but only 2 per unit step in `x`.

> **The gradient points in the direction of steepest increase.** Walk the opposite way, \(-\nabla f\), and you descend as fast as possible. That one sentence is the whole of gradient descent.

### Finite differences: estimating a derivative numerically

You do not always have a formula. You can *estimate* a derivative by nudging `x` and measuring:

| Method | Formula | Error shrinks like |
|---|---|---|
| forward | \(\frac{f(x+h)-f(x)}{h}\) | \(h\) |
| central | \(\frac{f(x+h)-f(x-h)}{2h}\) | \(h^2\) |

The central difference is usually far better, for the same cost. The reason it is so useful is the next idea.

### Gradient checking

When you compute a gradient by hand or with code, it is very easy to get a formula slightly wrong. A **gradient check** compares your gradient against the numerical one. If the largest relative difference is around \(10^{-6}\) or smaller, you are almost certainly right. If it is around \(10^{-2}\) or larger, you have a bug. Professionals do this routinely, and you will use it for backpropagation in Phase 3.

## 3. Build it

All the code is in [`code/derivatives.py`](code/derivatives.py).

```python
def numerical_derivative(f, x, h=1e-5, method="central"):
    if method == "central":
        return (f(x + h) - f(x - h)) / (2 * h)
    ...

def numerical_gradient(f, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step.flat[i] = h
        grad.flat[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad
```

The gradient version nudges one coordinate at a time. `gradient_check` then compares it with your analytic gradient and returns the biggest relative error. The same file includes a numerically **stable sigmoid**. A naive `1 / (1 + exp(-z))` overflows for very negative `z`, so the code takes a different, algebraically equal route for negative inputs.

## 4. Use it

| You built | Real tool |
|---|---|
| `numerical_gradient` | PyTorch `torch.autograd.gradcheck`, JAX `jax.grad` (automatic differentiation, Phase 3) |
| analytic derivatives | symbolic tools such as SymPy, or frameworks that differentiate your code for you |

Frameworks compute exact gradients automatically, and you almost never derive them by hand in practice. But you must know what they compute, because that is how you recognise when a result looks wrong. Numerical checking is also the standard way to test your own custom gradient code.

## 5. Break it

### Break it #1: choosing the step size

Estimate the derivative of `sin` at 1 (the truth is `cos(1)`) for a range of `h`:

```text
Break it #1: choosing the step size h (estimate cos(1) from sin)
       h     forward error   central error
     1e-01       4.29e-02       9.00e-04
     1e-03       4.21e-04       9.01e-08
     1e-05       4.21e-06       1.11e-11
     1e-08       2.97e-09       2.58e-09
     1e-11       1.17e-06       1.17e-06
     1e-14       3.71e-03       3.71e-03
     1e-16       5.40e-01       1.48e-02
```

![Log-log plot of absolute error against step size h: both curves fall as h shrinks, reach a minimum, then rise again](images/step_size.png)

The picture has a **V shape**, and it is one of the most important ideas in numerical computing:

- **Left side of the V (h too big):** the formula itself is inaccurate, because the secant is not the tangent. Central difference is much better here.
- **Right side (h too small):** the computer subtracts two nearly identical numbers, `f(x+h) - f(x-h)`, and rounding error swamps the answer. At `h = 1e-16` the step vanishes entirely, because `1 + 1e-16 == 1` in floating point, so the forward estimate is exactly 0.
- The sweet spot is roughly \(10^{-5}\) for the central difference and \(10^{-8}\) for the forward difference. Smaller is **not** better.

### Break it #2: a corner

```text
Break it #2: a corner. |x| at 0 has no derivative
  forward +1.0, backward -1.0, central +0.0
```

The function `|x|` has a sharp corner at 0. Moving right the slope is +1 and moving left it is -1, so no single derivative exists. The numerical estimates disagree, and the central difference quietly reports 0, which looks reasonable but is meaningless. Functions like ReLU (Phase 3) have exactly this corner, so be aware that "the gradient" at such a point is a convention and not a fact.

### Break it #3: a wrong gradient

In the run output you will see `gradient_check` return about 6.6e-12 for the correct gradient of \(x^2 + 3y^2\), and 0.5 when we deliberately use `3y` instead of `6y`. A bug that would have silently made a model train badly is caught immediately. The tests assert both behaviours.

## Check yourself

1. In your own words, what is a derivative? What does a derivative of zero mean?
2. For \(f(x, y) = x^2 + 3y^2\), what is the gradient at `(2, 1)`? Which way should you step to decrease `f` fastest?
3. Why is the central difference more accurate than the forward difference?
4. Why does making `h` smaller and smaller eventually make the estimate *worse*?
5. You wrote a gradient function and the check returns 0.4. Is the gradient probably right?

## Evidence

- **Command:** `python docs/phases/01-math/03-derivatives-and-gradients/code/derivatives.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
f(x) = x^2 at x = 3, true derivative 2x = 6
  forward  h=1e-5 -> 6.00001
  backward h=1e-5 -> 5.99999
  central  h=1e-5 -> 6.0

f(x, y) = x^2 + 3y^2 at (1, 2)
  analytic gradient : [2.0, 12.0]
  numerical gradient: [2.0, 12.0]
  gradient_check    : 6.55e-12
  with a WRONG gradient (3y instead of 6y): 5.00e-01

Break it #1: choosing the step size h (estimate cos(1) from sin)
       h     forward error   central error
     1e-01       4.29e-02       9.00e-04
     1e-03       4.21e-04       9.01e-08
     1e-05       4.21e-06       1.11e-11
     1e-08       2.97e-09       2.58e-09
     1e-11       1.17e-06       1.17e-06
     1e-14       3.71e-03       3.71e-03
     1e-16       5.40e-01       1.48e-02

Break it #2: a corner. |x| at 0 has no derivative
  forward +1.0, backward -1.0, central +0.0

sigmoid(-1000), sigmoid(1000) with no overflow: 0.0 1.0
saved plots to docs/phases/01-math/03-derivatives-and-gradients/images
```

- **Tests:** `pytest docs/phases/01-math/03-derivatives-and-gradients -q` gives `15 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Did the limit definition feel natural or abstract? What did you expect the step-size plot to look like before you saw it? How did you convince yourself the gradient points uphill? -->

## References

- 3Blue1Brown, *Essence of calculus*: the videos on the paradox of the derivative and on derivative formulas.
- Khan Academy, Differential calculus and Multivariable calculus (partial derivatives and the gradient).
- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*, chapter 5.

Next: [04 The chain rule](../04-chain-rule/index.md).
