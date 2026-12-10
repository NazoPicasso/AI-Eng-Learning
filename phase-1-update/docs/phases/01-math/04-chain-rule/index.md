# 04 · The chain rule

**Time:** ~7 h including the mastery gate · **Prereqs:** [03 Derivatives and gradients](../03-derivatives-and-gradients/index.md) · **You'll keep:** `chain_rule.py`, hand-derived and verified gradients for linear regression and logistic regression, and the idea behind backpropagation

## 1. The problem

A neural network is not one function but many stacked on top of each other: the output of one layer feeds the next. The loss at the very end depends on the weights at the very beginning only *through* every layer in between. To train it we need the derivative of the loss with respect to an early weight.

Lesson 03 gave us derivatives of simple functions. We now need the derivative of a **composition** of functions. The chain rule is the answer, and applying it systematically is exactly what **backpropagation** is. There is no extra mathematics in backprop beyond this lesson. It is the chain rule, organised well.

## 2. Intuition

### Rates multiply

Suppose `y` depends on `u`, and `u` depends on `x`:

\[
x \;\to\; u = g(x) \;\to\; y = f(u)
\]

If `u` changes 3 times as fast as `x`, and `y` changes 2 times as fast as `u`, then `y` changes \(3 \times 2 = 6\) times as fast as `x`. That is the **chain rule**:

\[
\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx} = f'(g(x))\; g'(x)
\]

### A computational graph

Consider \(y = \sin\!\big(e^{x^2}\big)\). Break it into steps and draw the flow of values forward:

```mermaid
flowchart LR
  x["x"] --> a["a = x²"] --> b["b = eᵃ"] --> y["y = sin(b)"]
```

To get \(dy/dx\), multiply the **local derivative** of each step, each evaluated at that step's own input:

\[
\frac{dy}{dx} = \underbrace{\cos(b)}_{\text{sin step}} \cdot \underbrace{e^{a}}_{\text{exp step}} \cdot \underbrace{2x}_{\text{square step}}
\]

This gives the two-pass recipe that all of deep learning uses:

1. **Forward pass:** compute the output step by step, **keeping every intermediate value** (`a`, `b`, ...), because the derivatives need them.
2. **Backward pass:** walk from the output back to the input, multiplying each local derivative as you go.

### Several paths: add them

If a variable influences the output along more than one route, the contributions **add**. For \(y = u \cdot v\) where both `u` and `v` equal `x`, there are two paths from `x` to `y`, and you must sum both. (Break it #1 shows what happens if you forget.)

### The chain rule for regression

Linear regression predicts \(\hat{y}_i = x_i \cdot w + b\). With residuals \(r_i = \hat{y}_i - y_i\) and the mean squared error loss

\[
L = \frac{1}{n}\sum_i r_i^2
\]

apply the chain rule piece by piece. First, \(\partial L / \partial r_i = 2 r_i / n\). Second, \(\partial r_i / \partial w = x_i\). Multiply and add up over examples, and in matrix form:

\[
\frac{\partial L}{\partial w} = \frac{2}{n} X^{\top} r, \qquad
\frac{\partial L}{\partial b} = \frac{2}{n}\sum_i r_i
\]

### The chain rule for logistic regression

A classifier squashes a score `z = x . w + b` into a probability with the sigmoid, \(p = \sigma(z)\), and the loss for a label \(y \in \{0, 1\}\) is

\[
L = -\big[\, y \ln p + (1-y)\ln(1-p) \,\big]
\]

Chain rule, step by step: \(\partial L/\partial p = -\frac{y}{p} + \frac{1-y}{1-p}\), and \(\partial p/\partial z = p(1-p)\). Multiplying and simplifying, a lot cancels:

\[
\frac{\partial L}{\partial z} = p - y
\]

The gradient of the loss with respect to the score is simply **prediction minus truth**. This clean result is not an accident. It is why this particular pairing of sigmoid and cross-entropy loss is so popular, and you will see it again in Phase 3.

## 3. Build it

All the code is in [`code/chain_rule.py`](code/chain_rule.py).

**A tiny scalar chain.** Each step knows its function and its derivative:

```python
class Chain:
    def forward(self, x):
        values = [x]
        for step in self.steps:
            values.append(step.f(values[-1]))      # keep every intermediate value
        return values[-1], values

    def backward(self, values):
        grad = 1.0
        for i in reversed(range(len(self.steps))):
            grad *= self.steps[i].df(values[i])    # multiply local derivatives, right to left
        return grad
```

This is backpropagation in miniature. You have written the engine, restricted to a straight line of scalar steps. Phase 3 generalises it to arbitrary graphs and arrays.

**Vectorised gradients** for the two models above, which you will reuse in Phase 2:

```python
residual = X @ w + b - y
dw = (2.0 / n) * (X.T @ residual)
db = (2.0 / n) * residual.sum()
```

Run on the `sin(exp(x^2))` example, the chain-rule gradient and a numerical gradient agree:

```text
y = sin(exp(x^2)) at x = 0.8
  forward values      : [0.8, 0.64, 1.8965, 0.9474]
  local derivatives   : [1.6, 1.8965, -0.32]
  chain rule gradient : -0.970869
  numerical gradient  : -0.970869
```

## 4. Use it

Your `Chain` handles one input and one path. Automatic differentiation in PyTorch and JAX does the same job on arbitrary graphs of arrays: you write only the forward computation, and the framework records the graph and runs the backward pass for you (`loss.backward()` in PyTorch). You will build a small version of this yourself in Phase 3.

Everything you derive by hand here is also a **test**. Whenever you write a gradient, check it with lesson 03's `gradient_check`. The tests in this lesson do exactly that for both vectorised gradients.

## 5. Break it

### Break it #1: forgetting a path

```text
Break it #1: forgetting a path (y = x * x at x = 3, true derivative 6)
  both paths: 6.0   one path only: 3.0
```

For \(y = x \cdot x\) at `x = 3`, the true derivative is \(2x = 6\). Count only one of the two paths and you get 3, exactly half. The error is silent: nothing crashes, the number is just wrong. This is the classic way to break a hand-written backward pass.

### Break it #2: vanishing gradients

Stack sigmoids, with the output of each one the input of the next, and differentiate the whole stack:

```text
Break it #2: vanishing gradients through stacked sigmoids
  layers    derivative of the whole stack at x=0.5
      1    2.350e-01
      2    5.341e-02
      5    6.080e-04
     10    3.483e-07
     20    1.143e-13
     50    4.040e-33
```

The derivative of a sigmoid is at most 0.25, and the chain rule *multiplies* these factors together. After 20 layers the gradient is about \(10^{-13}\), and after 50 it is effectively zero. The early layers of such a network receive almost no signal and barely learn. This is the **vanishing gradient problem**, and it is the reason modern networks use different activation functions and other tricks (Phase 3). You have just *measured* the cause with nothing but the chain rule.

### Break it #3: a wrong gradient that gradient checking catches

```text
Break it #3: a wrong gradient (forgot the 2)
  correct dloss/dw : [-2.2633, 2.6158, -1.2789]
  buggy   dloss/dw : [-1.1316, 1.3079, -0.6394]
```

The buggy version forgot the factor of 2 that comes from differentiating the square, so every entry is exactly half the right value. The model would still train, just slowly and with the wrong effective learning rate, with no error message to tell you. The tests show that a numerical check flags it immediately.

## Check yourself

1. If `y = f(g(x))`, what is `dy/dx`? Explain it with the idea that rates multiply.
2. Why does the forward pass have to keep its intermediate values?
3. When a variable reaches the output along two different paths, what do you do with the two contributions?
4. What is the gradient of the logistic loss with respect to the score `z`?
5. Why do gradients shrink through many stacked sigmoid layers?

## Evidence

- **Command:** `python docs/phases/01-math/04-chain-rule/code/chain_rule.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
y = sin(exp(x^2)) at x = 0.8
  forward values      : [0.8, 0.64, 1.8965, 0.9474]
  local derivatives   : [1.6, 1.8965, -0.32]
  chain rule gradient : -0.970869
  numerical gradient  : -0.970869

linear regression gradients at w=0, b=0
  loss        : 4.1343
  dloss/dw    : [-2.2633, 2.6158, -1.2789]
  numerical   : [-2.2633, 2.6158, -1.2789]

Break it #1: forgetting a path (y = x * x at x = 3, true derivative 6)
  both paths: 6.0   one path only: 3.0

Break it #2: vanishing gradients through stacked sigmoids
  layers    derivative of the whole stack at x=0.5
      1    2.350e-01
      2    5.341e-02
      5    6.080e-04
     10    3.483e-07
     20    1.143e-13
     50    4.040e-33

Break it #3: a wrong gradient (forgot the 2)
  correct dloss/dw : [-2.2633, 2.6158, -1.2789]
  buggy   dloss/dw : [-1.1316, 1.3079, -0.6394]
```

- **Tests:** `pytest docs/phases/01-math/04-chain-rule -q` gives `14 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Did the computational graph picture help? Where did you lose the thread of the logistic derivation? Which of the three Break it cases would you have been most likely to hit yourself? -->

## References

- 3Blue1Brown, *Essence of calculus*: the video on the chain rule and product rule, and the deep learning series chapters on backpropagation.
- Andrej Karpathy, "The spelled-out intro to neural networks and backpropagation: building micrograd" (video).
- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*, chapter 5.

Next: [05 Probability and distributions](../05-probability-basics/index.md).
