# Math notation and formula cheat sheet

Symbols are the hardest part of reading machine learning material. Every symbol below is paired with what it means and how it looks in Python.

## Symbols

| Symbol | Read as | Meaning | In Python |
|---|---|---|---|
| \(x \in \mathbb{R}\) | "x is in R" | `x` is a real number | `x = 3.5` |
| \(x \in \mathbb{R}^n\) | "x is in R n" | `x` is a vector of `n` real numbers | `x = np.zeros(n)` |
| \(\sum_{i=1}^{n} x_i\) | "sum of x i, from 1 to n" | add up all the entries | `x.sum()` |
| \(\prod_{i=1}^{n} x_i\) | "product" | multiply all the entries | `x.prod()` |
| \(\lvert x \rvert\) | "absolute value" | distance from zero | `abs(x)` |
| \(\lVert x \rVert\) | "norm of x" | the length of a vector | `np.linalg.norm(x)` |
| \(x \cdot y\) or \(x^{\top} y\) | "x dot y" | dot product | `x @ y` |
| \(X^{\top}\) | "X transpose" | swap rows and columns | `X.T` |
| \(A^{-1}\) | "A inverse" | the matrix that undoes `A` | `np.linalg.inv(A)` |
| \(I\) | "identity" | the matrix that changes nothing | `np.eye(n)` |
| \(f'(x)\) or \(\frac{df}{dx}\) | "f prime" | derivative: the slope of `f` | (numerical) `numerical_derivative(f, x)` |
| \(\frac{\partial f}{\partial x}\) | "partial f partial x" | slope with respect to `x`, others held fixed | |
| \(\nabla f\) | "nabla f" or "grad f" | the gradient: all partial derivatives in a vector | `numerical_gradient(f, x)` |
| \(\theta\) | "theta" | all of a model's parameters | |
| \(\eta\) or \(\alpha\) | "eta" or "alpha" | the learning rate | `lr` |
| \(\hat{y}\) | "y hat" | a prediction (as opposed to the truth `y`) | `y_pred` |
| \(\mu\) | "mu" | a mean | `x.mean()` |
| \(\sigma\), \(\sigma^2\) | "sigma", "sigma squared" | standard deviation, variance | `x.std()`, `x.var()` |
| \(P(A)\) | "probability of A" | how likely event `A` is | |
| \(P(A \mid B)\) | "probability of A given B" | probability of `A` once you know `B` happened | |
| \(E[X]\) | "expectation of X" | the long-run average of `X` | `x.mean()` (an estimate) |
| \(X \sim \mathcal{N}(\mu, \sigma^2)\) | "X is distributed as normal" | `X` follows a bell curve | `rng.normal(mu, sigma)` |
| \(\arg\min_x f(x)\) | "argmin" | the `x` that makes `f` smallest | `np.argmin` |
| \(\arg\max_x f(x)\) | "argmax" | the `x` that makes `f` largest | `np.argmax` |
| \(\approx\) | "approximately equal" | close, not exact | `np.isclose` |
| \(\leftarrow\) | "is assigned" | update a value | `x = x - ...` |
| \(\propto\) | "proportional to" | equal up to a constant factor | |
| \(\ln x\), \(\log x\) | "natural log" | in machine learning, `log` almost always means \(\ln\) | `np.log(x)` |
| \(e^x\), \(\exp(x)\) | "e to the x" | exponential | `np.exp(x)` |
| \(\epsilon\) | "epsilon" | a tiny number | `1e-8` |

## Greek letters you will meet

| Letter | Name | Letter | Name |
|---|---|---|---|
| \(\alpha\) | alpha | \(\mu\) | mu |
| \(\beta\) | beta | \(\pi\) | pi |
| \(\gamma\) | gamma | \(\rho\) | rho |
| \(\delta\), \(\Delta\) | delta (change) | \(\sigma\), \(\Sigma\) | sigma (std, sum) |
| \(\epsilon\) | epsilon | \(\tau\) | tau |
| \(\eta\) | eta | \(\phi\) | phi |
| \(\theta\) | theta | \(\omega\) | omega |
| \(\lambda\) | lambda | \(\nabla\) | nabla (gradient) |

## Shape conventions used in this course

| Name | Shape | Meaning |
|---|---|---|
| `X` | `(n, d)` | `n` examples (rows), `d` features (columns) |
| `y` | `(n,)` | one target per example |
| `w` | `(d,)` | one weight per feature |
| `W` | `(d_in, d_out)` | weights of a layer |
| `b` | `(d_out,)` or a scalar | bias |
| `X @ w + b` | `(n,)` | one prediction per example |
| `X @ W + b` | `(n, d_out)` | one output vector per example |

When a formula in a paper looks different from the code, the shapes are usually the reason. Papers often use column vectors, while data libraries put one example per row.

## Formulas from Phase 1

| Idea | Formula | Lesson |
|---|---|---|
| Norm (length) | \(\lVert a \rVert = \sqrt{a \cdot a}\) | [01](../phases/01-math/01-vectors-and-dot-products/index.md) |
| Dot product | \(a \cdot b = \sum_i a_i b_i = \lVert a\rVert \lVert b\rVert \cos\theta\) | [01](../phases/01-math/01-vectors-and-dot-products/index.md) |
| Cosine similarity | \(\dfrac{a \cdot b}{\lVert a\rVert\,\lVert b\rVert}\) | [01](../phases/01-math/01-vectors-and-dot-products/index.md) |
| Matrix product shape | \((m \times n)(n \times p) = (m \times p)\) | [02](../phases/01-math/02-matrices-and-transformations/index.md) |
| 2 by 2 determinant | \(ad - bc\) | [02](../phases/01-math/02-matrices-and-transformations/index.md) |
| Linear layer | \(XW + b\) | [02](../phases/01-math/02-matrices-and-transformations/index.md) |
| Derivative (limit) | \(\lim_{h\to0}\dfrac{f(x+h)-f(x)}{h}\) | [03](../phases/01-math/03-derivatives-and-gradients/index.md) |
| Central difference | \(\dfrac{f(x+h)-f(x-h)}{2h}\) | [03](../phases/01-math/03-derivatives-and-gradients/index.md) |
| Power rule | \(\dfrac{d}{dx}x^n = n x^{n-1}\) | [03](../phases/01-math/03-derivatives-and-gradients/index.md) |
| Sigmoid and its derivative | \(\sigma(z)=\dfrac{1}{1+e^{-z}}\), \(\ \sigma'(z)=\sigma(z)(1-\sigma(z))\) | [03](../phases/01-math/03-derivatives-and-gradients/index.md) |
| Chain rule | \(\dfrac{dy}{dx}=\dfrac{dy}{du}\cdot\dfrac{du}{dx}\) | [04](../phases/01-math/04-chain-rule/index.md) |
| MSE loss | \(L=\dfrac1n\sum_i(\hat y_i-y_i)^2\) | [04](../phases/01-math/04-chain-rule/index.md) |
| MSE gradient | \(\dfrac{\partial L}{\partial w}=\dfrac2n X^{\top}(Xw+b-y)\) | [04](../phases/01-math/04-chain-rule/index.md) |
| Logistic loss gradient | \(\dfrac{\partial L}{\partial z}=p-y\) | [04](../phases/01-math/04-chain-rule/index.md) |
| Normal density | \(\dfrac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}\) | [05](../phases/01-math/05-probability-basics/index.md) |
| Std of a mean of `n` | \(\sigma/\sqrt{n}\) | [05](../phases/01-math/05-probability-basics/index.md) |
| Bayes' rule | \(P(A\mid B)=\dfrac{P(B\mid A)P(A)}{P(B)}\) | [05](../phases/01-math/05-probability-basics/index.md) |
| Coin log-likelihood | \(k\ln p+(n-k)\ln(1-p)\) | [05](../phases/01-math/05-probability-basics/index.md) |
| Gradient descent | \(\theta\leftarrow\theta-\eta\nabla L(\theta)\) | [06](../phases/01-math/06-gradient-descent/index.md) |
| Stable step size | \(\eta<2/\lambda_{\max}\) | [06](../phases/01-math/06-gradient-descent/index.md) |
| Standardize | \(z=(x-\mu)/\sigma\) | [Phase 0](../phases/00-foundations/01-python-toolkit/index.md) |

## Tips for reading mathematics

- **Read the symbols aloud.** "Sum of x i from i equals 1 to n" is far less scary than the symbols.
- **Find the shapes.** Write the shape of every object next to it. Most confusion disappears.
- **Try tiny numbers.** Plug in `n = 2` and a few concrete values on paper before trusting a general formula.
- **Translate to code.** If you can write it in five lines of NumPy, you understand it.
- **Do not memorise.** Keep this page open and look things up. Fluency comes from use.
