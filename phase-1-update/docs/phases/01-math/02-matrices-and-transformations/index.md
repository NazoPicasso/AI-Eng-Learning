# 02 · Matrices and transformations

**Time:** ~7 h including the mastery gate · **Prereqs:** [01 Vectors and dot products](../01-vectors-and-dot-products/index.md) · **You'll keep:** `matrix_ops.py`, including a shape-checked `linear_layer`, and the picture of a matrix as a machine that moves space

## 1. The problem

A single dot product combines one list of features into one number. Real models need many of them at once: many outputs from many inputs, for many examples at a time. Writing loops for that would be slow and unreadable.

A **matrix** is the tool for it. A matrix multiplication is a whole bunch of dot products organised in a grid. It is also the single most important operation in this course: every layer of a neural network is a matrix multiplication plus a bias, and a language model is mostly stacks of them.

## 2. Intuition

### A matrix is a table of numbers, and a function

As a table, a matrix with `m` rows and `n` columns has shape `(m, n)`. As a function, it takes a vector with `n` entries and returns a vector with `m` entries. In two dimensions, a 2 by 2 matrix moves every point of the plane somewhere else.

### The one picture to remember

> **The columns of a matrix are where the basis arrows land.**

The two basic arrows in the plane are `e1 = (1, 0)` (pointing right) and `e2 = (0, 1)` (pointing up). Multiplying a matrix by `e1` gives its first column, and by `e2` gives its second. Every other vector is a mix of those two, so once you know where they land, you know where everything lands.

![Five panels showing an L-shape transformed by identity, a rotation, a scaling, a shear and a singular matrix. A red arrow and a green arrow show where the two basis vectors land.](images/transformations.png)

Read the picture left to right:

- **Identity:** nothing moves. The columns are `(1, 0)` and `(0, 1)`.
- **Rotation:** everything turns. Lengths and angles are preserved.
- **Scaling:** stretches along each axis. Here it is wider and flatter.
- **Shear:** slides each point sideways in proportion to its height. The area does not change, but the shape does.
- **Singular:** both arrows land on the **same line**. The whole plane is squashed flat. We will come back to this.

### Multiplying matrices

For a matrix `A` of shape `(m, n)` and `B` of shape `(n, p)`, the product `AB` has shape `(m, p)`, and entry `(i, j)` is the dot product of row `i` of `A` with column `j` of `B`. The inner sizes must match, like this:

\[
(m \times \underline{n})\,(\underline{n} \times p) = (m \times p)
\]

Two ideas to keep:

- Multiplying matrices means **doing the transformations one after another**. `AB` applies `B` first, then `A`.
- Therefore **order matters**. `AB` is generally not the same as `BA`.

### Determinant, inverse, and singular matrices

- The **determinant** of a 2 by 2 matrix `[[a, b], [c, d]]` is \(ad - bc\). Its size says by what factor the matrix scales areas. A negative sign means the plane was flipped over.
- The **inverse** \(A^{-1}\) undoes the transformation: \(A^{-1}A = I\).
- If the determinant is **zero**, the matrix squashes the plane onto a line (or a point). Information is destroyed, so it cannot be undone. Such a matrix is **singular** and has no inverse.
- A matrix that is *almost* singular has a huge **condition number**. It does have an inverse on paper, but any tiny error in the input gets magnified enormously in the answer.

### Matrices as layers

Put one example per **row** and one feature per **column**, so `X` has shape `(n_examples, n_features)`. A layer with a weight matrix `W` of shape `(n_features, n_outputs)` and a bias vector `b` computes

\[
\text{output} = X W + b
\]

which gives `(n_examples, n_outputs)`: one prediction vector per example, all at once. Each entry is a dot product between one example and one column of `W`, which is exactly lesson 01's linear model repeated many times. This is a neural-network layer, minus the activation function you will add in Phase 3.

## 3. Build it

All the code is in [`code/matrix_ops.py`](code/matrix_ops.py).

**Matrix multiplication with loops**, to see that it really is just dot products:

```python
def matmul_loops(A, B):
    m, n = len(A), len(A[0])
    n2, p = len(B), len(B[0])
    if n != n2:
        raise ValueError(f"shape mismatch: ({m}, {n}) cannot multiply ({n2}, {p})")
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(p)] for i in range(m)]
```

**Transformations** are small functions that return matrices: `rotation(degrees)`, `scaling(sx, sy)` and `shear(k)`. The rotation matrix for an angle \(\theta\) is

\[
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
\]

**Applying to many points.** The maths writes points as columns (`M p`), but our data has one point per row. So the code uses `points @ M.T`, which does the same thing for all points at once.

**The layer**, with shape checks that say what went wrong:

```python
def linear_layer(X, W, b):
    ...
    if X.shape[1] != W.shape[0]:
        raise ValueError(f"X has {X.shape[1]} features but W expects {W.shape[0]}: "
                         f"shapes {X.shape} and {W.shape}")
    return X @ W + b
```

Shape errors are the most common bug in machine learning code. A message that names both shapes turns a ten-minute hunt into a ten-second fix.

## 4. Use it

| You built | Real tool |
|---|---|
| `matmul` | `A @ B` or `np.matmul(A, B)` |
| `det2` | `np.linalg.det(A)` |
| `inverse2` | `np.linalg.inv(A)` |
| `condition_number` | `np.linalg.cond(A)` |
| solving `A x = b` | `np.linalg.solve(A, b)` |

!!! tip "Prefer `solve` over `inv`"
    To solve `A x = b`, call `np.linalg.solve(A, b)` and not `np.linalg.inv(A) @ b`. It is faster and more accurate, because it never forms the inverse explicitly.

The framework layers you will meet in Phase 3 are this same operation. One detail to know now: PyTorch's `nn.Linear` stores its weights with shape `(out_features, in_features)` and computes `x @ W.T + b`, the transposed layout of our `W`. The mathematics is identical, and only the bookkeeping differs.

One idea for later: for some matrices there are special directions that are only stretched, not turned. They are called **eigenvectors**, and `np.linalg.eig` finds them. They show up in dimensionality reduction and in analysing why training behaves the way it does. You do not need them yet.

## 5. Break it

### Break it #1: order matters

Rotate 90 degrees then scale, versus scale then rotate, applied to the point `(1, 0)`:

```text
Break it #1: order matters
  rotate(90) after scale(2,1) on (1,0): [0.0, 2.0]
  scale(2,1) after rotate(90) on (1,0): [0.0, 1.0]
```

Different answers, because matrix multiplication is not commutative. In a neural network the order of layers is therefore part of the design, not a detail.

### Break it #2: wrong shapes

```text
Break it #2: wrong shapes
  ValueError: X has 3 features but W expects 4: shapes (2, 3) and (4, 2)
```

The first two lines of any shape-error investigation: print both `.shape` values, and check that the inner sizes match.

### Break it #3: singular and nearly singular

```text
Break it #3: singular and nearly singular matrices
  det([[1,2],[2,4]]) = 0.0
  ValueError: matrix is singular (determinant 0); it has no inverse
  numpy LinAlgError: Singular matrix
  condition number of the nearly singular matrix: 2.50e+08
  solve with b=[3, 6.0000001] -> [1.0, 1.0]
  solve with b=[3, 6.0000002] -> [-1.0, 2.0] (b changed by 1e-7)
```

Read this block carefully. A singular matrix has determinant 0 and no inverse, and both our function and NumPy refuse to invert it. But the *nearly* singular matrix is the dangerous one: nothing crashes, yet its condition number is about 250 million, and changing the right-hand side by one ten-millionth moves the answer from `(1, 1)` to `(-1, 2)`. When data is almost redundant, for example two features that are nearly copies of each other, models can become wildly unstable. Phase 2 returns to this.

## Check yourself

1. Matrix `A` has shape `(5, 3)` and `B` has shape `(3, 2)`. What is the shape of `AB`? Can you compute `BA`?
2. What do the two columns of a 2 by 2 matrix tell you geometrically?
3. If a matrix has determinant 0, what does it do to the plane, and why can it not be undone?
4. Why is `np.linalg.solve(A, b)` preferred over multiplying by an inverse?
5. In `X @ W + b`, what are the shapes of `X`, `W`, `b` and the result for 100 examples, 4 features and 3 outputs?

## Evidence

- **Command:** `python docs/phases/01-math/02-matrices-and-transformations/code/matrix_ops.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
A @ B (loops) : [[2, 1], [4, 3]]
A @ B (numpy) : [[2.0, 1.0], [4.0, 3.0]]

rotation(90) @ (1, 0) : [0.0, 1.0]
det(scaling(2, 3))    : 6.0
inverse of rotation(30) == its transpose : True

linear_layer output shape : (2, 2)
[[ 4.5  4.5]
 [10.5 10.5]]

Break it #1: order matters
  rotate(90) after scale(2,1) on (1,0): [0.0, 2.0]
  scale(2,1) after rotate(90) on (1,0): [0.0, 1.0]

Break it #2: wrong shapes
  ValueError: X has 3 features but W expects 4: shapes (2, 3) and (4, 2)

Break it #3: singular and nearly singular matrices
  det([[1,2],[2,4]]) = 0.0
  ValueError: matrix is singular (determinant 0); it has no inverse
  numpy LinAlgError: Singular matrix
  condition number of the nearly singular matrix: 2.50e+08
  solve with b=[3, 6.0000001] -> [1.0, 1.0]
  solve with b=[3, 6.0000002] -> [-1.0, 2.0] (b changed by 1e-7)

saved: docs/phases/01-math/02-matrices-and-transformations/images/transformations.png
```

- **Tests:** `pytest docs/phases/01-math/02-matrices-and-transformations -q` gives `13 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Did "columns are where the basis vectors land" make sense at once? Which shape error did you hit first? When did the idea of a singular matrix feel real? -->

## References

- 3Blue1Brown, *Essence of linear algebra*: the videos on linear transformations, matrix multiplication as composition, the determinant and inverse matrices.
- MIT OpenCourseWare 18.06, Gilbert Strang's linear algebra lectures.
- NumPy documentation for `numpy.linalg`.

Next: [03 Derivatives and gradients](../03-derivatives-and-gradients/index.md).
