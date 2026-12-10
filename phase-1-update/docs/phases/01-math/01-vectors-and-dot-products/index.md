# 01 · Vectors and dot products

**Time:** ~6 h including the mastery gate · **Prereqs:** [Phase 0](../../00-foundations/index.md), especially [NumPy basics](../../00-foundations/04-numpy-basics/index.md) · **You'll keep:** `vector_ops.py`, a tiny document search engine, and a feel for why high dimensions behave strangely

## 1. The problem

Machine learning turns everything into lists of numbers: a house becomes (size, bedrooms, age), a sentence becomes a count of each word, a photo becomes a grid of brightness values. Once things are numbers, two questions keep coming back:

1. **How similar are these two things?** (search, recommendations, clustering, and later the embeddings behind language models)
2. **How does a model turn many features into one prediction?**

Both are answered by the same small operation, the **dot product**. If you understand it deeply, a large part of the rest of this course becomes easier.

## 2. Intuition

### What a vector is

A **vector** is an ordered list of numbers. You can picture it two ways, and you should keep both in your head:

- as a **point** in space, such as `(4, 1)` on a map, or
- as an **arrow** from the origin to that point, with a length and a direction.

The number of entries is its **dimension**. A house with 3 features is a 3-dimensional vector. A word-count vector over a 50,000-word vocabulary is 50,000-dimensional. We cannot draw that, but the maths works exactly the same way.

Two operations are used constantly: **adding** vectors (add entry by entry, which is the same as placing arrows tip to tail) and **scaling** a vector (multiply every entry by a number, which stretches or flips the arrow).

### Length

The **norm** (length) of a vector is Pythagoras' theorem in any number of dimensions:

\[
\lVert a \rVert = \sqrt{a_1^2 + a_2^2 + \dots + a_n^2}
\]

The distance between two points `a` and `b` is the length of their difference, \(\lVert a - b \rVert\).

### The dot product

Multiply matching entries and add them up:

\[
a \cdot b = a_1 b_1 + a_2 b_2 + \dots + a_n b_n
\]

The same number has a geometric meaning, where \(\theta\) is the angle between the two arrows:

\[
a \cdot b = \lVert a \rVert \, \lVert b \rVert \cos\theta
\]

That second formula explains the sign. If the arrows point roughly the same way the dot product is positive. If they are perpendicular it is exactly zero. If they point in roughly opposite directions it is negative. The dot product measures **how much two vectors agree**, scaled by their lengths.

### Cosine similarity

Rearranging the formula above gives the angle without the lengths getting in the way:

\[
\cos\theta = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}
\]

This is **cosine similarity**. It is 1 for the same direction, 0 for perpendicular, and -1 for opposite. It ignores how long the vectors are, which is exactly what you want when you care about *what* a document is about and not *how long* it is.

| Measure | What it captures | Use it when |
|---|---|---|
| Dot product | direction **and** length | length is meaningful (for example, a model's weighted sum) |
| Cosine similarity | direction only | you compare topics or meaning and not size |
| Euclidean distance | how far apart the points are | absolute position matters |

### Projection

The **projection** of `a` onto `b` is the part of `a` that points along `b`: the shadow `a` casts on `b`'s line. Whatever is left over is perpendicular to `b`.

\[
\text{proj}_b(a) = \frac{a \cdot b}{b \cdot b}\; b
\]

### A linear model is a dot product

The simplest prediction model, which Phase 2 builds properly, is

\[
\hat{y} = w \cdot x + b
\]

where `x` holds the features, `w` holds one learned weight per feature, and `b` is a constant offset. Training a linear model means finding good values of `w` and `b`.

## 3. Build it

All the code is in [`code/vector_ops.py`](code/vector_ops.py), in plain Python first.

```python
def dot(a, b):
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a))

def cosine_similarity(a, b):
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine similarity is undefined for the zero vector")
    return dot(a, b) / (na * nb)
```

Notice that `norm` is built *from* `dot`, and that the zero vector has no direction, so cosine similarity refuses it with a clear message.

![Two arrows a and b, with a green segment showing the projection of a onto b](images/vectors.png)

The picture shows `a = (4, 1)` and `b = (2, 3)`. Their dot product is 11, the angle between them is about 42 degrees, and the green segment is the projection of `a` onto `b`. The dashed line from the tip of `a` to the green segment is the perpendicular leftover.

### A tiny search engine

Here is the first real use. A **bag-of-words** vector counts how often each vocabulary word appears:

```python
VOCAB = ["bank", "money", "loan", "cat", "dog", "fish", "food", "pet"]
bag_of_words("bank bank cat")   # [2, 0, 0, 1, 0, 0, 0, 0]
```

To search, turn the query and every document into vectors, score each document against the query, and sort. `rank(query, corpus, metric)` does exactly that, with either the raw dot product or cosine similarity. The next sections show that this choice matters.

## 4. Use it

NumPy provides the same operations, and the demo script checks that your versions agree with it:

| You built | NumPy |
|---|---|
| `dot(a, b)` | `np.dot(a, b)` or `a @ b` |
| `norm(a)` | `np.linalg.norm(a)` |
| `euclidean_distance(a, b)` | `np.linalg.norm(a - b)` |
| `cosine_similarity(a, b)` | `a @ b / (np.linalg.norm(a) * np.linalg.norm(b))` |

Scikit-learn (Phase 2) has a ready-made `cosine_similarity` for whole tables of vectors at once. And the idea scales up: modern search engines and the retrieval systems built on language models (Phase 5) represent text as vectors of hundreds or thousands of numbers called **embeddings**, then compare them with exactly the cosine similarity you just wrote.

## 5. Break it

### Break it #1: dot product and cosine rank differently

Search for `"bank loan"` among three documents. The first is an exact match. The second mentions banks and loans many times but is long and padded with other words:

```text
Break it #1: ranking documents for the query 'bank loan'
  by dot:
     6.000  bank bank bank money money money loan loan loan cat food pet
     2.000  bank loan
     0.000  cat food pet dog fish
  by cosine:
     1.000  bank loan
     0.775  bank bank bank money money money loan loan loan cat food pet
     0.000  cat food pet dog fish
```

By raw dot product the long, repetitive document wins (score 6 versus 2), because repeated words and sheer length inflate it. By cosine similarity the exact match wins with a perfect 1.0. Neither is "wrong". They answer different questions. But if you use the dot product when you meant cosine, long documents will win every search for no good reason.

### Break it #2: random vectors in high dimensions

Draw pairs of random vectors in `d` dimensions and look at the cosine between them:

```text
Break it #2: random vectors in d dimensions
      d   cos_mean  cos_std  1/sqrt(d)  min_dist/max_dist
      2   +0.0002   0.7132   0.7071     0.008
     10   +0.0086   0.3123   0.3162     0.162
    100   -0.0025   0.0997   0.1000     0.636
   1000   -0.0005   0.0318   0.0316     0.864
```

![Log-log plot: the spread of the cosine between random vectors falls along the line 1 over square root of d](images/dimensions.png)

Two surprises. First, the spread of the cosine shrinks like \(1/\sqrt{d}\), so in 1,000 dimensions two random vectors are almost exactly perpendicular. Second, the nearest and farthest pairs end up at nearly the same distance (the last column heads toward 1). In very high dimensions everything is roughly equally far from everything else, and "nearest neighbour" becomes much less informative. This is sometimes called the **curse of dimensionality**, and it is why dimensionality and good features matter so much in machine learning.

### Break it #3: the zero vector

```text
Break it #3: the zero vector
  ValueError: cosine similarity is undefined for the zero vector
```

A vector with no length has no direction, so its angle with anything is meaningless. Failing loudly with a clear message beats returning `nan` and letting a wrong number flow through your program.

!!! note "A floating-point detail"
    For two parallel vectors the cosine can round to 0.9999999999999998 or 1.0000000000000002. Taking `acos` of the second one is a math domain error, so `angle_degrees` clamps the value into [-1, 1] first. Even then, `acos` is touchy near 1, so a "0 degree" angle can come out as about 0.000001. The tests allow for this.

## Check yourself

1. What does the sign of a dot product tell you? What does it mean when it is exactly zero?
2. Why does cosine similarity ignore the length of the vectors, and when is that what you want?
3. Two documents have the same topic, but one is ten times longer. Which measure says they are similar, and which does not?
4. A linear model predicts `w . x + b`. If you double every weight, what happens to the prediction?
5. Why do nearest-neighbour methods get harder as the number of dimensions grows?

## Evidence

- **Command:** `python docs/phases/01-math/01-vectors-and-dot-products/code/vector_ops.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
a . b                : 11.0
norm(a)              : 4.1231
cosine(a, b)         : 0.7399
angle (degrees)      : 42.27
projection of a on b : [1.692, 2.538]
distance(a, b)       : 2.8284
numpy agrees         : True True

linear model: w=[2, 0.5], x=[3, 4], b=1 -> 9.0

Break it #1: ranking documents for the query 'bank loan'
  by dot:
     6.000  bank bank bank money money money loan loan loan cat food pet
     2.000  bank loan
     0.000  cat food pet dog fish
  by cosine:
     1.000  bank loan
     0.775  bank bank bank money money money loan loan loan cat food pet
     0.000  cat food pet dog fish

Break it #2: random vectors in d dimensions
      d   cos_mean  cos_std  1/sqrt(d)  min_dist/max_dist
      2   +0.0002   0.7132   0.7071     0.008
     10   +0.0086   0.3123   0.3162     0.162
    100   -0.0025   0.0997   0.1000     0.636
   1000   -0.0005   0.0318   0.0316     0.864

Break it #3: the zero vector
  ValueError: cosine similarity is undefined for the zero vector

saved plots to docs/phases/01-math/01-vectors-and-dot-products/images
```

- **Tests:** `pytest docs/phases/01-math/01-vectors-and-dot-products -q` gives `14 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Did the arrow picture or the list-of-numbers picture click first? When did dot product versus cosine finally make sense? What surprised you about high dimensions? -->

## References

- 3Blue1Brown, *Essence of linear algebra*: the videos on vectors, linear combinations and dot products.
- Khan Academy, Linear algebra, for the same ideas at a slower pace.
- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* (free online), chapters 2 and 3.

Next: [02 Matrices and transformations](../02-matrices-and-transformations/index.md).
