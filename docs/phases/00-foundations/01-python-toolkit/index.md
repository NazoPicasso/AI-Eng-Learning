# 01 · Python you actually need: stats from scratch

**Time:** ~6 h including the mastery gate · **Prereqs:** none · **You'll keep:** `stats_toolkit.py`, a passing test suite, and a failure you can explain

!!! note "This is a model lesson"
    It shows the shape every lesson should have. When you write your own version, rewrite the prose in your own words and fill in **What confused me** from your real experience. Do not publish mine as yours.

## 1. The problem

You have a column of numbers, say heights in centimetres, and a model that behaves badly when one feature is in the hundreds and another is between 0 and 1. Before any machine learning, you need to describe a pile of numbers (centre and spread) and rescale them. Libraries do this in one line, but if you cannot write it yourself you will not notice when it silently goes wrong.

## 2. Intuition

- The **mean** is the balance point of the data.
- The **variance** asks: on average, how far is each value from that balance point? Distances are squared so that values below the mean do not cancel values above it.
- The **standard deviation** is the square root of the variance, which puts the spread back into the original units.
- **Standardizing** subtracts the mean and divides by the standard deviation. Afterwards every feature has mean 0 and spread 1, so no feature dominates just because its units are bigger.

In symbols, for \(n\) values \(x_i\) with mean \(\mu\):

\[
\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2
\]

## 3. Build it

The whole toolkit is in [`code/stats_toolkit.py`](code/stats_toolkit.py). The important parts:

```python
def variance(xs, ddof=0):
    n = len(xs)
    if n - ddof <= 0:
        raise ValueError("not enough values for the requested ddof")
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (n - ddof)
```

Things worth noticing:

- It uses **two passes**: one to find the mean, one to measure distances from it.
- `ddof` ("delta degrees of freedom") switches between population variance (`0`) and sample variance (`1`). With the sample version you divide by \(n-1\), because a sample's own mean sits closer to its data than the true mean would.
- Bad input raises a clear `ValueError` instead of returning nonsense.

## 4. Use it

NumPy does the same job. The demo script checks that your version agrees with it:

```python
import numpy as np
np.var([150, 160, 165, 170, 185])   # 134.0, same as variance(...)
```

NumPy is faster on large arrays and works on whole matrices at once. The point of building it first is that you now know what `np.var` and `np.std` are computing, and what their `ddof` argument means.

## 5. Break it

There is a shortcut formula for variance you will see in textbooks: the mean of the squares minus the square of the mean. It is implemented here as `variance_naive`. Both formulas are algebraically identical. Now shift the data by a billion:

```python
shifted = [1e9 + d for d in (4.0, 7.0, 13.0, 16.0)]
```

Shifting every value by the same amount cannot change the spread, so the true variance is still 22.5.

- **Expected:** both functions return 22.5.
- **Actual:** `variance` returns 22.5, `variance_naive` returns **0.0**.
- **Why:** each squared value is around \(10^{18}\), and floating-point numbers that large cannot represent differences of a few units. Subtracting two huge, nearly equal numbers wipes out all the information. This is called *catastrophic cancellation*. The two-pass version avoids it because it subtracts the mean *before* squaring, so the numbers stay small.

The lesson to keep: algebraically equal formulas are not always numerically equal.

## Check yourself

1. Why do we square the distances instead of just averaging them?
2. When would you use `ddof=1` instead of `ddof=0`?
3. What happens if you standardize a column where every value is the same? Why is raising an error better than returning zeros?
4. In your own words, why did the naive formula fail on the shifted data?

## Evidence

- **Command:** `python docs/phases/00-foundations/01-python-toolkit/code/stats_toolkit.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
data         : [150.0, 160.0, 165.0, 170.0, 185.0]
mean         : 166.0
variance     : 134.0
std          : 11.5758
standardized : [-1.382, -0.518, -0.086, 0.346, 1.641]

shifted data, true variance is 22.5
two-pass     : 22.5
naive        : 0.0

numpy agrees : True
```

- **Tests:** `pytest docs/phases/00-foundations/01-python-toolkit -q` gives `9 passed`

## What confused me

*Replace this with your own notes. Prompts to get you started:*

- Which part did you have to read three times?
- What did you assume at the start that turned out to be wrong?
- What would you tell yourself an hour before you began?

## References

- 3Blue1Brown, the "Essence of linear algebra" and statistics-adjacent videos, for intuition.
- The NumPy documentation for `numpy.var`, especially the `ddof` parameter.
- Any numerical-computing text on catastrophic cancellation, to go deeper on the Break it section.

Next: lesson 02, The terminal and git (planned).
