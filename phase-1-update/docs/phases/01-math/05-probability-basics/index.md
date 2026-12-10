# 05 · Probability and distributions

**Time:** ~8 h including the mastery gate · **Prereqs:** [Phase 0, lesson 01](../../00-foundations/01-python-toolkit/index.md) (mean, variance), [03](../03-derivatives-and-gradients/index.md) · **You'll keep:** `probability_basics.py` including a normal-sample generator built from scratch, and the idea that connects probability to loss functions

## 1. The problem

Data is noisy, the world is uncertain, and models rarely answer with certainty. A spam filter says "93% likely spam". A language model assigns a probability to every possible next word. Even the training process is full of randomness: random starting weights, shuffled data, sampled mini-batches.

Probability is the language for all of this. In this lesson you need four things: how to **simulate** randomness reproducibly, how to **update beliefs** when evidence arrives (Bayes), what the **normal distribution** is and why it appears everywhere, and the idea of **likelihood**, which is where loss functions come from.

## 2. Intuition

### Random variables and distributions

A **random variable** is a quantity whose value depends on chance: the result of a coin flip, tomorrow's temperature, a model's noise. Its **distribution** says how likely each value is.

- **Bernoulli(p):** a coin that gives 1 with probability `p` and 0 otherwise. The yes/no outcomes of classification are Bernoulli.
- **Uniform(0, 1):** every number between 0 and 1 is equally likely. Computers produce these first, and everything else is built from them.
- **Normal (Gaussian)** with mean \(\mu\) and standard deviation \(\sigma\): the bell curve, with density

\[
\mathcal{N}(x;\mu,\sigma^2) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
\]

About 68% of values fall within one \(\sigma\) of the mean, 95% within two, and 99.7% within three.

### Expectation, variance

The **expectation** \(E[X]\) is the long-run average value. The **variance** is the expected squared distance from it, \(\mathrm{Var}(X) = E[(X - E[X])^2]\), the same quantity as in Phase 0 lesson 01, now seen as a property of a distribution and not just of a list.

### The law of large numbers

The average of many independent samples settles toward the true expectation. Flip a fair-ish coin 10 times and the fraction of heads can be far off. Flip it 10,000 times and it is close. This is why more data gives more reliable estimates, and why tiny test sets give misleading scores.

### The central limit theorem

Take the **average** of many independent random numbers, even ones that are not bell-shaped, and the averages follow a normal distribution. If each term has standard deviation \(\sigma\), the average of `n` of them has standard deviation \(\sigma/\sqrt{n}\). This is why the bell curve is everywhere: many real quantities are sums or averages of many small effects.

### Conditional probability and Bayes' rule

\(P(A \mid B)\) means "the probability of A **given that** B happened". Bayes' rule turns a conditional probability around:

\[
P(\text{sick} \mid \text{positive}) = \frac{P(\text{positive} \mid \text{sick})\,P(\text{sick})}{P(\text{positive})}
\]

with the denominator expanded as \(P(+\mid\text{sick})P(\text{sick}) + P(+\mid\text{healthy})P(\text{healthy})\). The **prior** \(P(\text{sick})\) matters as much as the test's accuracy.

### Likelihood: probability read backwards

Given a model with a parameter, a **probability** asks "how likely is this data?" A **likelihood** reads the same formula the other way round: "given this data, how plausible is each parameter value?" For `n` coin flips with `k` heads and head-probability `p`:

\[
P(\text{data}\mid p) = p^{k}(1-p)^{n-k}
\]

**Maximum likelihood estimation (MLE)** picks the `p` that makes the observed data most probable. In practice we maximise the **log** of this, which turns products into sums:

\[
\log P(\text{data}\mid p) = k\ln p + (n-k)\ln(1-p)
\]

For a coin, the maximum lands exactly on \(p = k/n\), the sample mean.

!!! tip "This is where loss functions come from"
    Take the **negative average log-likelihood** of your labels under a model's predicted probabilities and you get the cross-entropy loss. It is the same logistic loss you differentiated in lesson 04. Training a classifier is maximum likelihood estimation. Likewise, assuming normally distributed noise and maximising likelihood gives the mean squared error. Loss functions are not arbitrary choices. They are probability in disguise.

## 3. Build it

All the code is in [`code/probability_basics.py`](code/probability_basics.py).

**Reproducible randomness.** Always create a generator with a seed, `rng = np.random.default_rng(0)`, and pass it around. Same seed, same numbers, so your experiments (and the tests) can be repeated exactly. Never rely on unseeded global randomness in experiments you want to trust.

**A normal sampler from scratch.** The Box-Muller transform turns two uniform random numbers \(u_1, u_2\) into two independent standard normal numbers:

\[
z_0 = \sqrt{-2\ln u_1}\,\cos(2\pi u_2), \qquad z_1 = \sqrt{-2\ln u_1}\,\sin(2\pi u_2)
\]

```python
def box_muller(n, rng):
    m = (n + 1) // 2
    u1 = 1.0 - rng.random(m)      # in (0, 1], so log() is safe
    u2 = rng.random(m)
    r = np.sqrt(-2.0 * np.log(u1))
    z = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])
    return z[:n]
```

The code checks it against the facts above: the samples have mean about 0, standard deviation about 1, and the 68-95-99.7 fractions.

![Three panels: running averages of coin flips settling near 0.3; a histogram of averages matching a normal curve; and a log-likelihood curve peaking at the sample mean](images/probability.png)

The three panels show the law of large numbers, the central limit theorem, and the likelihood of a coin's head probability peaking at the observed fraction of heads.

## 4. Use it

| You built | Real tool |
|---|---|
| `box_muller` | `rng.normal(mu, sigma, size)` |
| `simulate_coin` | `rng.binomial(1, p, size)` or `rng.random(n) < p` |
| `normal_pdf` | `scipy.stats.norm.pdf` |
| `mle_grid` for a coin | the closed form `k / n` (the grid search just proves it) |

The sampler you wrote is the classic algorithm, but NumPy's built-in generator uses faster modern methods. Use the library in real work. Writing the transform once shows that "random normal numbers" is not magic: it is uniform randomness plus a bit of mathematics.

## 5. Break it

### Break it #1: the base-rate fallacy

A disease affects 1% of people. A test catches 99% of sick people (sensitivity) and correctly clears 99% of healthy people (specificity). You test positive. How worried should you be?

```text
Break it #1: Bayes' rule and the base-rate fallacy
  disease affects 1% of people; the test is 99% sensitive and 99% specific
  P(sick | positive) by Bayes : 0.5000
  by simulation (1M people)   : 0.5014
  rarer disease (0.1%)        : 0.0902
```

Most people guess 99%. The true answer is **50%**. Imagine 10,000 people: 100 are sick and 99 of them test positive, while of the 9,900 healthy people, 1% (99 people) also test positive. So 99 of the 198 positives are really sick. The prior matters enormously: for a rarer disease (0.1%) a positive result means only about 9% chance of being sick. The simulation of a million people agrees with the formula. Ignoring the **base rate** is one of the most common mistakes in reasoning about probabilities, in medicine and in evaluating classifiers on rare events.

### Break it #2: multiplying many probabilities

The likelihood of 2,000 coin flips is a product of 2,000 numbers smaller than 1:

```text
Break it #2: multiplying many probabilities underflows
  likelihood, plain product : 0.0
  log-likelihood            : -1231.9
```

The plain product underflows to exactly `0.0`, because the true value is far smaller than the smallest number a float can hold. The log-likelihood, a sum, is perfectly fine at about -1232. This is why machine learning always works with **log probabilities**, and why loss functions are written with logs. It is a numerical necessity, not a style choice.

### Break it #3: small samples are noisy

```text
Law of large numbers: estimating p = 0.3 from coin flips
  n=    10   estimate 0.2000   error 0.1000
  n=   100   estimate 0.3000   error 0.0000
  n= 10000   estimate 0.2987   error 0.0013
```

With 10 flips the estimate can be far from the truth, while with 10,000 it is close. (With a particular seed the 100-flip estimate can happen to land very near the truth by luck, so do not read too much into one run. The test suite checks this over 200 different seeds.) A test set of 30 examples, or a result from a single random seed, tells you much less than it appears to.

## Check yourself

1. What does the law of large numbers say, and what practical lesson does it give about test-set size?
2. The mean of 25 values, each with standard deviation 10, has what standard deviation?
3. In the screening example, why is the answer 50% and not 99%?
4. What is the difference between a probability and a likelihood?
5. Why do we use log-likelihood instead of likelihood?

## Evidence

- **Command:** `python docs/phases/01-math/05-probability-basics/code/probability_basics.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
Law of large numbers: estimating p = 0.3 from coin flips
  n=    10   estimate 0.2000   error 0.1000
  n=   100   estimate 0.3000   error 0.0000
  n= 10000   estimate 0.2987   error 0.0013

Break it #1: Bayes' rule and the base-rate fallacy
  disease affects 1% of people; the test is 99% sensitive and 99% specific
  P(sick | positive) by Bayes : 0.5000
  by simulation (1M people)   : 0.5014
  rarer disease (0.1%)        : 0.0902

Normal samples built from uniform numbers (Box-Muller)
  mean +0.0024   std 1.0010
  within 1 sigma: 0.6821   (theory 0.6827)
  within 2 sigma: 0.9538   (theory 0.9545)
  within 3 sigma: 0.9973   (theory 0.9973)

Central limit theorem: average of 30 uniform numbers
  mean 0.5001   std 0.0526   predicted std 0.0527

Maximum likelihood for a coin
  22 heads in 100 flips; sample mean 0.220; best p on the grid 0.220

Break it #2: multiplying many probabilities underflows
  likelihood, plain product : 0.0
  log-likelihood            : -1231.9

saved: docs/phases/01-math/05-probability-basics/images/probability.png
```

- **Tests:** `pytest docs/phases/01-math/05-probability-basics -q` gives `14 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Which answer to the screening question did you give before reading? Did "likelihood versus probability" take a second pass? What would you now check before trusting a result from a small test set? -->

## References

- Brown University's *Seeing Theory*, a visual introduction to probability and statistics (free online).
- StatQuest with Josh Starmer (video): probability, the normal distribution and maximum likelihood.
- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*, chapter 6.

Next: [06 Gradient descent](../06-gradient-descent/index.md).
