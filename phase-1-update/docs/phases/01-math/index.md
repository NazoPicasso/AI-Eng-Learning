# Phase 1: Math for ML

Machine learning is applied mathematics, but you do not need a maths degree to start. You need four ideas used fluently: **vectors and matrices** (how data and models are represented), **derivatives** (how a model's error changes when you nudge it), the **chain rule** (how to push that through many layers), and **probability** (how to talk about uncertainty and where loss functions come from). Then one algorithm, **gradient descent**, ties them together.

Every lesson here builds the idea in code first, runs it on small examples, and then breaks it on purpose. The aim is intuition you can check, not proofs.

**Before you start:** [Phase 0](../00-foundations/index.md), especially NumPy (lesson 04) and the statistics from lesson 01.  
**Estimated time:** ~50 h (for a beginner studying part-time, including the mastery gates)

## What you will be able to do afterwards

- Compute and interpret dot products, norms and cosine similarity, and explain why high dimensions behave oddly.
- Read a matrix as a transformation, multiply matrices with the right shapes, and recognise singular and badly conditioned ones.
- Compute derivatives and gradients by hand and numerically, and use a gradient check to catch bugs.
- Apply the chain rule through a composition and explain what backpropagation is.
- Simulate random data reproducibly, apply Bayes' rule, and explain the link between likelihood and loss.
- Implement gradient descent, choose a learning rate, and explain why feature scaling matters.

## Lessons

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | [Vectors and dot products](01-vectors-and-dot-products/index.md) | Learn | Written |
| 02 | [Matrices and transformations](02-matrices-and-transformations/index.md) | Build | Written |
| 03 | [Derivatives and gradients](03-derivatives-and-gradients/index.md) | Learn | Written |
| 04 | [The chain rule](04-chain-rule/index.md) | Build | Written |
| 05 | [Probability and distributions](05-probability-basics/index.md) | Learn | Written |
| 06 | [Gradient descent](06-gradient-descent/index.md) | Build | Written |

## How the lessons connect

```mermaid
flowchart LR
  V["01 Vectors"] --> M["02 Matrices"]
  V --> D["03 Derivatives"]
  D --> C["04 Chain rule"]
  C --> G["06 Gradient descent"]
  M --> G
  P["05 Probability"] --> G
```

Lessons 01 and 02 are about **representation**: how data and model layers are written as arrays. Lessons 03 and 04 are about **change**: how the loss responds to each parameter. Lesson 05 is about **uncertainty**, and it explains why losses look the way they do. Lesson 06 uses all of them: a model, a loss, its gradient, and a loop.

## Phase project

[**Gradient descent visualizer**](project/index.md): build a command-line tool that draws the path gradient descent takes across a loss surface. It has an automatic grader.

## Maths you should be comfortable with first

- Solving simple equations and working with functions and their graphs.
- Exponents and logarithms (what \(e^x\) and \(\ln x\) are).
- Summation notation, \(\sum\).
- Python and NumPy from Phase 0.

If any of these feel shaky, spend an evening on the matching Khan Academy topic (Algebra, then Precalculus) before continuing. Calculus itself is taught from scratch in lesson 03.

## How to study maths in this course

- **Keep the [notation cheat sheet](../../cheatsheets/math-notation.md) open.** Unfamiliar symbols are the main barrier, not the ideas.
- **Work the small examples on paper first,** then run the code and compare.
- **Do not skip Break it.** The failures (a bad step size, a singular matrix, a forgotten path) teach more than the successes.
- **When stuck, watch the matching 3Blue1Brown video,** then come back and rebuild the code.
- **Say it aloud.** If you cannot explain a lesson to an imaginary friend, you are not done. That is what the [mastery gate](../../mastery.md) checks.

## Common problems

**"I have not done calculus since school."** Lesson 03 reviews everything you need. You will use only a handful of rules.

**"The symbols are overwhelming."** Use the cheat sheet, and read every formula aloud once.

**A random-number result differs from the lesson.** Check you are using the same seed, for example `np.random.default_rng(0)`. Results that depend on a seed are only comparable when the seed matches.

**Plots look slightly different from the images.** Fonts and minor styling vary by Matplotlib version. The shapes and trends should match.

**A learning-rate experiment gives `nan` or `inf`.** That is divergence (lesson 06, Break it #3). Reduce the learning rate.

## Phase checklist

- [ ] Every lesson's code runs from the repository root and its tests pass
- [ ] I passed the [mastery gate](../../mastery.md) for every lesson
- [ ] I can answer every "Check yourself" question from memory
- [ ] I can derive the gradient of mean squared error and of logistic loss on paper
- [ ] The gradient descent visualizer passes its grader and I can explain every line
