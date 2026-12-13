# Phase 2: Classical ML

The models in this phase (linear and logistic regression, decision trees) still power a large share of real-world machine learning, and they are the best place to learn the **habits** that every later model depends on: separating training from testing, beating a baseline, measuring honestly, and noticing when you are fooling yourself.

Each lesson builds the model or the tool by hand first, then compares it with scikit-learn, then breaks it on purpose. The thread running through the phase is **honest evaluation**: a model's score only means something if the data it was judged on played no part in building it.

**Before you start:** [Phase 1](../01-math/index.md), especially gradient descent (lesson 06) and probability (lesson 05), and [Phase 0](../00-foundations/index.md) for NumPy, pandas and testing.  
**Estimated time:** ~60 h (for a beginner studying part-time, including the mastery gates)

## What you will be able to do afterwards

- Explain what a model, a loss, a hyperparameter and a train/validation/test split are, and why the split matters.
- Fit a linear regression by the normal equations and by gradient descent, interpret its coefficients, and spot collinearity, outliers and extrapolation.
- Train a logistic regression classifier, explain log-loss and the decision boundary, and explain why regularization matters.
- Build a decision tree from impurity and explain why trees overfit and why they are unstable.
- Choose between accuracy, precision, recall, F1 and AUC for a given problem, and use cross-validation properly.
- Recognise data leakage and winner's-curse effects, and build a pipeline that avoids them.
- Diagnose underfitting and overfitting with learning curves, and decompose error into bias, variance and noise.

## Lessons

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | [What machine learning actually is](01-what-is-ml/index.md) | Learn | Written |
| 02 | [Linear regression from scratch](02-linear-regression/index.md) | Build | Written |
| 03 | [Logistic regression and classification](03-logistic-regression/index.md) | Build | Written |
| 04 | [Decision trees](04-decision-trees/index.md) | Build | Written |
| 05 | [Evaluating models: metrics and cross-validation](05-evaluating-models/index.md) | Build | Written |
| 06 | [Overfitting and bias vs variance](06-overfitting-and-bias-variance/index.md) | Learn | Written |
| 07 | [Your first end-to-end pipeline](07-first-ml-pipeline/index.md) | Build | Written |

## How the lessons connect

```mermaid
flowchart LR
  A["01 What is ML"] --> B["02 Linear regression"]
  A --> C["03 Logistic regression"]
  A --> D["04 Decision trees"]
  B --> F["06 Overfitting"]
  C --> E["05 Evaluation"]
  D --> E
  E --> G["07 Pipeline"]
  F --> G
```

Lesson 01 sets up the vocabulary and the habit of a held-out test set. Lessons 02 to 04 give you three model families that differ in what they can represent. Lessons 05 and 06 are about **knowing whether a model is any good**: measuring it (05) and understanding why it fails (06). Lesson 07 combines everything into one honest workflow.

## Phase project

[**An honest end-to-end pipeline**](project/index.md): build a complete, leakage-proof classification pipeline for the breast cancer dataset, with a saved report. It has an automatic grader.

## The datasets

| Dataset | Used in | Notes |
|---|---|---|
| Study sessions (80 students) | lessons 01, 02 | the **synthetic** table from [Phase 0, lesson 05](../00-foundations/05-data-and-plots/index.md); we know the rule that generated it |
| Iris flowers (150 rows, 4 features) | lesson 04 | bundled with scikit-learn |
| Breast cancer measurements (569 rows, 30 features) | lessons 03, 04, 05, 07 and the project | bundled with scikit-learn, which documents its source and licence |
| Synthetic blobs, noisy sine curve, random noise | lessons 03, 04, 05, 06, 07 | generated in the code so we know the truth |

!!! warning "A teaching dataset, not medical advice"
    The breast cancer data is used because it is small, clean and well known. A tutorial model is **not** a medical device, and real clinical models need far more validation than anything here.

## How to study this phase

- **Run every script before reading its output block.** Predict what you expect, then compare.
- **Do not skip Break it.** The failures (a memoriser that looks perfect, a leaky pipeline that scores 88% on noise, a winner's curse) are the point of the phase.
- **Write the evaluation sentence first.** Before building any model, write down the metric and the baseline.
- **Keep the test set sacred.** If you catch yourself looking at it to decide something, stop and use cross-validation.

## Common problems

**Numbers differ slightly from the lessons.** Random splits come from NumPy's generator, so exact figures can differ slightly between NumPy versions. The conclusions and the relationships the tests check should not change.

**`ModuleNotFoundError: No module named 'sklearn'`.** scikit-learn is new in this phase. Activate your virtual environment and run `python -m pip install -r requirements.txt` again.

**Convergence warnings from scikit-learn.** Usually harmless, and often a sign that features need scaling. Standardize, or raise `max_iter`.

**My cross-validation score is much higher than my test score.** Suspect leakage first: was anything fitted on data that included the held-out rows?

**The tests take a while.** Lessons 06 and 07 run many repeated experiments. A few seconds each is normal.

## Phase checklist

- [ ] Every lesson's code runs from the repository root and its tests pass
- [ ] I passed the [mastery gate](../../mastery.md) for every lesson
- [ ] I can answer every "Check yourself" question from memory
- [ ] I can write the recipe from lesson 07 from memory and say where leakage can sneak in
- [ ] The Phase 2 project passes its grader and I can explain every line
