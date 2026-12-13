# 05 · Evaluating models: metrics and cross-validation

**Time:** ~9 h including the mastery gate · **Prereqs:** [03](../03-logistic-regression/index.md), [04](../04-decision-trees/index.md), [Phase 1 lesson 05](../../01-math/05-probability-basics/index.md) · **You'll keep:** `metrics_cv.py` with precision, recall, F1, ROC and AUC, cross-validation, and a demonstration of how leakage can make a worthless model look 88% accurate

## 1. The problem

"Accuracy: 96%" sounds good. But is it? It depends on what the other 4% are, on how common each class is, on how the score was measured, and on whether the same data was used to build and to judge the model. Choosing the right measurement, and measuring without fooling yourself, is as important as the model itself. Experienced practitioners spend more time on evaluation than on algorithms.

This lesson builds the standard toolkit: the confusion matrix and the metrics derived from it, the ROC curve for threshold-free comparison, cross-validation for stable estimates, and the one mistake, **leakage**, that quietly ruins more projects than any other.

## 2. Intuition

### The confusion matrix

For a yes/no problem, choose one class as the **positive** class, the one you care about finding. Every prediction is then one of four things:

| | predicted positive | predicted negative |
|---|---|---|
| **actually positive** | true positive (TP) | false negative (FN), a miss |
| **actually negative** | false positive (FP), a false alarm | true negative (TN) |

Which class is "positive" is *your decision*, and it changes the metrics. For tumour screening, positive should be **malignant**, because that is what you must not miss.

### The metrics

| Metric | Formula | Question it answers |
|---|---|---|
| **Accuracy** | \(\frac{TP+TN}{\text{all}}\) | what fraction of all predictions were right? |
| **Precision** | \(\frac{TP}{TP+FP}\) | of everything I flagged, how much was really positive? |
| **Recall** (sensitivity) | \(\frac{TP}{TP+FN}\) | of everything really positive, how much did I catch? |
| **Specificity** | \(\frac{TN}{TN+FP}\) | of everything really negative, how much did I leave alone? |
| **F1** | \(\frac{2PR}{P+R}\) | one number that is high only if *both* precision and recall are |

F1 is the **harmonic mean** of precision and recall, which is dominated by the smaller of the two. That is deliberate: flagging everything gives perfect recall and terrible precision, and F1 punishes it.

### Which metric? It depends on the cost of each mistake

- Screening for a serious disease: a miss (FN) is far worse than a false alarm, so **favour recall**.
- A spam filter that deletes mail: a false alarm (FP) loses a real message, so **favour precision**.
- Both matter and classes are imbalanced: **F1** (or precision and recall together).

No metric is "the" right one. You choose it from what the mistakes cost.

### The decision threshold is a dial

Most classifiers output a score or probability, and a **threshold** turns it into a yes/no. Lower the threshold and you flag more cases: recall rises and precision usually falls. Moving the threshold trades one kind of mistake for the other without retraining anything.

### ROC curve and AUC

Rather than commit to one threshold, sweep through *all* of them. The **ROC curve** plots, for each threshold, the true positive rate (recall) against the false positive rate (\(FP/(FP+TN)\)). A useless model hugs the diagonal; a perfect one goes straight up and across the top left.

The **AUC**, the area under that curve, has a neat meaning: it is the probability that a randomly chosen positive example gets a higher score than a randomly chosen negative one. 0.5 is a coin flip and 1.0 is perfect ranking. AUC measures how well a model *ranks*, regardless of threshold.

### Cross-validation

A single train/test split depends on luck, especially with little data (lesson 01, Break it #2). **k-fold cross-validation** repeats the exercise systematically:

1. Split the data into `k` folds (commonly 5).
2. For each fold: train a fresh model on the other `k-1` folds, and score it on the held-out fold.
3. Average the `k` scores, and look at their spread.

Every example is used for testing exactly once. **Stratified** folds keep the class proportions the same in every fold, which matters when one class is rare. Cross-validation is how you compare models and tune hyperparameters *without* touching the final test set.

### Leakage: the silent killer

**Data leakage** is any way information from outside the training data (usually from the test data) sneaks into model building. The model then looks better than it really is, and the optimism only shows up after deployment. Common forms:

- Standardizing (or imputing, or selecting features) using **all** the data before splitting.
- Duplicate or near-duplicate rows appearing on both sides of the split.
- A feature that is a disguised version of the answer, or only exists after the outcome is known.

The golden rule: **every step that learns something from data, including preprocessing and feature selection, must be fitted on the training part only.**

## 3. Build it

All the code is in [`code/metrics_cv.py`](code/metrics_cv.py).

```python
def precision(y_true, y_pred, positive=1):
    c = confusion_counts(y_true, y_pred, positive)
    return _div(c["tp"], c["tp"] + c["fp"])            # 0.0 if nothing was flagged

def roc_curve(y_true, scores):
    order = np.argsort(-scores, kind="stable")
    tps, fps = np.cumsum(y[order]), np.cumsum(1 - y[order])
    ...                                                 # one point per distinct score; ties move together
```

`auc` is the trapezoid area under that curve. `kfold_indices` and `stratified_kfold_indices` build the folds, and `cross_val_scores(make_model, X, y, k, metric)` trains a **fresh model per fold** (a factory function, so no information carries over). Two small classifiers, `NearestCentroid` and a `StandardizedCentroid` that standardizes using each training fold only, give us something to evaluate. In this lesson we flip scikit-learn's labels so **1 = malignant**.

A tiny confusion matrix computed by hand and by code:

```text
A tiny confusion matrix {'tp': 2, 'fp': 1, 'tn': 5, 'fn': 2}
  accuracy 0.70  precision 0.67  recall 0.50  specificity 0.83  f1 0.57
```

![Three panels: an ROC curve well above the diagonal; a histogram of test accuracy across 30 random splits with the cross-validation mean marked; and two bars showing that a leaky procedure scores about 0.88 on pure noise while the honest one scores about 0.48.](images/overview.png)

## 4. Use it

The tests check `roc_auc_score` against scikit-learn's, including data with many tied scores, where the handling of ties is easy to get wrong. The library equivalents:

| You built | scikit-learn |
|---|---|
| `confusion_counts` | `sklearn.metrics.confusion_matrix` |
| `precision`, `recall`, `f1_score` | `precision_score`, `recall_score`, `f1_score` |
| `roc_curve`, `roc_auc_score` | `sklearn.metrics.roc_curve`, `roc_auc_score` |
| `stratified_kfold_indices` | `sklearn.model_selection.StratifiedKFold` |
| `cross_val_scores` | `cross_val_score` |
| `StandardizedCentroid` (preprocessing inside the fold) | `make_pipeline(StandardScaler(), ...)` |

That last row is important. In scikit-learn the way to keep preprocessing inside each fold is a **Pipeline**, which lesson 07 uses.

## 5. Break it

### Break it #1: the accuracy paradox

A rare event: 1,000 cases, about 1% positive.

```text
Break it #1: the accuracy paradox (1,000 cases, about 1% positive)
  always says no                         accuracy 0.989  recall 0.00  precision 0.00  (positives in data: 11)
  flags 80% of cases, 4% false alarms    accuracy 0.960  recall 0.73  precision 0.18  (positives in data: 11)
```

The model that always says "no" is 99% accurate and catches nothing, which is worthless. The model that actually finds most of the positives has *lower accuracy*, because it raises false alarms. Accuracy rewarded the useless model. **On imbalanced data, accuracy is nearly meaningless; look at recall and precision.** (The second model's precision is low because positives are so rare: even a small false-alarm rate on 99% of the cases swamps the true hits.)

### Break it #2: the threshold is a dial

Breast cancer data, positive = malignant, a nearest-centroid classifier scored on 142 held-out tumours:

```text
Break it #2: the threshold is a dial (breast cancer, positive = malignant, 142 test tumours)
   threshold   flagged   precision   recall
       -3.0        74       0.676    1.000
       -1.0        50       0.860    0.860
        0.0        44       0.886    0.780
        1.0        32       1.000    0.640
        3.0        16       1.000    0.320
```

```text
  AUC on the test set: 0.976
```

Sliding the threshold from low to high moves smoothly from "flag nearly everything" (recall near 1, modest precision) to "flag very little" (high precision, recall collapsing). Which point to choose is a decision about costs, not a mathematical fact. The ROC curve above summarises all the thresholds at once, and its AUC (0.976 here) says the model ranks malignant tumours above benign ones very reliably.

### Break it #3: one split versus cross-validation

```text
Break it #3: one split versus cross-validation (nearest centroid, standardized)
  30 random splits : accuracy from 0.880 to 0.951 (std 0.019)
  5-fold CV        : [0.895, 0.93, 0.956, 0.921, 0.947]  mean 0.930  std 0.021
  majority-class baseline, 5-fold CV mean: 0.627
```

Across 30 random splits the single-split test accuracy wanders across several percentage points, while cross-validation reports the **mean and the spread** in one go. The histogram in the figure shows the same thing. Also note the majority-class baseline in the last line: any score should be read against it.

### Break it #4: leakage on pure noise

The setup: 50 examples, 1,000 random features, random labels. There is **nothing to learn**, so every honest estimate should be 0.5.

```text
Break it #4: leakage on pure noise (50 rows, 1,000 random features, random labels)
  select 10 features on ALL rows, then cross-validate : accuracy 0.882
  select 10 features inside each training fold        : accuracy 0.482
  the true accuracy of any model here is 0.5
```

*Leaky:* we first pick the 10 features that look best correlated with the labels, using **all** 50 rows, and only then cross-validate a classifier. It scores far above chance, on random noise. Why? With 1,000 random features, a few will correlate with any labelling by pure luck, and choosing them used the held-out rows' labels, so the "held-out" folds were never held out. *Honest:* the same selection is done inside each training fold only, and the score collapses to chance, which is the truth. This effect is real and has fooled published studies, especially in genetics and medical imaging with many features and few patients. **Whenever a step looks at the labels, it belongs inside the cross-validation loop.**

## Check yourself

1. Define precision and recall in one sentence each. What does lowering the threshold do to them?
2. A spam filter and a cancer screen: which would you tune for higher precision, and which for higher recall? Why?
3. Why is accuracy misleading when 1% of cases are positive?
4. What does an AUC of 0.5 mean? Of 1.0? What is the AUC measuring in words?
5. Why must the standardizer be fitted inside each cross-validation fold?
6. In the leakage experiment, what exactly was leaked, and from where?

## Evidence

- **Command:** `python docs/phases/02-classical-ml/05-evaluating-models/code/metrics_cv.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
A tiny confusion matrix {'tp': 2, 'fp': 1, 'tn': 5, 'fn': 2}
  accuracy 0.70  precision 0.67  recall 0.50  specificity 0.83  f1 0.57

Break it #1: the accuracy paradox (1,000 cases, about 1% positive)
  always says no                         accuracy 0.989  recall 0.00  precision 0.00  (positives in data: 11)
  flags 80% of cases, 4% false alarms    accuracy 0.960  recall 0.73  precision 0.18  (positives in data: 11)

Break it #2: the threshold is a dial (breast cancer, positive = malignant, 142 test tumours)
   threshold   flagged   precision   recall
       -3.0        74       0.676    1.000
       -1.0        50       0.860    0.860
        0.0        44       0.886    0.780
        1.0        32       1.000    0.640
        3.0        16       1.000    0.320

  AUC on the test set: 0.976

Break it #3: one split versus cross-validation (nearest centroid, standardized)
  30 random splits : accuracy from 0.880 to 0.951 (std 0.019)
  5-fold CV        : [0.895, 0.93, 0.956, 0.921, 0.947]  mean 0.930  std 0.021
  majority-class baseline, 5-fold CV mean: 0.627

Break it #4: leakage on pure noise (50 rows, 1,000 random features, random labels)
  select 10 features on ALL rows, then cross-validate : accuracy 0.882
  select 10 features inside each training fold        : accuracy 0.482
  the true accuracy of any model here is 0.5

saved: docs/phases/02-classical-ml/05-evaluating-models/images/overview.png
```

- **Tests:** `pytest docs/phases/02-classical-ml/05-evaluating-models -q` gives `21 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Which metric would you have reported before reading this? Did the leakage result feel like a trick or a genuine warning? What does your own field's version of "the positive class" look like? -->

## References

- scikit-learn user guide, "Metrics and scoring" and "Cross-validation".
- Ambroise and McLachlan (2002), "Selection bias in gene extraction on the basis of microarray gene-expression data", the classic account of the leakage effect shown here.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, section 7.10 ("The Wrong and Right Way to Do Cross-validation").

Next: [06 Overfitting and bias versus variance](../06-overfitting-and-bias-variance/index.md).
