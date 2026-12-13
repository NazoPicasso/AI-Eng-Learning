# 07 · Your first end-to-end pipeline

**Time:** ~8 h including the mastery gate · **Prereqs:** every earlier lesson in this phase · **You'll keep:** `pipeline_demo.py`, a complete, leakage-proof workflow from raw data to a saved report, and a checklist you can reuse on any tabular problem

## 1. The problem

You now know the pieces: splits, baselines, models, metrics, cross-validation, regularization. The remaining skill is **assembly**: putting them together in the right order so the final number is honest. Most real-world failures are not bad algorithms. They are a test set that was touched too early, a preprocessing step fitted on the wrong data, a missing baseline, or a result nobody can reproduce.

This lesson builds one complete project on a real dataset, the breast cancer measurements from scikit-learn (569 tumours, 30 numeric features), where **1 means malignant**. It is a fine place to practise because the dataset is small, well understood and bundled with the library, and a serious reminder that a model's mistakes can have consequences. **This is a teaching exercise, not a medical device.** Real clinical models need far more validation than any tutorial covers.

## 2. Intuition

### The recipe

```mermaid
flowchart TB
  A["1. Define the task<br/>and the metric"] --> B["2. Lock away a test set<br/>(stratified, seeded)"]
  B --> C["3. Build a baseline"]
  C --> D["4. Compare candidate models<br/>with cross-validation<br/>on TRAINING data only"]
  D --> E["5. Refit the winner<br/>on all training data"]
  E --> F["6. Look at the test set<br/>ONCE"]
  F --> G["7. Report honestly<br/>(and save it)"]
```

**1. Define the task and the metric.** Here: classify tumours, positive class = malignant. Missing a malignant tumour is the worst error, so we track **recall**, and use **F1** to compare models so that flagging everything does not win.

**2. Lock away a test set.** A stratified split (each class split separately, so both halves keep the class balance), with a fixed random seed. After this step, nobody touches the test rows until step 6.

**3. Build a baseline.** "Always predict benign" is right about 63% of the time on this data. Any real model must clearly beat that, and the baseline's F1 for malignant is 0.

**4. Compare candidates with cross-validation on the training data.** A baseline, nearest centroid, and logistic regression with three penalty strengths. Every candidate is a `Pipeline`: a standardizer followed by a model, so the standardizer is refitted inside every fold and cannot leak.

**5. Refit the winner** on the whole training set.

**6. Look at the test set once.** One evaluation, one set of numbers. If you look at it, change something and look again, you have turned the test set into a validation set, and you need a fresh one.

**7. Report honestly.** Show the confusion matrix and not just accuracy, the baseline next to the model, the uncertainty, and the settings needed to reproduce it.

### Reproducibility

A result nobody can regenerate is an anecdote. Fix the seed, record the library versions and the split, and **save a report** as a file next to the code. Notice that our run writes `outputs/report.json`, containing everything needed to interpret the number.

### Model selection is noisy too

When two candidates score within each other's cross-validation spread, the difference is not meaningful. Prefer the simpler or more regularized one, or whichever is cheaper to run and explain. Picking the nominal winner by a thousandth of a point is choosing between noise.

## 3. Build it

All the code is in [`code/pipeline_demo.py`](code/pipeline_demo.py). It is deliberately self-contained, with compact versions of the pieces from earlier lessons so you can read it top to bottom.

**A preprocessing step that cannot leak:**

```python
class Standardizer:
    def fit(self, X):
        self.mean_, std = X.mean(axis=0), X.std(axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)       # a constant column becomes zeros, not NaN
        return self
    def transform(self, X):
        return (X - self.mean_) / self.scale_

class Pipeline:
    def fit(self, X, y):
        self.scaler_ = Standardizer().fit(X)             # learned from THESE rows only
        self.model.fit(self.scaler_.transform(X), y)
        return self
```

**Model selection that cannot peek.** `select_model(X_train, y_train, ...)` is given *only* training data, so it is structurally impossible for it to use the test set. This is a good design principle: make the right thing the easy thing by controlling what a function can see.

```python
best, table = select_model(X_tr, y_tr, k=5, seed=seed)    # no test data in sight
final = CANDIDATES[best]().fit(X_tr, y_tr)                  # refit on all training data
# The ONE look at the test set.
result = {"test": metrics(y_te, final.predict(X_te)), "test_auc": roc_auc(y_te, final.scores(X_te)), ...}
```

Step 4, comparing models on the training data:

```text
Step 1: choose a model with 5-fold cross-validation on the TRAINING data only
  model                  cv F1 mean     std
  majority baseline           0.000   0.000
  nearest centroid            0.908   0.029
  logistic, no penalty        0.971   0.021  <- selected
  logistic, l2 = 0.01         0.971   0.019
  logistic, l2 = 0.1          0.957   0.015
```

The baseline scores 0 (it never predicts malignant) and the three logistic models are essentially tied at the top: their differences (at most 0.014) are within the fold-to-fold spread (about 0.02), so the "selected" model is partly an accident of ordering, which is the noisy-selection point above. Step 6, the single look at the test set:

```text
Step 2: one look at the test set with 'logistic, no penalty'
  baseline (always benign) accuracy : 0.627
  accuracy 0.972   precision 1.000   recall 0.925   F1 0.961   AUC 0.986
  confusion: tp=49 fp=0 tn=89 fn=4  (fn = malignant tumours we missed)
```

![Left: horizontal bars of cross-validated F1 for five candidate models, with the selected one highlighted. Middle: a 2 by 2 confusion matrix heat map. Right: histogram showing that the best of 50 useless models scores about 0.65 on a test set.](images/overview.png)

Read the confusion matrix, not just the headline accuracy: the tumours we **missed** (false negatives, the bottom-left cell) are what matters most here. The report is also saved as JSON, so the run is documented and reproducible:

```text
{
  "baseline_test_accuracy": 0.6267605633802817,
  "cv_f1_by_model": {
    "logistic, l2 = 0.01": {
      "mean": 0.9709735231659782,
      "std": 0.018949907831893115
    },
    "logistic, l2 = 0.1": {
      "mean": 0.957217605171502,
      "std": 0.014703799740236223
    },
    "logistic, no penalty": {
      "mean": 0.9712925783893527,
      "std": 0.021484048849505416
    },
    "majority baseline": {
      "mean": 0.0,
      "std": 0.0
    },
    "nearest centroid": {
      "mean": 0.9076499993152278,
      "std": 0.0288503610527983
    }
  },
  "environment": {
    "numpy": "2.5.4",
    "python": "3.12.3"
  },
  "malignant_fraction_test": 0.3732394366197183,
  "malignant_fraction_train": 0.37236533957845436,
  "n_test": 142,
  "n_train": 427,
  "seed": 0,
  "selected_model": "logistic, no penalty",
  "test": {
    "accuracy": 0.971830985915493,
    "f1": 0.9607843137254902,
    "fn": 4,
    "fp": 0,
    "precision": 1.0,
    "recall": 0.9245283018867925,
    "tn": 89,
    "tp": 49
  },
  "test_auc": 0.9864320542717829
}
```

## 4. Use it

Scikit-learn's `Pipeline` does the same job, and `make_pipeline(StandardScaler(), LogisticRegression())` is the idiomatic way to keep preprocessing inside cross-validation. Run on the same split:

```text
Use it: scikit-learn's Pipeline(StandardScaler, LogisticRegression) on the same split
  accuracy 0.958   recall 0.925   F1 0.942   AUC 0.986
```

The tests require our result and scikit-learn's to agree closely (accuracy within 3 points and AUC within 0.02). Small differences are expected, because the two implementations optimise slightly differently and use different default penalties.

| You built | scikit-learn |
|---|---|
| `Standardizer` | `StandardScaler` |
| `Pipeline` | `sklearn.pipeline.Pipeline` / `make_pipeline` |
| `stratified_split` | `train_test_split(..., stratify=y)` |
| `select_model` loop | `GridSearchCV` / `cross_val_score` |
| `save_report` | `joblib.dump` for models; JSON for metrics |

## 5. Break it

### Break it #1: the winner's curse (peeking at the test set)

Suppose you try many models and report the best one's *test* score. To isolate the effect, every "model" here is a coin flip, so each truly scores 50%:

```text
Break it #1: choosing among many models by their TEST score (50 coin-flip models, 60 test cases)
  every model truly scores 0.500; the best of 50 scores 0.647 on average (up to 0.73)
```

Choosing the best of 50 useless models by test score gives a number around 65%, far above the truth of 50%, purely because the maximum of many noisy numbers is higher than any one of them. Every time you evaluate on the test set and then change something, you act as a model-selection process that has been optimising against that set. The set stops measuring generalization and starts measuring how hard you looked. The cure is the structure of this lesson: select with cross-validation on training data, and touch the test set once.

### Break it #2: duplicates across the split

Pure noise again: random features and random labels, so no model can beat 50%. A 1-nearest-neighbour model, which memorises its training data, is scored on two test sets:

```text
Break it #2: test rows that are secretly copies of training rows (pure noise, 1-nearest-neighbour)
  honest test set      : accuracy 0.460
  half the rows leaked : accuracy 0.720
```

On the honest test set it scores about chance, as it should. When half of the test rows are secretly copies of training rows (which happens in real data, through repeated measurements of the same patient, or duplicated records), the same memoriser scores far above chance. A random split cannot protect you from duplicates: check for them, and when rows belong to a group (the same patient, the same customer), **split by group**.

### Break it #3: the headline number is a distribution

The same pipeline, run on 20 different random splits:

```text
Break it #3: the same pipeline on 20 different random splits
  test F1     : mean 0.964, min 0.904, max 1.000
  test recall : mean 0.950, min 0.887, max 1.000
```

The test F1 and recall change from split to split, and the worst split is noticeably worse than the average. With only 142 test tumours and 53 of them malignant, each missed tumour moves recall by almost 2 points. A single run's number is one draw from this distribution. In a report, say so: give the mean and the range, or the cross-validation spread, not just one lucky figure.

## A checklist for your next project

- [ ] Is the task and the metric written down, with the positive class chosen deliberately?
- [ ] Is the test set split off first, stratified where classes are imbalanced, with a fixed seed?
- [ ] Is there a baseline, and does the model clearly beat it?
- [ ] Is **every** learned preprocessing step (scaling, imputing, feature selection) inside the pipeline, fitted on training data only?
- [ ] Were models compared with cross-validation on the training data, never the test set?
- [ ] Was the test set used exactly once?
- [ ] Did you check for duplicates and for groups that should not be split?
- [ ] Does the report show the confusion matrix, the baseline, and the uncertainty?
- [ ] Is it reproducible: seed, library versions, a saved report?

## Check yourself

1. List the steps of the recipe in order, and say which step first touches the test set.
2. Why is `select_model` given only the training data?
3. Why should the standardizer be part of the pipeline rather than applied once to the whole dataset?
4. Three models score 0.971, 0.971 and 0.957 in cross-validation with a spread of about 0.02. How should you choose?
5. Why does picking the best of many models by test score overstate its true accuracy?
6. Your data has several rows per patient. How should you split it, and why?

## Evidence

- **Command:** `python docs/phases/02-classical-ml/07-first-ml-pipeline/code/pipeline_demo.py`
- **Run from:** repository root
- **Exit code:** 0
- **Output:**

```text
569 tumours, 30 features, 212 malignant (37.3%)
split: 427 train / 142 test; malignant share train 0.372, test 0.373

Step 1: choose a model with 5-fold cross-validation on the TRAINING data only
  model                  cv F1 mean     std
  majority baseline           0.000   0.000
  nearest centroid            0.908   0.029
  logistic, no penalty        0.971   0.021  <- selected
  logistic, l2 = 0.01         0.971   0.019
  logistic, l2 = 0.1          0.957   0.015

Step 2: one look at the test set with 'logistic, no penalty'
  baseline (always benign) accuracy : 0.627
  accuracy 0.972   precision 1.000   recall 0.925   F1 0.961   AUC 0.986
  confusion: tp=49 fp=0 tn=89 fn=4  (fn = malignant tumours we missed)

Use it: scikit-learn's Pipeline(StandardScaler, LogisticRegression) on the same split
  accuracy 0.958   recall 0.925   F1 0.942   AUC 0.986

Break it #1: choosing among many models by their TEST score (50 coin-flip models, 60 test cases)
  every model truly scores 0.500; the best of 50 scores 0.647 on average (up to 0.73)

Break it #2: test rows that are secretly copies of training rows (pure noise, 1-nearest-neighbour)
  honest test set      : accuracy 0.460
  half the rows leaked : accuracy 0.720

Break it #3: the same pipeline on 20 different random splits
  test F1     : mean 0.964, min 0.904, max 1.000
  test recall : mean 0.950, min 0.887, max 1.000

saved: docs/phases/02-classical-ml/07-first-ml-pipeline/outputs/report.json and docs/phases/02-classical-ml/07-first-ml-pipeline/images/overview.png
```

- **Tests:** `pytest docs/phases/02-classical-ml/07-first-ml-pipeline -q` gives `18 passed`

## What confused me

*My own notes go here after I work through this lesson.*

<!-- Author prompts (delete when written): Which step of the recipe would you have been most tempted to skip? Have you ever tuned something while looking at the "final" score? What would a trustworthy report on your own data contain? -->

## References

- scikit-learn user guide, "Common pitfalls and recommended practices" (leakage, pipelines, cross-validation).
- Kapoor and Narayanan (2023), "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns*.
- Google's "Rules of Machine Learning" (Martin Zinkevich), for practical engineering advice.

Next: the [Phase 2 project, an end-to-end pipeline](../project/index.md), then Phase 3.
