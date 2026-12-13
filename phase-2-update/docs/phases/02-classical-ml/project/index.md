# Phase 2 project: an honest end-to-end pipeline

**Time:** ~6 h · **Uses:** lessons 01 to 07 · **You'll keep:** a reproducible machine-learning pipeline you wrote, tested and can defend, with a saved report and an automatic grader

## The goal

Build a complete classification pipeline for the breast cancer dataset (569 tumours, 30 features, **1 = malignant**) that follows the recipe from lesson 07 and produces an honest, reproducible report:

```bash
python docs/phases/02-classical-ml/project/pipeline.py --seed 0 --out report.json
```

Nothing is provided except the grader. You write `pipeline.py` yourself, in this folder. The grader checks the properties that make a pipeline trustworthy: a stratified, reproducible split; preprocessing that cannot leak; a real baseline; a model that clearly beats it; and a command-line tool that reports errors sensibly.

You may use scikit-learn to **load the data** and to **cross-check your own code**. The point of the project is to build the pieces yourself from what you learned in this phase.

## The contract

Your file must be named `project/pipeline.py` and provide the following.

**`load_dataset() -> (X, y, feature_names)`** returns the data as arrays with `X.shape == (569, 30)`. The labels must be `0` or `1`, with **1 meaning malignant** (212 of the 569). Note that scikit-learn's own labels are the other way round.

**`stratified_split(y, test_fraction=0.25, seed=0) -> (train_idx, test_idx)`** returns two arrays of row indices. They must be disjoint, together cover every row, keep the class balance in both parts (stratified), and be reproducible for the same seed (and different for a different seed). It must raise `ValueError` if `test_fraction` is not strictly between 0 and 1.

**`Standardizer`** is a class with `fit(X)` (which returns the object itself) and `transform(X)`. It must learn its mean and spread **only from the rows passed to `fit`** and apply those same numbers to anything it transforms. A constant column must not produce NaN or infinity.

**`evaluate(y_true, y_pred) -> dict`** returns `accuracy`, `precision`, `recall`, `f1`, `tp`, `fp`, `tn` and `fn`, treating class 1 as positive. Precision, recall and F1 are `0.0` when they are undefined (for example when nothing is predicted positive), not errors.

**`run_pipeline(seed=0, test_fraction=0.25) -> dict`** runs the whole experiment and returns a dictionary with these keys:

| Key | Meaning |
|---|---|
| `seed` | the seed used |
| `n_train`, `n_test` | sizes of the two parts |
| `model_name` | a short string naming the model you chose |
| `baseline_accuracy` | test accuracy of always predicting the **majority class of the training set** |
| `cv_accuracy_mean` | mean cross-validated accuracy on the **training** data |
| `test_accuracy`, `test_precision`, `test_recall`, `test_f1` | the single final look at the test set |

The same seed must always give the same result.

**`main(argv=None) -> int`** is the command-line entry point:

| Option | Meaning | Default |
|---|---|---|
| `--seed INT` | random seed (must be 0 or more) | `0` |
| `--test-fraction FLOAT` | fraction held out for testing (strictly between 0 and 1) | `0.25` |
| `--out FILE` | where to write the JSON report | `report.json` |

- On success it writes the report (all the keys above) as JSON, prints a line that includes the words `test accuracy`, and returns `0`.
- For a bad seed or test fraction it prints a short message to **stderr**, writes **no** report, and returns `2`. (If you use argparse features that call `sys.exit(2)` themselves, that is accepted too.)
- Running the file directly (`python pipeline.py ...`) must exit with `main()`'s result.

## Stages

**Stage 1: the building blocks.** Write `load_dataset`, `stratified_split`, `Standardizer` and `evaluate`. The first nine grader tests cover these.

**Stage 2: the experiment.** Write `run_pipeline`. Choose at least one model you built in this phase (logistic regression from lesson 03 is a good start), compare it with the baseline, and pick between candidates using cross-validation on the training data **only**. Look at the test set once.

**Stage 3: the command line.** Add `main()` with argument checks and the JSON report.

## Run the grader

```bash
pytest docs/phases/02-classical-ml/project -q
```

Until `pipeline.py` exists the grader reports `1 skipped`. Once it exists, 17 tests run. The quality checks ask for test accuracy of at least 0.92, test recall of at least 0.85, and cross-validated accuracy of at least 0.90, with the test accuracy at least 0.25 above the baseline.

## Hints (read only when stuck)

- Reuse your own code from lessons 03, 05 and 07 and **read it again** as you do. The grader checks behaviours those lessons explained.
- Split each class separately: take a random permutation of the row numbers of class 0 and of class 1, and give each the same share to the test set. Then sort the indices.
- A `Standardizer` that works on the training rows and then on the test rows must not recompute anything when asked to `transform` the test rows. Print the transformed test mean: it should **not** be exactly zero.
- Standardize inside every cross-validation fold too. If you standardize once up front, your cross-validation scores are slightly leaky.
- The baseline must come from the training set's majority class, applied to the test labels. A common mistake is to use the test set's own majority class.
- Remember `0.0` (and not a crash) for precision when nothing is predicted positive.
- `json.dump` cannot serialise NumPy integers or floats. Convert with `int(...)` and `float(...)` first.

## Experiments to run once it works

Save your findings in `LEARNING.md`:

1. Run seeds 0 to 19. How much do `test_accuracy` and `test_recall` vary? What would you report?
2. Lower the decision threshold of your model. What happens to recall and precision, and for a screening use, where would you set it?
3. Remove the `Standardizer`. How much worse is a gradient-trained model, and why (Phase 1, lesson 06)?
4. Deliberately introduce a leak, for example standardizing on all the data, and see how much the numbers move. Is the effect large or small on this dataset? Why might it be larger on a different one?
5. Add one more candidate (a decision tree from lesson 04, or an L2 penalty setting). Did cross-validation prefer it? Was the difference larger than the fold-to-fold spread?

## Definition of done

- [ ] All grader tests pass
- [ ] I wrote at least three tests of my own (for example: the split keeps duplicates together, the baseline equals the training majority, `evaluate` on all-negative predictions)
- [ ] My report would convince a sceptical reader: it shows a baseline, the spread, and how to reproduce it
- [ ] I can explain every line, and rebuild the split and the `Standardizer` from a blank file (the [mastery gate](../../../mastery.md))
- [ ] I committed it with a clear message

## Stretch goals

- Add a decision-tree candidate and compare it with logistic regression using cross-validation.
- Report **AUC** and plot the ROC curve into the output.
- Add repeated cross-validation and report the mean with a spread.
- Add a `--threshold` option and a table of precision and recall across thresholds.
- Write a short **model card**: intended use, data, metrics, known limitations, and what the model must not be used for.

## Reflection

Write four or five sentences in `LEARNING.md`: which step of the recipe you were most tempted to skip, which Break it from this phase you would most likely have fallen for, and how you would explain your pipeline's number to someone who does not know machine learning.
