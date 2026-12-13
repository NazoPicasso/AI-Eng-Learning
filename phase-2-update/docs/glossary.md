# Glossary

Plain-language definitions, added as lessons are written. Keep each entry to two or three sentences.

## Mean
The sum of the values divided by how many there are. See [Python you actually need](phases/00-foundations/01-python-toolkit/index.md).

## Standard deviation
How spread out the values are around the mean, in the same units as the data. It is the square root of the variance.

## Variance
The average of the squared distances from the mean.

## Z-score (standardization)
A value rescaled to say how many standard deviations it sits from the mean.

## Terminal
A text interface for giving your computer commands. Also called the command line or shell.

## Git
A tool that records the history of your files so you can save snapshots, branch, merge and undo. See [The terminal and git](phases/00-foundations/02-terminal-and-git/index.md).

## Commit
A saved snapshot of your project in git, with a message describing the change.

## Branch
A separate line of commits, used to try something without disturbing the main line.

## Merge conflict
What happens when two branches changed the same lines and git cannot choose between them. You resolve it by editing the file.

## Virtual environment
A private folder holding one project's Python and packages, so projects do not interfere with each other. See [Virtual environments](phases/00-foundations/03-virtual-environments/index.md).

## Array
A grid of numbers of one type, with a fixed shape, stored compactly so NumPy can operate on it quickly.

## Shape
The size of an array along each axis, for example (3, 4) for 3 rows and 4 columns.

## Broadcasting
NumPy's rule for combining arrays of different shapes by stretching size-1 dimensions. Powerful, and a common source of silent bugs.

## Vectorization
Replacing a Python loop with a single array operation that NumPy runs in fast compiled code.

## View
An array that shares memory with another array. Changing one changes the other. Slices are views; `.copy()` makes independent data.

## dtype
The data type of every element in an array, such as float64 or int8. Fixed-size integers can wrap around on overflow.

## NaN
"Not a number": the float value used for missing data. Any arithmetic involving NaN gives NaN unless you use a NaN-aware function.

## DataFrame
pandas' table type: labelled columns that can each hold a different type.

## Unit test
A small automatic check that a piece of code returns the expected result.

## Fixture
A pytest helper that prepares something a test needs, such as a temporary file.

## Regression test
A test added after fixing a bug, so the bug cannot quietly return.

## Traceback
The report Python prints when an error occurs. Read it from the bottom up.

## Scalar
A single number, as opposed to a vector or matrix.

## Vector
An ordered list of numbers. It can be pictured as a point or as an arrow from the origin.

## Norm
The length of a vector: the square root of the sum of its squared entries.

## Dot product
Multiply matching entries of two vectors and add them up. It measures how much they agree, scaled by their lengths. See [Vectors and dot products](phases/01-math/01-vectors-and-dot-products/index.md).

## Cosine similarity
The dot product divided by both lengths: the cosine of the angle between two vectors. It ranges from -1 to 1 and ignores length.

## Curse of dimensionality
The tendency of high-dimensional spaces to behave unintuitively, for example random vectors becoming nearly perpendicular and all distances becoming similar.

## Matrix
A rectangular table of numbers. It acts as a function that transforms vectors. See [Matrices and transformations](phases/01-math/02-matrices-and-transformations/index.md).

## Determinant
For a square matrix, the factor by which it scales area (or volume). Zero means the matrix flattens space and cannot be inverted.

## Singular matrix
A matrix with determinant zero. It has no inverse.

## Condition number
A measure of how much a matrix amplifies small errors. A huge value means the matrix is nearly singular and answers are unstable.

## Linear layer
The operation `X @ W + b` that maps each example's features to a new set of numbers. The building block of neural networks.

## Derivative
The rate of change of a function: the slope of its tangent. See [Derivatives and gradients](phases/01-math/03-derivatives-and-gradients/index.md).

## Partial derivative
The derivative with respect to one variable while the others are held fixed.

## Gradient
The vector of all partial derivatives. It points in the direction of steepest increase.

## Finite difference
An estimate of a derivative from function values at nearby points, such as the central difference.

## Gradient check
Comparing an analytic gradient with a numerical one to detect bugs.

## Chain rule
The derivative of a composition is the product of the local derivatives along the chain. Backpropagation is the chain rule applied systematically. See [The chain rule](phases/01-math/04-chain-rule/index.md).

## Vanishing gradient
Gradients that shrink toward zero as they are multiplied through many layers, so early layers barely learn.

## Random variable
A quantity whose value depends on chance. Its distribution says how likely each value is.

## Expectation
The long-run average value of a random variable.

## Normal distribution
The bell curve, described by a mean and a standard deviation.

## Law of large numbers
Averages of many independent samples settle toward the true expectation.

## Central limit theorem
Averages of many independent values tend toward a normal distribution, with spread shrinking like one over the square root of the number of values.

## Bayes' rule
The formula for reversing a conditional probability. It shows how a prior belief should change given evidence. See [Probability and distributions](phases/01-math/05-probability-basics/index.md).

## Base-rate fallacy
Ignoring how common something is when interpreting evidence, for example trusting a positive test for a very rare disease.

## Likelihood
How plausible a parameter value is given observed data. Maximum likelihood chooses the value that makes the data most probable.

## Log-likelihood
The logarithm of the likelihood, which turns products into sums and avoids numerical underflow.

## Gradient descent
Repeatedly stepping in the direction of the negative gradient to reduce a loss. See [Gradient descent](phases/01-math/06-gradient-descent/index.md).

## Learning rate
The size of each gradient descent step. Too small is slow, too large diverges.

## Convex function
A function with a single bowl-shaped valley, so any local minimum is the global one.

## Local minimum
A point lower than its neighbours but not the lowest overall. Gradient descent can get stuck in one.

## Poor conditioning
A loss surface that is much steeper in some directions than others, which makes gradient descent slow or unstable.

## Supervised learning
Learning from examples that come with correct answers. Predicting a number is regression; predicting a category is classification. See [What machine learning actually is](phases/02-classical-ml/01-what-is-ml/index.md).

## Feature
An input measurement the model uses, such as hours studied.

## Target (label)
The answer the model is trying to predict.

## Hyperparameter
A setting chosen by you before training (learning rate, tree depth, penalty strength), as opposed to a parameter learned from data.

## Training, validation and test sets
The training set is learned from, the validation set (or cross-validation) is used to choose between models, and the test set gives one final honest estimate. The test set must not influence any decision.

## Baseline
The simplest sensible predictor, such as always predicting the average or the most common class. A useful model must clearly beat it.

## Generalization
Performing well on new data from the same source, not just on the data used for training.

## Overfitting
Fitting the accidents of the training sample, so training error is low and test error is high.

## Underfitting
A model too simple to capture the real pattern, so both training and test error are high.

## Residual
The difference between a true value and the model's prediction.

## R-squared (R²)
The fraction of the variation in the target that the model explains: 1 is perfect, 0 is no better than predicting the mean, negative is worse.

## Normal equations
The equations \(X^{\top}X\theta = X^{\top}y\) whose solution is the least-squares fit. See [Linear regression](phases/02-classical-ml/02-linear-regression/index.md).

## Collinearity
Two or more features that are nearly copies of each other, which makes individual coefficients unstable.

## Ridge regression (L2 regularization)
Adding a penalty on the squared size of the weights to the loss, which reduces variance at the cost of some bias.

## Sigmoid
The function that squashes any number into the range 0 to 1, used to turn a score into a probability.

## Decision boundary
The set of inputs where a classifier is exactly undecided. For logistic regression it is a straight line or plane. See [Logistic regression](phases/02-classical-ml/03-logistic-regression/index.md).

## Log-loss (cross-entropy)
The classification loss that heavily penalises confident wrong predictions. It is the negative log-likelihood of the labels.

## Early stopping
Stopping training before the model has fully fitted the training data, which acts as a mild regularizer.

## Decision tree
A model that asks a sequence of yes/no questions about the features. See [Decision trees](phases/02-classical-ml/04-decision-trees/index.md).

## Gini impurity
A measure of how mixed the classes are in a group: zero for a pure group, larger the more mixed.

## Confusion matrix
The counts of true positives, false positives, true negatives and false negatives. See [Evaluating models](phases/02-classical-ml/05-evaluating-models/index.md).

## Precision, recall and F1
Precision is the fraction of flagged cases that were truly positive, recall is the fraction of true positives that were found, and F1 is their harmonic mean.

## ROC curve and AUC
The ROC curve plots recall against the false positive rate for every decision threshold. The AUC is the area under it: the probability that a random positive scores higher than a random negative.

## Cross-validation
Splitting the data into k folds and training and testing k times so that every example is tested once, giving an estimate and its spread.

## Stratified split
A split that keeps the class proportions the same in every part.

## Data leakage
Any way information from outside the training data, usually the test data, influences model building and makes results look better than they are.

## Winner's curse
The optimistic bias that appears when you pick the best of many models by their score on the same data.

## Bias and variance (of a model)
Bias is the systematic error from a model too simple to represent the truth. Variance is how much its predictions change between training sets. See [Overfitting and bias versus variance](phases/02-classical-ml/06-overfitting-and-bias-variance/index.md).

## Bias-variance tradeoff
Simple models have high bias and low variance, flexible models the reverse. Test error is lowest in between.

## Learning curve
A plot of training and test error against the amount of training data.

## Pipeline
A fixed sequence of steps (preprocessing, then a model) fitted together so that nothing learns from data it should not see. See [Your first end-to-end pipeline](phases/02-classical-ml/07-first-ml-pipeline/index.md).
