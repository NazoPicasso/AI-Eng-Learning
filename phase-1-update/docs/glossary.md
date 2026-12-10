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
