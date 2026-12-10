# Phase 1 project: gradient descent visualizer

**Time:** ~6 h · **Uses:** lessons 03 to 06 · **You'll keep:** a command-line tool that draws a point rolling downhill on a loss surface, written by you and checked by an automatic grader

## The goal

Build a small tool that runs gradient descent on a two-dimensional surface and saves a picture of the path over the surface's contour lines:

```bash
python docs/phases/01-math/project/gd_visualizer.py --surface valley --lr 0.09 --steps 50 --out valley.png
```

Nothing is provided except the grader. You write `gd_visualizer.py` yourself, in this folder, using what Phase 1 taught you. Try different learning rates and surfaces, and **look** at the result. That is the point.

## The contract

Your file must be named `project/gd_visualizer.py` and provide the following.

**`SURFACES`** is a dictionary. Each entry maps a surface name to a dictionary with these keys:

| Key | Meaning |
|---|---|
| `"f"` | a function taking a length-2 array and returning the loss (a float) |
| `"grad"` | a function taking a length-2 array and returning the gradient as a length-2 array |
| `"start"` | a default starting point `(x, y)` |
| `"lim"` | (optional, for your plotting) the plot limits `(xmin, xmax, ymin, ymax)` |

Two surfaces are required, with exactly these definitions:

| Name | Loss | Gradient |
|---|---|---|
| `"bowl"` | \(x^2 + y^2\) | \((2x,\; 2y)\) |
| `"valley"` | \(x^2 + 10y^2\) | \((2x,\; 20y)\) |

**`descend(grad, start, lr, steps) -> array of shape (steps + 1, 2)`** runs gradient descent and returns every point visited, starting with `start` itself. It must **not modify** the `start` you pass in.

**`plot_descent(surface, lr, steps, out_path, start=None) -> Path`** saves a PNG of the contour lines of the named surface with the descent path drawn on top, and returns the path. If `start` is `None`, use the surface's default start.

**`main(argv=None) -> int`** is the command-line entry point:

| Option | Meaning | Default |
|---|---|---|
| `--surface NAME` | which surface | `valley` |
| `--lr FLOAT` | learning rate (must be greater than 0) | your choice |
| `--steps INT` | number of steps (must be at least 1) | your choice |
| `--start X Y` | optional starting point | the surface's default |
| `--out FILE` | output PNG path | `descent.png` |

- On success it saves the image, prints **one line** that includes the surface name and the words `final loss` followed by the loss at the last point, and returns `0`.
- For an unknown surface, a non-positive learning rate or fewer than one step, it prints a friendly message to **stderr** and returns `2`. (If you use argparse features that call `sys.exit(2)` on their own, that is accepted too.)
- Running the file directly (`python gd_visualizer.py ...`) must exit with `main()`'s result.

## Stages

**Stage 1: the algorithm.** Write `SURFACES` and `descend()`. The first seven grader tests cover this. Reuse lesson 06's idea, but write it yourself.

**Stage 2: the picture and the command line.** Write `plot_descent()` (use `matplotlib.use("Agg")` so it works without a display, and `np.meshgrid` plus `plt.contour` for the surface) and `main()`.

**Stage 3 (optional): a harder surface.** Add a `"rosenbrock"` surface, the classic test problem:

\[
f(x, y) = (1 - x)^2 + 100\,(y - x^2)^2
\]

Work out its gradient yourself with the chain rule, then verify it with `gradient_check` from lesson 03. Its minimum is at `(1, 1)`, inside a curved, narrow valley. Plain gradient descent struggles on it, and seeing why is worth the effort. The grader checks the loss and gradient at `(1, 1)` and the loss at `(0, 0)`.

## Run the grader

```bash
pytest docs/phases/01-math/project -q
```

Until `gd_visualizer.py` exists the grader reports `1 skipped`. Once it exists, 16 tests run, plus one optional Rosenbrock test that skips until you add that surface.

## Hints (read only when stuck)

- `descend` needs a **copy** of `start`, for example `np.array(start, dtype=float)`. Updating the original in place is the classic way to fail the "does not modify start" test.
- A gradient function takes the *current* point, so call it inside the loop.
- For the contour plot, build the grid with `np.meshgrid`, evaluate `f` over it (a loop or `np.vectorize` is fine), then call `ax.contour(gx, gy, z, levels=15)`.
- `descend` returning one more row than `steps` is correct: it includes the starting point.
- Print the final loss using `f` evaluated at the **last row** of the path.
- Check your gradients first with `gradient_check` from lesson 03. A wrong gradient explains most "my path goes the wrong way" bugs.

## Experiments to run once it works

Save your answers in `LEARNING.md`:

1. On `valley`, find by experiment the learning rate where behaviour flips from converging to diverging. Does it match \(2/\lambda = 0.1\)?
2. On `valley`, compare `--lr 0.01`, `0.05` and `0.09` for 50 steps. Which gets closest to the minimum? Why is the biggest *safe* step best here?
3. Try several `--start` points on `bowl`. Does the starting point change where you end up? Now think about why it *would* matter on a surface with several valleys (lesson 06, Break it #1).
4. (Stage 3) Run `rosenbrock` with a small learning rate for 10,000 steps. Why is it so slow?

## Definition of done

- [ ] All grader tests pass
- [ ] I wrote at least three tests of my own (for example, loss never increases for a tiny learning rate; `descend` with zero gradient stays put)
- [ ] I produced and compared pictures for at least three learning rates and can explain each one
- [ ] I can explain every line, and rebuild `descend` from a blank file (the [mastery gate](../../../mastery.md))
- [ ] I committed it with a clear message

## Stretch goals

- Add momentum: \(v \leftarrow \beta v - \eta\,\nabla f\), then \(x \leftarrow x + v\). Compare it with plain descent on `valley` and `rosenbrock`.
- Add a `--animate` option that saves a GIF of the descent.
- Draw the loss against step number next to the contour plot.
- Add a one-dimensional surface and a plot of it.

## Reflection

Write four or five sentences in `LEARNING.md`: what surprised you about learning rates, which of lessons 01 to 06 you reached for most, and what you would explain differently to a friend.
