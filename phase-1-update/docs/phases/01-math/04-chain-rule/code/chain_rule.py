"""Phase 1 / Lesson 04 - the chain rule, done by hand.

Run from the repository root:
    python docs/phases/01-math/04-chain-rule/code/chain_rule.py
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple, Sequence

import numpy as np


# ---- scalar chains: y = f_n( ... f_2( f_1(x) ) ) -------------------------------------

class Step(NamedTuple):
    name: str
    f: Callable[[float], float]
    df: Callable[[float], float]  # derivative of f


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


SQUARE = Step("square", lambda x: x * x, lambda x: 2 * x)
EXP = Step("exp", math.exp, math.exp)
SIN = Step("sin", math.sin, math.cos)
SIGMOID = Step("sigmoid", _sigmoid, lambda z: _sigmoid(z) * (1 - _sigmoid(z)))


class Chain:
    """A function built by feeding each step's output into the next one."""

    def __init__(self, steps: Sequence[Step]):
        self.steps = list(steps)

    def forward(self, x: float) -> tuple[float, list[float]]:
        """Run left to right. Keep every intermediate value, because backward needs them."""
        values = [x]
        for step in self.steps:
            values.append(step.f(values[-1]))
        return values[-1], values

    def backward(self, values: Sequence[float]) -> tuple[float, list[float]]:
        """Walk right to left, multiplying each step's local derivative (the chain rule)."""
        grad = 1.0
        local = []
        for i in reversed(range(len(self.steps))):
            d = self.steps[i].df(values[i])  # derivative of step i at ITS input
            local.append(d)
            grad *= d
        return grad, local[::-1]

    def gradient(self, x: float) -> float:
        _, values = self.forward(x)
        return self.backward(values)[0]


def numeric_derivative(f: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    return (f(x + h) - f(x - h)) / (2 * h)


# ---- two ways to go wrong -----------------------------------------------------------

def x_times_x_derivative(x: float) -> tuple[float, float]:
    """y = u * v where u = x and v = x. There are TWO paths from x to y; add both."""
    u = v = x
    dy_du, dy_dv = v, u
    du_dx = dv_dx = 1.0
    correct = dy_du * du_dx + dy_dv * dv_dx
    forgot_a_path = dy_du * du_dx
    return correct, forgot_a_path


def sigmoid_chain_gradient(depth: int, x: float = 0.5) -> float:
    """Derivative of sigmoid(sigmoid(...sigmoid(x))) with `depth` layers."""
    return Chain([SIGMOID] * depth).gradient(x)


def vanishing_table(depths: Sequence[int] = (1, 2, 5, 10, 20, 50)) -> list[tuple[int, float]]:
    return [(d, sigmoid_chain_gradient(d)) for d in depths]


# ---- vectorised gradients for two models you will meet in Phase 2 -------------------

def linear_mse_loss_and_grads(w, b: float, X, y):
    """loss = mean((X w + b - y)^2).  Returns (loss, dloss/dw, dloss/db)."""
    X, y, w = np.asarray(X, float), np.asarray(y, float), np.asarray(w, float)
    n = len(y)
    residual = X @ w + b - y
    loss = float(np.mean(residual ** 2))
    dw = (2.0 / n) * (X.T @ residual)
    db = float((2.0 / n) * residual.sum())
    return loss, dw, db


def linear_mse_grads_buggy(w, b: float, X, y):
    """Same as above but forgets the 2 that comes from differentiating the square."""
    loss, dw, db = linear_mse_loss_and_grads(w, b, X, y)
    return loss, dw / 2, db / 2


def sigmoid_vec(z):
    z = np.asarray(z, float)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def logistic_loss_and_grads(w, b: float, X, y, eps: float = 1e-12):
    """Binary cross-entropy. The key fact: dloss/dz = p - y for each example."""
    X, y, w = np.asarray(X, float), np.asarray(y, float), np.asarray(w, float)
    n = len(y)
    p = sigmoid_vec(X @ w + b)
    pc = np.clip(p, eps, 1 - eps)
    loss = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    dz = p - y
    return loss, (X.T @ dz) / n, float(dz.mean())


def main() -> None:
    chain = Chain([SQUARE, EXP, SIN])  # y = sin(exp(x^2))
    x = 0.8
    y, values = chain.forward(x)
    grad, local = chain.backward(values)
    print(f"y = sin(exp(x^2)) at x = {x}")
    print("  forward values      :", [round(v, 4) for v in values])
    print("  local derivatives   :", [round(d, 4) for d in local])
    print("  chain rule gradient :", round(grad, 6))
    print("  numerical gradient  :", round(numeric_derivative(lambda t: chain.forward(t)[0], x), 6))

    rng = np.random.default_rng(0)
    X, w_true = rng.normal(size=(50, 3)), np.array([1.0, -2.0, 0.5])
    yv = X @ w_true + 0.3 + rng.normal(0, 0.1, 50)
    w0, b0 = np.zeros(3), 0.0
    loss, dw, db = linear_mse_loss_and_grads(w0, b0, X, yv)
    print("\nlinear regression gradients at w=0, b=0")
    print("  loss        :", round(loss, 4))
    print("  dloss/dw    :", dw.round(4).tolist())

    def num_grad_w(i, h=1e-6):
        e = np.zeros(3)
        e[i] = h
        return (linear_mse_loss_and_grads(w0 + e, b0, X, yv)[0] - linear_mse_loss_and_grads(w0 - e, b0, X, yv)[0]) / (2 * h)

    print("  numerical   :", [round(num_grad_w(i), 4) for i in range(3)])

    print("\nBreak it #1: forgetting a path (y = x * x at x = 3, true derivative 6)")
    correct, wrong = x_times_x_derivative(3.0)
    print(f"  both paths: {correct}   one path only: {wrong}")

    print("\nBreak it #2: vanishing gradients through stacked sigmoids")
    print("  layers    derivative of the whole stack at x=0.5")
    for depth, g in vanishing_table():
        print(f"  {depth:5d}    {g:.3e}")

    print("\nBreak it #3: a wrong gradient (forgot the 2)")
    _, dw_bad, _ = linear_mse_grads_buggy(w0, b0, X, yv)
    print("  correct dloss/dw :", dw.round(4).tolist())
    print("  buggy   dloss/dw :", dw_bad.round(4).tolist())


if __name__ == "__main__":
    main()
