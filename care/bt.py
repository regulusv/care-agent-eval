"""Ridge-penalized logistic regression for Bradley-Terry-style choice models (stdlib only).

A pairwise comparison i is a sparse row x_i (list of (index, value)) and a label y_i in {0, 1},
with P(y_i = 1) = sigmoid(w . x_i). For BT, agent m gets +1 when it sits on side A and -1 on
side B, so w_m is its strength. Extra covariates (position, correctness, process features) are
added as further columns. Fitting uses Newton's method with a dense Hessian and a Cholesky solve,
which is fast for the ~150 parameters used here.
"""

from __future__ import annotations

import math
from typing import Sequence

Row = list[tuple[int, float]]


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def dot(row: Row, w: Sequence[float]) -> float:
    return sum(w[j] * v for j, v in row)


def make_row(entries: dict[int, float]) -> Row:
    """Merge duplicate indices (e.g. the same agent on both sides cancels to 0)."""
    return [(j, v) for j, v in sorted(entries.items()) if v != 0.0]


def _cholesky_solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = a[i]
        Li = L[i]
        for j in range(i + 1):
            Lj = L[j]
            s = row_i[j] - sum(Li[k] * Lj[k] for k in range(j))
            if i == j:
                if s <= 0:
                    raise ValueError("Hessian is not positive definite; increase the ridge penalty")
                Li[i] = math.sqrt(s)
            else:
                Li[j] = s / Lj[j]
    z = [0.0] * n
    for i in range(n):
        z[i] = (b[i] - sum(L[i][k] * z[k] for k in range(i))) / L[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (z[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x


def penalized_nll(rows: Sequence[Row], y: Sequence[float], w: Sequence[float], l2: Sequence[float],
                  weights: Sequence[float] | None = None) -> float:
    nll = 0.0
    wts = weights if weights is not None else [1.0] * len(rows)
    for row, yi, ci in zip(rows, y, wts):
        z = dot(row, w)
        # log(1 + e^z) - y z, computed stably
        nll += ci * ((z if z > 0 else 0.0) + math.log1p(math.exp(-abs(z))) - yi * z)
    return nll + 0.5 * sum(l * wj * wj for l, wj in zip(l2, w))


def hessian(rows: Sequence[Row], w: Sequence[float], l2: Sequence[float],
            weights: Sequence[float] | None = None) -> list[list[float]]:
    n_params = len(w)
    hess = [[0.0] * n_params for _ in range(n_params)]
    for j in range(n_params):
        hess[j][j] = l2[j]
    wts = weights if weights is not None else [1.0] * len(rows)
    for row, ci in zip(rows, wts):
        p = sigmoid(dot(row, w))
        s = ci * p * (1.0 - p)
        for a, (j, v) in enumerate(row):
            sv = s * v
            for k, u in row[a:]:
                hess[j][k] += sv * u
                if k != j:
                    hess[k][j] += sv * u
    return hess


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a x = b for a symmetric positive definite matrix a."""
    return _cholesky_solve(a, b)


def fit_logistic(
    rows: Sequence[Row],
    y: Sequence[float],
    n_params: int,
    l2: Sequence[float],
    max_iter: int = 50,
    tol: float = 1e-8,
    weights: Sequence[float] | None = None,
) -> list[float]:
    """Minimize sum_i c_i [log(1+exp(w.x_i)) - y_i w.x_i] + 0.5 * sum_j l2_j w_j^2.

    y_i may be any real number (soft or doubly-robust targets); the objective stays convex
    because y enters linearly. c_i are optional nonnegative row weights (default 1).
    """
    if len(l2) != n_params:
        raise ValueError("l2 must have one entry per parameter")
    wts = list(weights) if weights is not None else [1.0] * len(rows)
    w = [0.0] * n_params
    obj = penalized_nll(rows, y, w, l2, wts)
    for _ in range(max_iter):
        grad = [l2[j] * w[j] for j in range(n_params)]
        for row, yi, ci in zip(rows, y, wts):
            r = ci * (sigmoid(dot(row, w)) - yi)
            for j, v in row:
                grad[j] += r * v
        hess = hessian(rows, w, l2, wts)
        step = _cholesky_solve(hess, grad)
        t = 1.0
        while True:  # backtracking keeps Newton monotone on badly scaled problems
            cand = [wj - t * sj for wj, sj in zip(w, step)]
            cand_obj = penalized_nll(rows, y, cand, l2, wts)
            if cand_obj <= obj + 1e-12 or t < 1e-6:
                break
            t *= 0.5
        w, prev, obj = cand, obj, cand_obj
        if max(abs(t * s) for s in step) < tol or abs(prev - obj) < tol * max(1.0, abs(obj)):
            break
    return w


def predict(rows: Sequence[Row], w: Sequence[float]) -> list[float]:
    return [sigmoid(dot(r, w)) for r in rows]


def log_loss(p: float, y: float, eps: float = 1e-12) -> float:
    p = min(max(p, eps), 1 - eps)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def kendall_tau(a: Sequence[float], b: Sequence[float]) -> float:
    """Kendall tau-a between two score vectors over the same items."""
    n = len(a)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    pairs = n * (n - 1) / 2
    return (conc - disc) / pairs if pairs else float("nan")
