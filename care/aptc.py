"""H3 estimators: rank agents from cheap judge scores plus a small budget of human labels.

Setting (Section 3.2 of the plan). N battles i with BT design rows g_i, judge probabilities
yt_i in [0, 1] for every battle, and human votes y_i in {0, 1} revealed only where the sampling
indicator xi_i ~ Bernoulli(pi_i) is 1 (Poisson sampling, expected budget sum_i pi_i = n).

Estimators (all fit the same ridge-penalized logistic BT objective, only the targets differ):
  judge_only        targets yt_i on all battles
  human_uniform     targets y_i on the uniformly sampled battles only
  ppi_uniform       doubly-robust (DR) targets yhat_i = lam*yt_i + xi_i/pi_i*(y_i - lam*yt_i),
                    uniform pi (the prediction-powered ranking idea of Chatzi et al. 2024)
  human_active_ipw  targets y_i on actively sampled battles, weights 1/pi_i (ablation: active, no judge)
  aptc              DR targets with active pi (ours)

Because yhat_i enters the objective linearly and E[yhat_i] = y_i, the DR objective is unbiased for
the full-human objective for any judge, and it is convex for every draw of xi.

Active sampling: pi_i proportional to (1-alpha) * u_i * ||C H^-1 g_i|| + alpha * n/N, where H is the
judge-initialized BT Hessian, C stacks the centered contrasts e_k - mean(e_cols) over the evaluated
agent columns `cols`, and u_i = sqrt(yt_i (1-yt_i)) + eps is judge uncertainty. Scoring leverage on
the evaluated contrasts (not on all parameters) keeps the budget away from battles that only move
the strengths of agents outside the leaderboard.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from care.bt import Row, dot, fit_logistic, hessian, sigmoid, solve

ALPHA_MIN = 0.2   # propensity floor share (plan: alpha_min = 0.2)
U_EPS = 0.05      # keeps confident-judge battles sampleable


@dataclass
class Problem:
    rows: list[Row]
    y: list[float]          # human votes (only read where xi = 1, except for the truth fit)
    yt: list[float]         # judge probabilities
    n_params: int
    l2: list[float]


def fit(problem: Problem, targets: Sequence[float], idx: Sequence[int] | None = None,
        weights: Sequence[float] | None = None) -> list[float]:
    if idx is None:
        return fit_logistic(problem.rows, targets, problem.n_params, problem.l2, weights=weights)
    rows = [problem.rows[i] for i in idx]
    t = [targets[i] for i in idx]
    w = [weights[i] for i in idx] if weights is not None else None
    return fit_logistic(rows, t, problem.n_params, problem.l2, weights=w)


def tune_lambda(y: Sequence[float], yt: Sequence[float], idx: Sequence[int]) -> float:
    """Power-tuning weight lam = Cov(y, yt) / Var(yt) on labeled battles, clipped to [0, 1].

    This is the PPI++ choice for estimating a mean. Kept for reference; the BT estimators use
    tune_lambda_mest, which accounts for what the BT model already predicts.
    """
    if len(idx) < 3:
        return 0.0
    ys = [y[i] for i in idx]
    ts = [yt[i] for i in idx]
    my, mt = sum(ys) / len(ys), sum(ts) / len(ts)
    cov = sum((a - my) * (b - mt) for a, b in zip(ys, ts))
    var = sum((b - mt) ** 2 for b in ts)
    return min(1.0, max(0.0, cov / var)) if var > 0 else 0.0


def hessian_inverse(problem: Problem, theta: Sequence[float]) -> list[list[float]]:
    """H(theta)^-1 for the ridge BT objective on all N battles (rows of the symmetric inverse)."""
    h = hessian(problem.rows, theta, problem.l2)
    p = problem.n_params
    return [solve(h, [1.0 if r == j else 0.0 for r in range(p)]) for j in range(p)]


def contrast_scores(problem: Problem, hinv: Sequence[Sequence[float]], idx: Sequence[int] | None = None,
                    cols: Sequence[int] | None = None) -> list[float]:
    """S_i = sum_k (c_k^T H^-1 g_i)^2 for the rows in idx (all rows if None).

    c_k = e_{cols[k]} - mean_j e_{cols[j]} are the centered contrasts of the evaluated agents, so S_i
    is the squared influence of battle i on the centered strengths that the RMSE measures. With
    cols=None the contrasts are the unit vectors of all parameters (S_i = ||H^-1 g_i||^2).
    """
    rows = problem.rows if idx is None else [problem.rows[i] for i in idx]
    p = problem.n_params
    out = []
    for row in rows:
        u = [0.0] * p
        for j, v in row:
            col = hinv[j]
            for r in range(p):
                u[r] += v * col[r]
        if cols is None:
            out.append(sum(x * x for x in u))
        else:
            vals = [u[c] for c in cols]
            m = sum(vals) / len(vals)
            out.append(sum((x - m) ** 2 for x in vals))
    return out


def lambda_weights(problem: Problem, idx: Sequence[int], pi: Sequence[float], theta: Sequence[float],
                   cols: Sequence[int] | None = None, horvitz_thompson: bool = True) -> list[float]:
    """Proposition 1(iii) weights w_i = (1-pi_i)/pi_i * S_i for the rows in idx.

    With horvitz_thompson=True (rows observed with probability pi_i, as when tuning from labels) the
    weight carries the extra 1/pi_i that makes the labeled sum unbiased for the all-battle sum.
    Rows with pi_i = 1 have no design variance and get weight 0.
    """
    s = contrast_scores(problem, hessian_inverse(problem, theta), idx, cols)
    out = []
    for i, si in zip(idx, s):
        if pi[i] >= 1.0:
            out.append(0.0)
            continue
        w = (1.0 - pi[i]) / pi[i] * si
        out.append(w / pi[i] if horvitz_thompson else w)
    return out


def weighted_lambda(d: Sequence[float], r: Sequence[float], w: Sequence[float]) -> tuple[float, float]:
    """(lam*, rho_w^2): lam* = sum w d r / sum w d^2 (unclipped) and rho_w^2 = (sum w d r)^2 / (sum w d^2 sum w r^2)."""
    sdr = sum(wi * a * b for wi, a, b in zip(w, d, r))
    sdd = sum(wi * a * a for wi, a in zip(w, d))
    srr = sum(wi * b * b for wi, b in zip(w, r))
    lam = sdr / sdd if sdd > 0 else 0.0
    rho2 = sdr * sdr / (sdd * srr) if sdd > 0 and srr > 0 else 0.0
    return lam, rho2


def tune_lambda_mest(problem: Problem, idx: Sequence[int], pi: Sequence[float],
                     theta_pilot: Sequence[float], cols: Sequence[int] | None = None) -> float:
    """Variance-minimizing lam for the BT estimating equation (Proposition 1(iii), PPI++ for M-estimators).

    The total design variance of the evaluated centered strengths is proportional to
    sum_i w_i (lam*d_i - r_i)^2 with w_i = (1-pi_i)/pi_i * sum_k (c_k^T H^-1 g_i)^2, d_i = yt_i - p_i
    and r_i = y_i - p_i, where p_i and H come from the pilot BT fit. We estimate the sums from the
    labeled battles with Horvitz-Thompson weights 1/pi_i. Minimizing gives lam = sum w d r / sum w d^2,
    clipped to [0, 1]. A judge that adds nothing beyond the agent-strength model gets lam near 0.
    """
    idx = list(idx)
    if not idx:
        return 0.0
    w = lambda_weights(problem, idx, pi, theta_pilot, cols, horvitz_thompson=True)
    d, r = [], []
    for i in idx:
        p = sigmoid(dot(problem.rows[i], theta_pilot))
        d.append(problem.yt[i] - p)
        r.append(problem.y[i] - p)
    lam, _ = weighted_lambda(d, r, w)
    return min(1.0, max(0.0, lam))


def dr_targets(y, yt, xi, pi, lam):
    """Pre-registered DR form: correction only in the linear term (log-partition weight 1 on every row).

    Unbiased, but unlabeled rows keep full weight with target lam*yt, which makes the estimate very
    noisy at small budgets. Kept as an ablation; see dr_weights_targets for the estimator we use.
    """
    return [lam * t + (x / p) * (yy - lam * t) if x else lam * t
            for yy, t, x, p in zip(y, yt, xi, pi)]


def dr_weights_targets(y, yt, xi, pi, lam):
    """PPI++-style DR objective written as a weighted logistic fit.

    sum_i [lam*l(yt_i) + xi_i/pi_i*(l(y_i) - lam*l(yt_i))], with l(t) = log(1+e^z) - t z, equals
    sum_i c_i [log(1+e^z) - t_i z] with c_i = lam + xi_i/pi_i*(1-lam) and t_i = yhat_i / c_i.
    For lam in [0, 1] every c_i >= 0, so the objective is convex for every draw; lam = 0 recovers the
    human-only fit and E[c_i] = 1, E[c_i t_i] = y_i keep it unbiased for the full-human objective.
    """
    weights, targets = [], []
    lams = lam if isinstance(lam, (list, tuple)) else [lam] * len(y)
    for yy, t, x, p, lam_i in zip(y, yt, xi, pi, lams):
        c = lam_i + (x / p) * (1.0 - lam_i)
        yhat = lam_i * t + (x / p) * (yy - lam_i * t)
        weights.append(c)
        targets.append(yhat / c if c > 0 else 0.0)
    return weights, targets


def _cap_and_scale(scores: list[float], budget: float) -> list[float]:
    """Scale nonnegative scores to sum to budget with every probability capped at 1."""
    n = len(scores)
    pi = [0.0] * n
    free = list(range(n))
    remaining = budget
    while free:
        total = sum(scores[i] for i in free)
        if total <= 0:
            for i in free:
                pi[i] = min(1.0, remaining / len(free))
            break
        scale = remaining / total
        capped = [i for i in free if scores[i] * scale >= 1.0]
        if not capped:
            for i in free:
                pi[i] = scores[i] * scale
            break
        for i in capped:
            pi[i] = 1.0
        remaining -= len(capped)
        free = [i for i in free if i not in set(capped)]
    return pi


def active_propensities(problem: Problem, budget: float, theta_judge: Sequence[float],
                        alpha: float = ALPHA_MIN, cols: Sequence[int] | None = None) -> list[float]:
    """pi_i proportional to (1-alpha) u_i ||C H^-1 g_i|| + alpha n/N, capped at 1, summing to budget.

    cols lists the evaluated agent columns; leverage is measured on their centered contrasts. With
    cols=None leverage is ||H^-1 g_i|| over all parameters (the original plan's form).
    """
    n = len(problem.rows)
    lev2 = contrast_scores(problem, hessian_inverse(problem, theta_judge), None, cols)
    scores = []
    for l2v, t in zip(lev2, problem.yt):
        u = math.sqrt(max(0.0, t * (1.0 - t))) + U_EPS
        scores.append(u * math.sqrt(l2v))
    total = sum(scores)
    mixed = [(1.0 - alpha) * budget * s / total + alpha * budget / n for s in scores]
    return _cap_and_scale(mixed, budget)


def design_covariance(problem: Problem, theta: Sequence[float], xi, pi, lam) -> list[list[float]]:
    """Sampling-design covariance of a PPI++-style DR estimate, conditional on the observed battles.

    The estimating equation is sum_i [c_i p_i(theta) - yhat_i] g_i = -ridge. Only xi is random, and
    c_i p_i - yhat_i deviates from its mean by (xi_i/pi_i - 1) * ((1-lam) p_i + lam yt_i - y_i), so
    Var = (1-pi_i)/pi_i * ((1-lam) p_i + lam yt_i - y_i)^2. The sum over battles is estimated with
    Horvitz-Thompson weights xi_i/pi_i (labeled battles only), then Sigma = H^-1 V H^-1.
    """
    p = problem.n_params
    h = hessian(problem.rows, theta, problem.l2)
    v = [[0.0] * p for _ in range(p)]
    lams = lam if isinstance(lam, (list, tuple)) else [lam] * len(problem.rows)
    for row, yy, t, x, pr, lam_i in zip(problem.rows, problem.y, problem.yt, xi, pi, lams):
        if not x or pr >= 1.0:
            continue
        prob = sigmoid(dot(row, theta))
        c = (1.0 / pr) * (1.0 - pr) / pr * ((1.0 - lam_i) * prob + lam_i * t - yy) ** 2
        for j, a in row:
            for k, b in row:
                v[j][k] += c * a * b
    # Sigma = H^-1 V H^-1, built column by column.
    hinv_v = [solve(h, [v[r][c] for r in range(p)]) for c in range(p)]  # columns of H^-1 V
    hinv_v = [[hinv_v[c][r] for c in range(p)] for r in range(p)]       # as rows
    sigma_cols = [solve(h, [hinv_v[c][r] for c in range(p)]) for r in range(p)]
    return [[sigma_cols[c][r] for c in range(p)] for r in range(p)]


def draw(pi: Sequence[float], uniforms: Sequence[float]) -> list[int]:
    return [1 if u < p else 0 for u, p in zip(uniforms, pi)]


def crossfit_lambdas(problem: Problem, xi: Sequence[int], pi: Sequence[float], fold: Sequence[int],
                     cols: Sequence[int] | None = None) -> list[float]:
    """Per-battle lam: battles in fold k use lam tuned (with its own pilot fit) on labels from the other fold."""
    lam_of = {}
    for k in (0, 1):
        idx = [i for i, x in enumerate(xi) if x and fold[i] != k]
        if len(idx) < 3:
            lam_of[k] = 0.0
            continue
        inv = [1.0 / p for p in pi]
        pilot = fit(problem, problem.y, idx, inv)
        lam_of[k] = tune_lambda_mest(problem, idx, pi, pilot, cols)
    return [lam_of[f] for f in fold]


def run_estimators(problem: Problem, frac: float, seed: int, theta_judge: Sequence[float],
                   pi_active: Sequence[float], include_linear: bool = False,
                   include_crossfit: bool = False,
                   cols: Sequence[int] | None = None) -> dict[str, dict[str, object]]:
    """One replicate at label budget frac * N. Uniform and active designs share random numbers.

    cols (evaluated agent columns) sets the contrast weights used to tune lambda.
    """
    rng = random.Random(seed)
    n = len(problem.rows)
    budget = frac * n
    uniforms = [rng.random() for _ in range(n)]
    pi_unif = [budget / n] * n
    xi_u = draw(pi_unif, uniforms)
    xi_a = draw(pi_active, uniforms)
    idx_u = [i for i, x in enumerate(xi_u) if x]
    idx_a = [i for i, x in enumerate(xi_a) if x]
    out: dict[str, dict[str, object]] = {}

    out["judge_only"] = {"theta": list(theta_judge), "n_labels": 0}
    # Human-only is the lam = 0 special case: labeled battles weighted by 1/pi, so every estimator
    # optimizes an objective on the same N-battle scale and the ridge penalty means the same thing.
    inv_u = [1.0 / p for p in pi_unif]
    out["human_uniform"] = {"theta": fit(problem, problem.y, idx_u, inv_u) if idx_u else [0.0] * problem.n_params,
                            "n_labels": len(idx_u)}

    lam_u = tune_lambda_mest(problem, idx_u, pi_unif, out["human_uniform"]["theta"], cols)
    w_u, t_u = dr_weights_targets(problem.y, problem.yt, xi_u, pi_unif, lam_u)
    th_u = fit(problem, t_u, weights=w_u)
    out["ppi_uniform"] = {"theta": th_u, "n_labels": len(idx_u), "lambda": lam_u,
                          "cov": design_covariance(problem, th_u, xi_u, pi_unif, lam_u)}

    inv = [1.0 / p for p in pi_active]
    out["human_active_ipw"] = {"theta": fit(problem, problem.y, idx_a, inv) if idx_a else [0.0] * problem.n_params,
                               "n_labels": len(idx_a)}

    lam_a = tune_lambda_mest(problem, idx_a, pi_active, out["human_active_ipw"]["theta"], cols)
    w_a, t_a = dr_weights_targets(problem.y, problem.yt, xi_a, pi_active, lam_a)
    th_a = fit(problem, t_a, weights=w_a)
    out["aptc"] = {"theta": th_a, "n_labels": len(idx_a), "lambda": lam_a,
                   "cov": design_covariance(problem, th_a, xi_a, pi_active, lam_a)}

    if include_linear:  # pre-registered linear-DR variant (ablation)
        out["aptc_linear_prereg"] = {"theta": fit(problem, dr_targets(problem.y, problem.yt, xi_a, pi_active, lam_a)),
                                     "n_labels": len(idx_a)}
    if include_crossfit:  # sensitivity: lam tuned on the other half of the labels
        fold = [rng.randrange(2) for _ in range(n)]
        for name, xi, pi in (("ppi_uniform_xf", xi_u, pi_unif), ("aptc_xf", xi_a, pi_active)):
            lams = crossfit_lambdas(problem, xi, pi, fold, cols)
            w, t = dr_weights_targets(problem.y, problem.yt, xi, pi, lams)
            th = fit(problem, t, weights=w)
            out[name] = {"theta": th, "n_labels": sum(xi), "lambda": sum(lams) / n,
                         "cov": design_covariance(problem, th, xi, pi, lams)}
    return out


def centered(theta: Sequence[float], cols: Sequence[int]) -> list[float]:
    vals = [theta[c] for c in cols]
    m = sum(vals) / len(vals)
    return [v - m for v in vals]


def rmse(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def contrast_ci(theta, cov, cols, k, z=1.959964):
    """95% CI for theta[cols[k]] - mean(theta[cols])."""
    m = len(cols)
    c = {col: -1.0 / m for col in cols}
    c[cols[k]] += 1.0
    est = sum(theta[j] * w for j, w in c.items())
    var = sum(c[j] * cov[j][l] * c[l] for j in c for l in c)
    se = math.sqrt(max(var, 0.0))
    return est - z * se, est + z * se


def judge_prob(row: Row, theta: Sequence[float]) -> float:
    return sigmoid(dot(row, theta))
