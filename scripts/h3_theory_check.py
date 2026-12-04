#!/usr/bin/env python3
"""Check Proposition 1: predicted vs observed label savings of uniform PPI.

Proposition 1 says that, to first order, the total design variance of the evaluated centered
strengths is proportional to sum_i w_i (lambda d_i - r_i)^2, with r_i = y_i - p_i, d_i = yt_i - p_i
(p_i the full-human BT prediction) and contrast weights w_i = (1-pi_i)/pi_i * sum_k (c_k^T H^-1 g_i)^2.
The best lambda removes a share rho_w^2 of the human-only variance, where rho_w is the weighted
(uncentered) correlation between d and r. Under uniform sampling (1-pi)/pi is a common factor, so
w_i is proportional to sum_k (c_k^T H^-1 g_i)^2, and uniform PPI matches human-uniform at rate
pi0 = 0.3 with pi = pi0 (1 - rho_w^2) / (1 - pi0 rho_w^2) of the labels. Because lambda is clipped to
[0, 1], we report the variance reduction at the clipped lambda* (0 when lambda* < 0).

We also report the unit-weight rho^2 (w_i = 1), which ignores how much each battle moves the
leaderboard; it is the shortcut used before this check was corrected.

Reads results/h3_synthetic.json and results/h3_real.json for the observed matching budgets.
Writes results/h3_theory.json.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.aptc import Problem, fit, lambda_weights, weighted_lambda  # noqa: E402
from care.bt import dot, sigmoid  # noqa: E402

import h3_real  # noqa: E402
import h3_synthetic  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def clipped_reduction(lam: float, rho2: float) -> float:
    """Share of human-only variance removed at lambda* clipped to [0, 1] (Proposition 1(iii)).

    Q(lam)/Q(0) = 1 - rho2 (2 lam/lam* - lam^2/lam*^2). For lam* in [0, 1] this gives rho2; for
    lam* < 0 the best allowed lambda is 0 and nothing is removed; for lam* > 1 it is evaluated at 1.
    """
    if lam <= 0.0 or rho2 <= 0.0:
        return 0.0
    if lam <= 1.0:
        return rho2
    return rho2 * (2.0 / lam - 1.0 / (lam * lam))


def residual_correlations(problem: Problem, cols) -> dict[str, float]:
    """Unit-weight and contrast-weighted rho^2 and lambda* at the full-human fit theta*.

    rho2_unit and rho2_w are the variance reductions at lambda* clipped to [0, 1] (0 when lambda* < 0);
    the *_raw entries are the unclipped squared correlations.
    """
    theta = fit(problem, problem.y)
    idx = list(range(len(problem.rows)))
    d, r = [], []
    for row, y, t in zip(problem.rows, problem.y, problem.yt):
        p = sigmoid(dot(row, theta))
        d.append(t - p)
        r.append(y - p)
    lam_u, rho_u = weighted_lambda(d, r, [1.0] * len(d))
    # Uniform sampling: (1-pi)/pi is a common factor, so evaluate the weights at pi = 0.5 (factor 1).
    w = lambda_weights(problem, idx, [0.5] * len(idx), theta, cols, horvitz_thompson=False)
    lam_w, rho_w = weighted_lambda(d, r, w)
    m = sum(w) / len(w)
    cv = (sum((x - m) ** 2 for x in w) / len(w)) ** 0.5 / m
    return {"rho2_unit": clipped_reduction(lam_u, rho_u), "rho2_unit_raw": rho_u, "lambda_unit": lam_u,
            "rho2_w": clipped_reduction(lam_w, rho_w), "rho2_w_raw": rho_w, "lambda_w": lam_w, "weight_cv": cv}


def predicted_match(r2: float, ref: float = 0.30) -> float:
    """Solve (1-pi)/pi * (1 - rho^2) = (1-ref)/ref for pi."""
    return ref * (1 - r2) / (1 - ref * r2)


def entry(problem: Problem, cols, obs, obs_ci) -> dict[str, object]:
    rc = residual_correlations(problem, cols)
    return {**rc, "predicted_ppi_match": predicted_match(rc["rho2_w"]),
            "predicted_ppi_match_unit": predicted_match(rc["rho2_unit"]),
            "observed_ppi_match": obs, "observed_ppi_match_ci": obs_ci}


def main() -> None:
    syn = json.load(open(os.path.join(ROOT, "results", "h3_synthetic.json")))
    real = json.load(open(os.path.join(ROOT, "results", "h3_real.json")))
    out = {"synthetic": {}, "real": {}}
    for scen, s in syn["scenarios"].items():
        out["synthetic"][scen] = entry(h3_synthetic.world(scen), list(range(1, h3_synthetic.K + 1)),
                                       s["match_budget_ppi_uniform"], s.get("match_ci_ppi_uniform"))
    env = h3_real.setup()
    for name, (probs, _) in env["judges"].items():
        e = real["judges"].get(name, {})
        out["real"][name] = entry(h3_real.problem_for(env, probs), env["cols"],
                                  e.get("match_budget_ppi_uniform"), e.get("match_ci_ppi_uniform"))
    for g in ("synthetic", "real"):
        for k, v in out[g].items():
            obs = v["observed_ppi_match"]
            print(f"[{g}/{k}] rho2_unit={v['rho2_unit']:.3f} (lam {v['lambda_unit']:.2f}) "
                  f"rho2_w={v['rho2_w']:.3f} (lam {v['lambda_w']:.2f}, weight CV {v['weight_cv']:.2f}) "
                  f"predicted={100 * v['predicted_ppi_match']:.1f}% (unit {100 * v['predicted_ppi_match_unit']:.1f}%) "
                  f"observed={'n/a' if obs is None else f'{100 * obs:.1f}%'} {v['observed_ppi_match_ci']}")
    with open(os.path.join(ROOT, "results", "h3_theory.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
