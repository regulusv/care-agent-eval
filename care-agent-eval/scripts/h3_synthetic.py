#!/usr/bin/env python3
"""H3 step 1: check the estimators on synthetic data where the judge bias is known.

Four judge scenarios on a BT world shaped like the real data (13 agents, 1,300 battles, skewed
agent frequencies, small position effect). Each battle also has a run-level quality gap q_i (one
run loops, the other is clean), so a vote depends on more than the two agents' strengths:
    y_i ~ Bernoulli(sigmoid(z_i + q_i)),  z_i = 0.15 + s_a - s_b,  q_i ~ N(0, 1.5^2)

  informative   judge reads the runs: logit = 0.8 (z + q) + noise
  biased        judge reads the runs but also prefers verbose agents: + 1.0 (v_a - v_b)
  agent_only    judge knows only agent strengths: logit = z (no run-level information)
  uninformative judge output is unrelated to the votes

Checks: (1) DR estimators are unbiased for the full-human fit and their design-based 95% CIs
cover; (2) judge-only stays biased under the biased judge; (3) labels are saved only when the
judge predicts individual votes beyond agent identity (agent_only gives no gain); (4) the
pre-registered linear-DR form is much noisier than the PPI++-weighted form.

Writes results/h3_synthetic.json.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.aptc import Problem  # noqa: E402
from care.bt import make_row, sigmoid  # noqa: E402
from care.h3sim import matching_budget, matching_budget_ci, simulate, summarize  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
K, N = 13, 1300
Q_SD = 1.5
FRACS = [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30]
N_REP = int(os.environ.get("CARE_N_REP_H3", "1000"))
WORKERS = int(os.environ.get("CARE_WORKERS", "16"))


def world(scenario: str, seed: int = 0, judge_noise: float = 0.5) -> Problem:
    """Synthetic battles; judge_noise is the sd of the informative judge's logit noise (used by the sweep)."""
    rng = random.Random(seed)
    strengths = [rng.gauss(0, 1) for _ in range(K)]
    verbosity = [rng.gauss(0, 1) for _ in range(K)]
    freq = [1.0 / (k + 1) ** 0.7 for k in range(K)]
    rows, y, yt = [], [], []
    for _ in range(N):
        a = rng.choices(range(K), weights=freq)[0]
        b = rng.choices([k for k in range(K) if k != a], weights=[freq[k] for k in range(K) if k != a])[0]
        z = 0.15 + strengths[a] - strengths[b]
        q = rng.gauss(0, Q_SD)
        rows.append(make_row({0: 1.0, 1 + a: 1.0, 1 + b: -1.0}))
        y.append(1.0 if rng.random() < sigmoid(z + q) else 0.0)
        if scenario == "informative":
            lt = 0.8 * (z + q) + rng.gauss(0, judge_noise)
        elif scenario == "biased":
            lt = 0.8 * (z + q) + 1.0 * (verbosity[a] - verbosity[b]) + rng.gauss(0, 0.5)
        elif scenario == "agent_only":
            lt = z
        else:
            lt = rng.gauss(0, 0.4)
        yt.append(min(0.995, max(0.005, sigmoid(lt))))
    return Problem(rows, y, yt, 1 + K, [1e-4] + [1.0] * K)


def main() -> None:
    out = {"K": K, "N": N, "fracs": FRACS, "n_rep": N_REP, "scenarios": {}}
    for scenario in ("informative", "biased", "agent_only", "uninformative"):
        t0 = time.time()
        prob = world(scenario)
        sim = simulate(prob, list(range(1, K + 1)), FRACS, N_REP, workers=WORKERS, include_linear=True)
        table = summarize(sim)
        out["scenarios"][scenario] = {
            "table": table,
            "judge_only_rmse": table["judge_only"]["0.3"]["rmse_mean"],
            "match_budget_aptc": matching_budget(table, "aptc"),
            "match_budget_ppi_uniform": matching_budget(table, "ppi_uniform"),
            "match_ci_aptc": matching_budget_ci(sim, "aptc"),
            "match_ci_ppi_uniform": matching_budget_ci(sim, "ppi_uniform"),
            "seconds": time.time() - t0,
        }
        s = out["scenarios"][scenario]
        print(f"[{scenario}] {s['seconds']:.0f}s judge-only RMSE={s['judge_only_rmse']:.3f} "
              f"match30%: aptc={s['match_budget_aptc']} ppi={s['match_budget_ppi_uniform']}", flush=True)
        for name in ("human_uniform", "ppi_uniform", "human_active_ipw", "aptc", "aptc_linear_prereg"):
            r10, r30 = table[name]["0.1"], table[name]["0.3"]
            cov = f" cov10={r10['coverage_mean']:.3f} cov30={r30['coverage_mean']:.3f} lam10={r10['lambda_mean']:.2f}" if "coverage_mean" in r10 else ""
            print(f"   {name:17s} rmse10={r10['rmse_mean']:.3f} rmse30={r30['rmse_mean']:.3f} "
                  f"bias10={r10['abs_bias_mean']:.3f}{cov}", flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "h3_synthetic.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
