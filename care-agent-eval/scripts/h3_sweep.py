#!/usr/bin/env python3
"""Proposition 1 sweep: predicted vs observed matching budget of uniform PPI over judge quality.

Synthetic informative world (scripts/h3_synthetic.py) with the judge's logit noise sd swept over
NOISE_LEVELS. The votes are the same in every world; only the judge changes. For each level we
compute the contrast-weighted rho_w^2 (Proposition 1(iii)), the predicted matching budget
0.3 (1 - rho_w^2) / (1 - 0.3 rho_w^2), and the matching budget observed in the label-budget
simulation, with a paired replicate-bootstrap CI. The budget grid is finer near the top so the
interpolated matching budget is accurate.

Writes results/h3_sweep.json.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.h3sim import matching_budget, matching_budget_ci, simulate, summarize  # noqa: E402

import h3_synthetic  # noqa: E402
from h3_theory_check import predicted_match, residual_correlations  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NOISE_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
FRACS = [0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30]
N_REP = int(os.environ.get("CARE_N_REP_SWEEP", "600"))
WORKERS = int(os.environ.get("CARE_WORKERS", "16"))


def main() -> None:
    cols = list(range(1, h3_synthetic.K + 1))
    out = {"noise_levels": NOISE_LEVELS, "fracs": FRACS, "n_rep": N_REP, "levels": []}
    for s in NOISE_LEVELS:
        t0 = time.time()
        prob = h3_synthetic.world("informative", judge_noise=s)
        rc = residual_correlations(prob, cols)
        sim = simulate(prob, cols, FRACS, N_REP, workers=WORKERS, seed0=101)
        table = summarize(sim)
        e = {"judge_noise": s, **rc, "predicted_ppi_match": predicted_match(rc["rho2_w"]),
             "observed_ppi_match": matching_budget(table, "ppi_uniform"),
             "observed_ppi_match_ci": matching_budget_ci(sim, "ppi_uniform"),
             "lambda_hat_30": table["ppi_uniform"]["0.3"]["lambda_mean"],
             "seconds": time.time() - t0}
        out["levels"].append(e)
        obs = e["observed_ppi_match"]
        print(f"[noise {s:g}] rho2_w={e['rho2_w']:.3f} predicted={100 * e['predicted_ppi_match']:.1f}% "
              f"observed={'>30%' if obs is None else f'{100 * obs:.1f}%'} "
              f"CI={e['observed_ppi_match_ci']['lo']}-{e['observed_ppi_match_ci']['hi']} "
              f"lam30={e['lambda_hat_30']:.2f} ({e['seconds']:.0f}s)", flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "h3_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
