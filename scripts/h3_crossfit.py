#!/usr/bin/env python3
"""H3 sensitivity: cross-fitted lambda (tuned on the other half of the labels).

The main analysis tunes lambda on the same labels it then uses. Here each battle uses a lambda
tuned on a random other half of the labeled battles. Runs the real-data judges and the synthetic
informative scenario. Writes results/h3_crossfit.json. This is a pre-specified robustness check
(proposed before running it), not a replacement for the main estimator.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.h3sim import simulate, summarize  # noqa: E402

import h3_real  # noqa: E402
import h3_synthetic  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FRACS = [0.05, 0.10, 0.20, 0.30]
N_REP = int(os.environ.get("CARE_N_REP", "200"))
WORKERS = int(os.environ.get("CARE_WORKERS", "16"))
KEYS = ("ppi_uniform", "ppi_uniform_xf", "aptc", "aptc_xf")


def pick(table):
    return {k: {f"{f:g}": {m: table[k][f"{f:g}"].get(m) for m in ("rmse_mean", "coverage_mean", "lambda_mean")}
                for f in FRACS} for k in KEYS}


def main() -> None:
    out = {"fracs": FRACS, "n_rep": N_REP, "real": {}, "synthetic": {}}
    env = h3_real.setup(with_llm=True)
    for name, (probs, _) in env["judges"].items():
        prob = h3_real.problem_for(env, probs)
        sim = simulate(prob, env["cols"], FRACS, N_REP, workers=WORKERS, seed0=17, include_crossfit=True)
        out["real"][name] = pick(summarize(sim))
    prob = h3_synthetic.world("informative")
    sim = simulate(prob, list(range(1, h3_synthetic.K + 1)), FRACS, N_REP, workers=WORKERS, include_crossfit=True)
    out["synthetic"]["informative"] = pick(summarize(sim))
    for group in ("real", "synthetic"):
        for name, t in out[group].items():
            for f in ("0.1", "0.3"):
                cells = " ".join(f"{k}: rmse={t[k][f]['rmse_mean']:.3f} cov={t[k][f]['coverage_mean']:.3f} lam={t[k][f]['lambda_mean']:.2f}" for k in KEYS)
                print(f"[{group}/{name} @{f}] {cells}")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "h3_crossfit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
