#!/usr/bin/env python3
"""H3 on real battles: judge audit + label-budget simulation for every available judge.

Sample: decisive battles with both trajectories. "Truth" is the full-human BT fit (agent
strengths + position, ridge as in H2). Each estimator only sees a fraction of the votes.

Judges:
  rule        hand-set process-feature rule (no labels used)
  xfit        logistic model on position + process-feature differences, no agent identities and
              no BT terms, trained on other users' votes (user-grouped cross-fitting). Those votes
              lie outside the label budget: a reference judge, not a zero-label judge.
  oracle      positive control, NOT deployable: built from the voter's own correctness grades,
              yt = clip(0.5 + 0.45 (c_a - c_b), 0.05, 0.95)
  <llm name>  every data/judge/scores_<name>.jsonl produced by colab/run_judge.py

Replicates: CARE_N_REP_H3 seeds per budget (default 1,000). Matching budgets get paired Monte Carlo
CIs (replicate bootstrap).

Writes results/h3_real.json.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.aptc import Problem, active_propensities, fit  # noqa: E402
from care.bt import log_loss, make_row  # noqa: E402
from care.h3sim import matching_budget, matching_budget_ci, simulate, summarize  # noqa: E402
from care.judges import (  # noqa: E402
    auc,
    discover_llm_scores,
    load_llm_judge,
    oracle_judge,
    rule_judge,
    xfit_process_judge,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FRACS = [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30]
N_REP = int(os.environ.get("CARE_N_REP_H3", "1000"))
WORKERS = int(os.environ.get("CARE_WORKERS", "16"))
MIN_AGENT_BATTLES = 30


def load_battles() -> list[dict[str, object]]:
    out = []
    with open(os.path.join(ROOT, "data", "processed", "battles.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["vote"] not in ("A", "B") or r["a_has_traj"] != "1" or r["b_has_traj"] != "1":
                continue
            r = dict(r)
            r["y"] = 1.0 if r["vote"] == "A" else 0.0
            r["agent_a"] = f"{r['a_model']}|{r['a_method']}"
            r["agent_b"] = f"{r['b_model']}|{r['b_method']}"
            out.append(r)
    return out


def audit(battles, probs) -> dict[str, float]:
    y = [b["y"] for b in battles]
    acc = sum(1 for p, t in zip(probs, y) if (p >= 0.5) == (t == 1.0)) / len(y)
    ll = sum(log_loss(p, t) for p, t in zip(probs, y)) / len(y)
    # Length preference: among battles where step counts differ, how often is the shorter run favoured?
    judge_short, human_short, n = 0, 0, 0
    eq_acc_hits, eq_n = 0, 0
    for b, p in zip(battles, probs):
        sa, sb = float(b["a_n_steps"]), float(b["b_n_steps"])
        if sa != sb:
            n += 1
            a_short = sa < sb
            judge_short += int((p >= 0.5) == a_short)
            human_short += int((b["y"] == 1.0) == a_short)
        if b["a_correctness"] == b["b_correctness"]:
            eq_n += 1
            eq_acc_hits += int((p >= 0.5) == (b["y"] == 1.0))
    return {"accuracy": acc, "auc": auc(probs, y), "log_loss": ll,
            "prefers_shorter_run": judge_short / n, "humans_prefer_shorter_run": human_short / n,
            "accuracy_equal_correctness": eq_acc_hits / eq_n if eq_n else float("nan"), "n_equal_correctness": eq_n}


def setup(with_llm: bool = True):
    """Battles, agent columns, BT design, and every judge's probabilities (shared with other H3 scripts)."""
    battles = load_battles()
    agents = sorted({b["agent_a"] for b in battles} | {b["agent_b"] for b in battles})
    aidx = {a: 1 + i for i, a in enumerate(agents)}
    counts = Counter()
    for b in battles:
        counts[b["agent_a"]] += 1
        counts[b["agent_b"]] += 1
    kept = sorted(a for a in agents if counts[a] >= MIN_AGENT_BATTLES)
    cols = [aidx[a] for a in kept]
    rows = [make_row({0: 1.0, aidx[b["agent_a"]]: 1.0, aidx[b["agent_b"]]: -1.0}) for b in battles]
    y = [b["y"] for b in battles]
    l2 = [1e-4] + [1.0] * len(agents)
    judges = {"rule": (rule_judge(battles), {}), "xfit": (xfit_process_judge(battles, agents), {}),
              "oracle": (oracle_judge(battles), {})}
    if with_llm:
        for name, path in discover_llm_scores(os.path.join(ROOT, "data", "judge")).items():
            judges[name] = load_llm_judge(path, [b["session_id"] for b in battles])
    return {"battles": battles, "agents": agents, "kept": kept, "cols": cols, "rows": rows, "y": y,
            "l2": l2, "judges": judges, "excluded_battle": [b["agent_a"] not in kept or b["agent_b"] not in kept
                                                             for b in battles]}


def problem_for(env, probs) -> Problem:
    return Problem(env["rows"], env["y"], [min(0.995, max(0.005, p)) for p in probs], 1 + len(env["agents"]),
                   env["l2"])


def main() -> None:
    env = setup()
    battles, agents, kept, cols = env["battles"], env["agents"], env["kept"], env["cols"]
    excl = env["excluded_battle"]
    result = {"n_battles": len(battles), "n_agents": len(agents), "kept_agents": kept, "fracs": FRACS,
              "n_rep": N_REP, "n_params": 1 + len(agents), "n_excluded_battles": sum(excl), "judges": {}}
    for name, (probs, meta) in env["judges"].items():
        t0 = time.time()
        prob = problem_for(env, probs)
        sim = simulate(prob, cols, FRACS, N_REP, workers=WORKERS, seed0=17)
        table = summarize(sim)
        n = len(battles)
        share = {f"{f:g}": sum(p for p, e in zip(sim["pi_by_frac"][f], excl) if e) / (f * n) for f in FRACS}
        pi_old = active_propensities(prob, 0.1 * n, fit(prob, prob.yt))  # leverage on all parameters
        entry = {
            "audit": {**audit(battles, probs), **meta},
            "table": table,
            "match_budget_aptc": matching_budget(table, "aptc"),
            "match_budget_ppi_uniform": matching_budget(table, "ppi_uniform"),
            "match_budget_human_active_ipw": matching_budget(table, "human_active_ipw"),
            "match_ci_aptc": matching_budget_ci(sim, "aptc"),
            "match_ci_ppi_uniform": matching_budget_ci(sim, "ppi_uniform"),
            "match_ci_human_active_ipw": matching_budget_ci(sim, "human_active_ipw"),
            "active_share_excluded": share,
            "active_share_excluded_allparam_10pct": sum(p for p, e in zip(pi_old, excl) if e) / (0.1 * n),
            "truth_centered": dict(zip(kept, sim["truth_centered"])),
            "judge_centered": dict(zip(kept, sim["judge_centered"])),
            "seconds": time.time() - t0,
        }
        result["judges"][name] = entry
        a = entry["audit"]
        print(f"[{name}] acc={a['accuracy']:.3f} auc={a['auc']:.3f} ll={a['log_loss']:.3f} "
              f"short={a['prefers_shorter_run']:.3f} (humans {a['humans_prefer_shorter_run']:.3f}) "
              f"judge-only RMSE={table['judge_only']['0.3']['rmse_mean']:.3f} "
              f"match30%: aptc={entry['match_budget_aptc']} {entry['match_ci_aptc']} "
              f"ppi={entry['match_budget_ppi_uniform']} {entry['match_ci_ppi_uniform']} "
              f"ipw={entry['match_budget_human_active_ipw']} excluded-share10={share['0.1']:.3f} "
              f"(all-param {entry['active_share_excluded_allparam_10pct']:.3f}) ({entry['seconds']:.0f}s)", flush=True)
        for est in ("human_uniform", "ppi_uniform", "human_active_ipw", "aptc"):
            r10, r30 = table[est]["0.1"], table[est]["0.3"]
            cov = f" cov10={r10['coverage_mean']:.3f} cov30={r30['coverage_mean']:.3f} lam={r10['lambda_mean']:.2f}" if "coverage_mean" in r10 else ""
            print(f"   {est:17s} rmse10={r10['rmse_mean']:.3f}±{r10['rmse_se']:.3f} "
                  f"d10={r10['diff_vs_human_uniform_mean']:+.3f}±{r10['diff_vs_human_uniform_se']:.3f} "
                  f"rmse30={r30['rmse_mean']:.3f} tau10={r10['tau_mean']:.3f}{cov}", flush=True)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "h3_real.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
