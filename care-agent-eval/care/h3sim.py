"""Replicate the H3 label-budget simulation and summarize it (shared by synthetic and real runs)."""

from __future__ import annotations

import math
import multiprocessing as mp
import random
from typing import Sequence

from care.aptc import (
    Problem,
    active_propensities,
    centered,
    contrast_ci,
    fit,
    rmse,
    run_estimators,
)
from care.bt import kendall_tau

ESTIMATORS = ["judge_only", "human_uniform", "ppi_uniform", "human_active_ipw", "aptc"]

_G: dict[str, object] = {}


def _init(problem, cols, truth_c, theta_judge, pi_by_frac, include_linear, include_crossfit=False):
    _G.update(problem=problem, cols=cols, truth_c=truth_c, theta_judge=theta_judge, pi_by_frac=pi_by_frac,
              include_linear=include_linear, include_crossfit=include_crossfit)


def _one(task):
    frac, seed = task
    p: Problem = _G["problem"]
    cols = _G["cols"]
    truth_c = _G["truth_c"]
    res = run_estimators(p, frac, seed, _G["theta_judge"], _G["pi_by_frac"][frac], _G["include_linear"],
                         _G["include_crossfit"], cols=cols)
    out = {"frac": frac, "seed": seed}
    for name, r in res.items():
        th = r["theta"]
        est_c = centered(th, cols)
        m = {"rmse": rmse(est_c, truth_c), "tau": kendall_tau(est_c, truth_c), "n_labels": r["n_labels"],
             "theta_c": est_c}
        if "cov" in r:
            hits = 0
            for k in range(len(cols)):
                lo, hi = contrast_ci(th, r["cov"], cols, k)
                hits += int(lo <= truth_c[k] <= hi)
            m["coverage"] = hits / len(cols)
            m["lambda"] = r["lambda"]
        out[name] = m
    return out


def rep_seed(seed0: int, frac: float, r: int) -> int:
    """Seed of replicate r at budget frac. It depends on the budget value, not its grid position, so
    runs with different budget grids (main analysis, cross-fit check) share draws at equal budgets."""
    return seed0 + 1_000_003 * int(round(frac * 10000)) + r


def simulate(problem: Problem, cols: Sequence[int], fracs: Sequence[float], n_rep: int,
             workers: int = 16, seed0: int = 0, include_linear: bool = False,
             include_crossfit: bool = False) -> dict[str, object]:
    """Run n_rep replicates per budget. cols are the evaluated agent columns: they define the RMSE
    target, the contrast leverage for active sampling, and the contrast weights for lambda."""
    theta_true = fit(problem, problem.y)
    truth_c = centered(theta_true, cols)
    theta_judge = fit(problem, problem.yt)
    n = len(problem.rows)
    pi_by_frac = {f: active_propensities(problem, f * n, theta_judge, cols=list(cols)) for f in fracs}
    tasks = [(f, rep_seed(seed0, f, r)) for f in fracs for r in range(n_rep)]
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init,
                  initargs=(problem, list(cols), truth_c, theta_judge, pi_by_frac, include_linear,
                            include_crossfit)) as pool:
        reps = pool.map(_one, tasks, chunksize=4)
    return {"truth_centered": truth_c, "judge_centered": centered(theta_judge, cols),
            "replicates": reps, "fracs": list(fracs), "n": n, "n_rep": n_rep, "pi_by_frac": pi_by_frac}


def _q(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _mean_sd(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
    return m, sd


def summarize(sim: dict[str, object]) -> dict[str, object]:
    """Per estimator and budget: mean RMSE with its Monte Carlo SE, the paired RMSE difference to
    human-uniform (same seeds, so the same uniform draws), Kendall tau, labels, bias, coverage."""
    reps = sim["replicates"]
    truth_c = sim["truth_centered"]
    table = {}
    names = [n for n in ESTIMATORS + ["aptc_linear_prereg", "ppi_uniform_xf", "aptc_xf"] if n in reps[0]]
    for name in names:
        rows = {}
        for f in sim["fracs"]:
            sub = [r for r in reps if r["frac"] == f]
            rs = [r[name] for r in sub]
            rm = [r["rmse"] for r in rs]
            m, sd = _mean_sd(rm)
            diff = [r[name]["rmse"] - r["human_uniform"]["rmse"] for r in sub]
            dm, dsd = _mean_sd(diff)
            mean_c = [sum(r["theta_c"][k] for r in rs) / len(rs) for k in range(len(truth_c))]
            entry = {
                "rmse_mean": m,
                "rmse_sd": sd,
                "rmse_se": sd / math.sqrt(len(rm)),
                "rmse_p025": _q(rm, 0.025),
                "rmse_p975": _q(rm, 0.975),
                "diff_vs_human_uniform_mean": dm,
                "diff_vs_human_uniform_se": dsd / math.sqrt(len(diff)),
                "tau_mean": sum(r["tau"] for r in rs) / len(rs),
                "labels_mean": sum(r["n_labels"] for r in rs) / len(rs),
                "abs_bias_mean": sum(abs(a - b) for a, b in zip(mean_c, truth_c)) / len(truth_c),
            }
            if "coverage" in rs[0]:
                entry["coverage_mean"] = sum(r["coverage"] for r in rs) / len(rs)
                entry["lambda_mean"] = sum(r["lambda"] for r in rs) / len(rs)
            rows[f"{f:g}"] = entry
        table[name] = rows
    return table


def _match(curve: dict[float, float], target: float, rtol: float = 1e-6) -> float | None:
    prev = None
    for f in sorted(curve):
        r = curve[f]
        if r <= target * (1.0 + rtol):  # tolerance: lambda = 0 reproduces human-only up to rounding
            if prev is None:
                return f
            f0, r0 = prev
            return f0 + (r0 - target) * (f - f0) / (r0 - r) if r0 != r else f
        prev = (f, r)
    return None


def matching_budget(table: dict[str, object], estimator: str, reference: str = "human_uniform",
                    ref_frac: float = 0.30) -> float | None:
    """Smallest label fraction at which `estimator` reaches the reference RMSE at ref_frac (interpolated).

    Returns None when the estimator never reaches it on the grid (censored above the largest budget)."""
    target = table[reference][f"{ref_frac:g}"]["rmse_mean"]
    return _match({float(f): v["rmse_mean"] for f, v in table[estimator].items()}, target)


def matching_budget_ci(sim: dict[str, object], estimator: str, reference: str = "human_uniform",
                       ref_frac: float = 0.30, n_boot: int = 400, seed: int = 0) -> dict[str, object]:
    """Monte Carlo uncertainty of the matching budget: resample replicate indices with replacement
    (the same indices for the estimator and the reference, so the comparison stays paired) and
    recompute it. Censored draws (never reaching the target) count as above the grid."""
    reps = sim["replicates"]
    fracs = sim["fracs"]
    by = {f: [r for r in reps if r["frac"] == f] for f in fracs}
    n = min(len(v) for v in by.values())
    est = {f: [r[estimator]["rmse"] for r in by[f]] for f in fracs}
    ref = [r[reference]["rmse"] for r in by[ref_frac]]
    rng = random.Random(seed)
    draws, censored = [], 0
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        target = sum(ref[i] for i in ix) / n
        curve = {f: sum(est[f][i] for i in ix) / n for f in fracs}
        mb = _match(curve, target)
        if mb is None:
            censored += 1
        else:
            draws.append(mb)
    full = [d for d in draws] + [math.inf] * censored
    full.sort()
    lo = full[int(math.floor(0.025 * len(full)))]
    hi = full[min(len(full) - 1, int(math.ceil(0.975 * len(full))) - 1)]
    se = _mean_sd(draws)[1] if len(draws) > 1 else float("nan")
    return {"lo": None if math.isinf(lo) else lo, "hi": None if math.isinf(hi) else hi, "se": se,
            "share_censored": censored / n_boot, "n_boot": n_boot}
