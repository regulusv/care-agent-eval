#!/usr/bin/env python3
"""H2: do process features improve prediction of human pairwise votes beyond outcome?

Reads data/processed/battles.csv and writes results/h2.json.

Sample: decisive battles (vote A or B) where both trajectories exist. y = 1 if agent0 (side A,
shown on the left) wins. Every covariate enters as an A-minus-B difference, so the intercept
measures position bias.

Nested models (logistic BT, ridge penalty, fixed a priori):
  M0   position only
  M1   + agent strengths (BT agent strengths, Arena-style; agent = model + scaffold)
  M1P  M1 + process-feature differences, no correctness (the closest analogue of Arena's style
       control, which adds style covariates to agent strengths)
  M2   + correctness difference (the voter's own outcome label)
  M3   + process-feature differences (PA-BT consensus weights theta_0)
  M4   + per-user offsets on the process weights (heavy users only)

Evaluations:
  A. 5-fold cross-validation grouped by user (test users never seen in training): M0-M3, M1P
  B. temporal split (first 80% of battles by start time -> last 20%): M0-M3, M1P
  C. personalization: last 30% of each heavy user's battles held out: M3 vs M4
Paired loss differences get user-cluster bootstrap CIs (95%, and 99% plus a bootstrap p-value for the
equal-correctness subset, which was not pre-registered).
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.bt import fit_logistic, kendall_tau, log_loss, make_row, predict  # noqa: E402
from care.stats import cluster_bootstrap, cluster_bootstrap_p  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SEED = 0
N_FOLDS = 5
N_BOOT = 2000
N_COEF_BOOT = 200
HEAVY_MIN_VOTES = 10
HOLDOUT_FRAC = 0.3
MIN_AGENT_BATTLES_FOR_RANKING = 30

# Ridge penalties, fixed before looking at held-out results. Sensitivity is reported in section D.
L2_INTERCEPT = 1e-4
L2_AGENT = 1.0
L2_FEATURE = 1.0
L2_USER = 10.0

PROCESS = ["log_steps", "repeat_rate", "log_max_repeat_run", "idle_frac"]
MODELS = ["M0", "M1", "M1P", "M2", "M3", "M4"]
CV_MODELS = ["M0", "M1", "M1P", "M2", "M3"]
# Which blocks each model uses: (agent strengths, correctness, process features, user offsets).
SPEC = {"M0": (False, False, False, False), "M1": (True, False, False, False), "M1P": (True, False, True, False),
        "M2": (True, True, False, False), "M3": (True, True, True, False), "M4": (True, True, True, True)}


def fnum(x: str) -> float:
    return float(x)


def transform(r: dict[str, str], tag: str) -> dict[str, float]:
    return {
        "log_steps": math.log1p(fnum(r[f"{tag}_n_steps"])),
        "repeat_rate": fnum(r[f"{tag}_repeat_rate"]),
        "log_max_repeat_run": math.log1p(fnum(r[f"{tag}_max_repeat_run"])),
        "idle_frac": fnum(r[f"{tag}_idle_frac"]),
    }


def load_sample() -> list[dict[str, object]]:
    out = []
    with open(os.path.join(ROOT, "data", "processed", "battles.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["vote"] not in ("A", "B") or r["a_has_traj"] != "1" or r["b_has_traj"] != "1":
                continue
            if r["a_correctness"] in ("", "None") or r["b_correctness"] in ("", "None"):
                continue
            pa, pb = transform(r, "a"), transform(r, "b")
            out.append({
                "session_id": r["session_id"],
                "user_id": r["user_id"],
                "ts": r["start_timestamp"],
                "y": 1.0 if r["vote"] == "A" else 0.0,
                "agent_a": f"{r['a_model']}|{r['a_method']}",
                "agent_b": f"{r['b_model']}|{r['b_method']}",
                "corr_a": fnum(r["a_correctness"]),
                "corr_b": fnum(r["b_correctness"]),
                "proc_a": pa,
                "proc_b": pb,
                "d_corr": fnum(r["a_correctness"]) - fnum(r["b_correctness"]),
                "d_proc": {k: pa[k] - pb[k] for k in PROCESS},
            })
    return out


class Design:
    """Column layout and scaling for one training set."""

    def __init__(self, train: list[dict[str, object]], agents: list[str], heavy_users: list[str]):
        self.agent_idx = {a: 1 + i for i, a in enumerate(agents)}
        self.corr_idx = 1 + len(agents)
        self.proc_idx = {k: self.corr_idx + 1 + i for i, k in enumerate(PROCESS)}
        base = self.corr_idx + 1 + len(PROCESS)
        self.user_idx = {u: base + i * len(PROCESS) for i, u in enumerate(heavy_users)}
        self.n_params = base + len(PROCESS) * len(heavy_users)
        # Scale each difference by its training RMS (keeps antisymmetry: no centering).
        self.scale = {}
        for k in PROCESS:
            vals = [b["d_proc"][k] for b in train]
            self.scale[k] = math.sqrt(sum(v * v for v in vals) / max(1, len(vals))) or 1.0
        vals = [b["d_corr"] for b in train]
        self.corr_scale = math.sqrt(sum(v * v for v in vals) / max(1, len(vals))) or 1.0

    def l2(self) -> list[float]:
        pen = [L2_FEATURE] * self.n_params
        pen[0] = L2_INTERCEPT
        for j in self.agent_idx.values():
            pen[j] = L2_AGENT
        for start in self.user_idx.values():
            for i in range(len(PROCESS)):
                pen[start + i] = L2_USER
        return pen

    def row(self, b: dict[str, object], model: str) -> list[tuple[int, float]]:
        e: dict[int, float] = defaultdict(float)
        e[0] = 1.0
        use_agents, use_corr, use_proc, use_user = SPEC[model]
        if use_agents:
            if b["agent_a"] in self.agent_idx:
                e[self.agent_idx[b["agent_a"]]] += 1.0
            if b["agent_b"] in self.agent_idx:
                e[self.agent_idx[b["agent_b"]]] -= 1.0
        if use_corr:
            e[self.corr_idx] = b["d_corr"] / self.corr_scale
        if use_proc:
            for k in PROCESS:
                e[self.proc_idx[k]] = b["d_proc"][k] / self.scale[k]
        if use_user and b["user_id"] in self.user_idx:
            start = self.user_idx[b["user_id"]]
            for i, k in enumerate(PROCESS):
                e[start + i] = b["d_proc"][k] / self.scale[k]
        return make_row(dict(e))


def fit_predict(train, test, model, agents, heavy_users=()):
    d = Design(train, agents, list(heavy_users))
    w = fit_logistic([d.row(b, model) for b in train], [b["y"] for b in train], d.n_params, d.l2())
    return predict([d.row(b, model) for b in test], w), w, d


def metrics(items: list[dict[str, object]], key: str) -> dict[str, float]:
    n = len(items)
    ll = sum(log_loss(b[key], b["y"]) for b in items) / n
    acc = sum(1 for b in items if (b[key] >= 0.5) == (b["y"] == 1.0)) / n
    brier = sum((b[key] - b["y"]) ** 2 for b in items) / n
    return {"log_loss": ll, "accuracy": acc, "brier": brier, "n": n}


def paired_diff(items, key_new, key_old, alpha: float = 0.05, with_p: bool = False) -> dict[str, float]:
    """Mean log-loss(new) - log-loss(old); negative means the new model is better."""
    def stat(xs):
        return sum(log_loss(b[key_new], b["y"]) - log_loss(b[key_old], b["y"]) for b in xs) / len(xs) if xs else float("nan")
    point, lo, hi = cluster_bootstrap(items, lambda b: b["user_id"], stat, n_boot=N_BOOT, seed=SEED)
    out = {"mean_diff": point, "ci_lo": lo, "ci_hi": hi, "n": len(items),
           "n_users": len({b["user_id"] for b in items})}
    if with_p:
        _, lo99, hi99 = cluster_bootstrap(items, lambda b: b["user_id"], stat, n_boot=N_BOOT, seed=SEED, alpha=0.01)
        out.update(ci99_lo=lo99, ci99_hi=hi99,
                   boot_p_two_sided=cluster_bootstrap_p(items, lambda b: b["user_id"], stat, n_boot=N_BOOT, seed=SEED))
    return out


def group_folds(sample, k):
    """Deterministic user-grouped folds, balanced by row count (largest users first)."""
    sizes = Counter(b["user_id"] for b in sample)
    order = sorted(sizes, key=lambda u: (-sizes[u], u))
    load = [0] * k
    fold_of = {}
    for u in order:
        f = min(range(k), key=lambda i: (load[i], i))
        fold_of[u] = f
        load[f] += sizes[u]
    return fold_of


def eval_cv(sample, agents):
    fold_of = group_folds(sample, N_FOLDS)
    items = [dict(b) for b in sample]
    for f in range(N_FOLDS):
        train = [b for b in items if fold_of[b["user_id"]] != f]
        test = [b for b in items if fold_of[b["user_id"]] == f]
        for m in CV_MODELS:
            preds, _, _ = fit_predict(train, test, m, agents)
            for b, p in zip(test, preds):
                b[f"p_{m}"] = p
    return items


def eval_temporal(sample, agents):
    items = sorted((dict(b) for b in sample), key=lambda b: b["ts"])
    cut = int(0.8 * len(items))
    train, test = items[:cut], items[cut:]
    for m in CV_MODELS:
        preds, _, _ = fit_predict(train, test, m, agents)
        for b, p in zip(test, preds):
            b[f"p_{m}"] = p
    return test


def eval_personalization(sample, agents):
    counts = Counter(b["user_id"] for b in sample)
    heavy = sorted(u for u, c in counts.items() if c >= HEAVY_MIN_VOTES)
    by_user = defaultdict(list)
    for b in sample:
        by_user[b["user_id"]].append(dict(b))
    train, test = [], []
    for u, bs in by_user.items():
        bs.sort(key=lambda b: b["ts"])
        if u in heavy:
            cut = int(math.ceil((1 - HOLDOUT_FRAC) * len(bs)))
            train += bs[:cut]
            test += bs[cut:]
        else:
            train += bs
    for m in ("M3", "M4"):
        preds, _, _ = fit_predict(train, test, m, agents, heavy if m == "M4" else ())
        for b, p in zip(test, preds):
            b[f"p_{m}"] = p
    return heavy, test


def coefficients(sample, agents):
    """M3 on all data, with user-cluster bootstrap CIs for the non-agent coefficients."""
    _, w, d = fit_predict(sample, sample, "M3", agents)
    names = {"position_intercept": 0, "correctness": d.corr_idx, **{k: d.proc_idx[k] for k in PROCESS}}
    groups = defaultdict(list)
    for b in sample:
        groups[b["user_id"]].append(b)
    users = sorted(groups)
    rng = random.Random(SEED)
    draws = defaultdict(list)
    for _ in range(N_COEF_BOOT):
        boot = []
        for _u in users:
            boot.extend(groups[users[rng.randrange(len(users))]])
        _, wb, db = fit_predict(boot, boot[:1], "M3", agents)
        bidx = {"position_intercept": 0, "correctness": db.corr_idx, **{k: db.proc_idx[k] for k in PROCESS}}
        for n in names:
            draws[n].append(wb[bidx[n]])
    out = {}
    for n, j in names.items():
        ds = sorted(draws[n])
        lo, hi = ds[int(0.025 * len(ds))], ds[int(math.ceil(0.975 * len(ds))) - 1]
        out[n] = {"coef_per_sd": w[j], "ci_lo": lo, "ci_hi": hi,
                  "odds_ratio_per_sd": math.exp(w[j]), "sd_of_difference": (d.scale.get(n) if n in d.scale else (d.corr_scale if n == "correctness" else None))}
    return out, w, d


def rankings(sample, agents, w, d):
    """Agent utility = strength + theta_corr * mean correctness + kappa * theta_proc . mean features."""
    feats = defaultdict(lambda: defaultdict(list))
    for b in sample:
        for side in ("a", "b"):
            a = b[f"agent_{side}"]
            feats[a]["corr"].append(b[f"corr_{side}"])
            for k in PROCESS:
                feats[a][k].append(b[f"proc_{side}"][k])
    counts = Counter()
    for b in sample:
        counts[b["agent_a"]] += 1
        counts[b["agent_b"]] += 1
    keep = sorted(a for a in agents if counts[a] >= MIN_AGENT_BATTLES_FOR_RANKING)

    def mean(xs):
        return sum(xs) / len(xs)

    def utility(a, kappa):
        u = w[d.agent_idx[a]] + w[d.corr_idx] * mean(feats[a]["corr"]) / d.corr_scale
        u += kappa * sum(w[d.proc_idx[k]] * mean(feats[a][k]) / d.scale[k] for k in PROCESS)
        return u

    _, w1, d1 = fit_predict(sample, sample[:1], "M1", agents)
    elo = [w1[d1.agent_idx[a]] for a in keep]
    out = {"agents": keep, "n_battles": {a: counts[a] for a in keep}, "elo_M1": dict(zip(keep, elo))}
    base = [utility(a, 0.0) for a in keep]
    for kappa in (0.0, 1.0, 2.0):
        u = [utility(a, kappa) for a in keep]
        order = [a for _, a in sorted(zip(u, keep), reverse=True)]
        out[f"kappa_{kappa:g}"] = {
            "utility": dict(zip(keep, u)),
            "order": order,
            "kendall_tau_vs_elo": kendall_tau(u, elo),
            "kendall_tau_vs_outcome_only": kendall_tau(u, base),
        }
    o0, o1 = out["kappa_0"]["order"], out["kappa_1"]["order"]
    out["top5_outcome_only"] = o0[:5]
    out["top5_process_aware"] = o1[:5]
    out["max_rank_shift_kappa1"] = max(abs(o0.index(a) - o1.index(a)) for a in keep)
    return out


def sensitivity(sample, agents):
    """Grouped-CV M3 - M2 log-loss difference under other ridge strengths."""
    global L2_AGENT, L2_FEATURE
    saved = (L2_AGENT, L2_FEATURE)
    out = {}
    for mult in (0.3, 3.0):
        L2_AGENT, L2_FEATURE = saved[0] * mult, saved[1] * mult
        items = eval_cv(sample, agents)
        out[f"l2_x{mult:g}"] = {"M2": metrics(items, "p_M2"), "M3": metrics(items, "p_M3"),
                                "M3_minus_M2": paired_diff(items, "p_M3", "p_M2")}
    L2_AGENT, L2_FEATURE = saved
    return out


def main() -> None:
    sample = load_sample()
    agents = sorted({b["agent_a"] for b in sample} | {b["agent_b"] for b in sample})
    result: dict[str, object] = {
        "n_battles": len(sample),
        "n_users": len({b["user_id"] for b in sample}),
        "n_agents": len(agents),
        "penalties": {"intercept": L2_INTERCEPT, "agent": L2_AGENT, "feature": L2_FEATURE, "user": L2_USER},
    }

    cv = eval_cv(sample, agents)
    result["A_grouped_cv"] = {
        "metrics": {m: metrics(cv, f"p_{m}") for m in CV_MODELS},
        "M1_minus_M0": paired_diff(cv, "p_M1", "p_M0"),
        "M1P_minus_M1": paired_diff(cv, "p_M1P", "p_M1", with_p=True),
        "M2_minus_M1": paired_diff(cv, "p_M2", "p_M1"),
        "M3_minus_M2": paired_diff(cv, "p_M3", "p_M2"),
    }
    eq = [b for b in cv if b["d_corr"] == 0.0]
    result["A_grouped_cv"]["equal_correctness_subset"] = {
        "metrics": {m: metrics(eq, f"p_{m}") for m in ("M1", "M1P", "M2", "M3")},
        "M3_minus_M2": paired_diff(eq, "p_M3", "p_M2", with_p=True),
        "M1P_minus_M1": paired_diff(eq, "p_M1P", "p_M1", with_p=True),
    }

    tmp = eval_temporal(sample, agents)
    result["B_temporal"] = {
        "metrics": {m: metrics(tmp, f"p_{m}") for m in CV_MODELS},
        "M3_minus_M2": paired_diff(tmp, "p_M3", "p_M2"),
        "M1P_minus_M1": paired_diff(tmp, "p_M1P", "p_M1", with_p=True),
    }

    heavy, ptest = eval_personalization(sample, agents)
    result["C_personalization"] = {
        "n_heavy_users": len(heavy),
        "metrics": {m: metrics(ptest, f"p_{m}") for m in ("M3", "M4")},
        "M4_minus_M3": paired_diff(ptest, "p_M4", "p_M3"),
    }

    coefs, w, d = coefficients(sample, agents)
    result["coefficients_M3_full_data"] = coefs
    result["rankings"] = rankings(sample, agents, w, d)
    result["D_sensitivity"] = sensitivity(sample, agents)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "h2.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in result.items() if k != "rankings"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
