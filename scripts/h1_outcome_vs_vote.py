#!/usr/bin/env python3
"""H1: does the binary outcome label (Pass@1) explain human pairwise votes?

Reads data/processed/{battles,trajectories}.csv (from build_tables.py) and writes results/h1.json.

Outcome label: the per-agent session `correctness` (0 / 0.5 / 1) from sessions.csv. The same user
who voted also set this label, so H1 asks how much of the vote the voter's own outcome judgment
leaves unexplained.

The jsonl `human_eval_correctness` is NOT a per-agent label: in all battles with both trajectories
it equals (agent0 correctness > 0) for both agents. We record this check and never use the field.

All CIs resample users (cluster bootstrap), because heavy users cast up to 183 votes. Sign tests and
the position-bias test report the exact binomial p-value (votes independent) and a user-clustered
p-value (normal approximation of the user-level sign-flip test, care.stats.clustered_sign_test).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from typing import Callable

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.stats import binom_two_sided_p, cluster_bootstrap, clustered_sign_test, wilson_ci  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROCESS_FEATURES = ["n_steps", "repeat_rate", "max_repeat_run", "idle_frac", "n_destructive"]  # lower is better
N_BOOT = 2000


def fnum(x: str) -> float | None:
    return float(x) if x not in ("", "None", None) else None


def load() -> list[dict[str, str]]:
    with open(os.path.join(ROOT, "data", "processed", "battles.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def winner_loser(row: dict[str, str]) -> tuple[str, str]:
    return ("a", "b") if row["vote"] == "A" else ("b", "a")


def jsonl_label_check(rows: list[dict[str, str]]) -> dict[str, int]:
    """Count battles where the jsonl label equals (agent0 correctness > 0) for both agents."""
    n = match = 0
    for r in rows:
        ja, jb, ca = r["a_jsonl_correctness"], r["b_jsonl_correctness"], fnum(r["a_correctness"])
        if ja == "" or jb == "" or ca is None:
            continue
        n += 1
        match += int(ja == jb == str(int(ca > 0)))
    return {"n_battles_both_traj": n, "n_jsonl_equals_agent0_label_for_both": match}


def rate_with_ci(items: list[dict[str, str]], hit: Callable[[dict[str, str]], bool]) -> dict[str, float]:
    k = sum(1 for r in items if hit(r))
    n = len(items)
    point, lo, hi = cluster_bootstrap(items, lambda r: r["user_id"],
                                      lambda xs: (sum(1 for r in xs if hit(r)) / len(xs)) if xs else float("nan"),
                                      n_boot=N_BOOT)
    wl, wh = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": point, "user_boot_lo": lo, "user_boot_hi": hi, "wilson_lo": wl, "wilson_hi": wh}


def outcome_relation(rows: list[dict[str, str]], label: Callable[[dict[str, str], str], float | None]) -> dict[str, object]:
    usable = []
    for r in rows:
        w, l = winner_loser(r)
        cw, cl = label(r, w), label(r, l)
        if cw is None or cl is None:
            continue
        usable.append({**r, "_rel": "higher" if cw > cl else ("equal" if cw == cl else "lower")})
    out: dict[str, object] = {"n_decisive_with_label": len(usable)}
    for rel in ("higher", "equal", "lower"):
        out[f"winner_outcome_{rel}"] = rate_with_ci(usable, lambda r, rel=rel: r["_rel"] == rel)
    differ = [r for r in usable if r["_rel"] != "equal"]
    out["reversal_given_outcomes_differ"] = rate_with_ci(differ, lambda r: r["_rel"] == "lower")
    return out


def process_sign_tests(rows: list[dict[str, str]]) -> dict[str, object]:
    """Paired sign test: among decisive battles, is the winner's process feature lower than the loser's?"""
    res = {}
    for feat in PROCESS_FEATURES:
        pairs = []
        for r in rows:
            w, l = winner_loser(r)
            vw, vl = fnum(r[f"{w}_{feat}"]), fnum(r[f"{l}_{feat}"])
            if vw is None or vl is None or vw == vl:
                continue
            pairs.append({**r, "_winner_lower": vw < vl})
        k = sum(1 for p in pairs if p["_winner_lower"])
        n = len(pairs)
        stat = rate_with_ci(pairs, lambda p: p["_winner_lower"]) if pairs else {"n": 0}
        stat["sign_test_p"] = binom_two_sided_p(k, n) if n else float("nan")
        if n:
            cl = clustered_sign_test([p["_winner_lower"] for p in pairs], [p["user_id"] for p in pairs])
            stat["sign_test_p_user_clustered"] = cl["p"]
            stat["n_users"] = cl["n_clusters"]
        res[feat] = stat
    return res


def main() -> None:
    rows = load()
    with open(os.path.join(ROOT, "data", "processed", "trajectories.csv"), encoding="utf-8") as f:
        jc = {(t["session_id"], t["side"]): t["jsonl_correctness"] for t in csv.DictReader(f)}
    for r in rows:
        for tag in ("a", "b"):
            r[f"{tag}_jsonl_correctness"] = jc.get((r["session_id"], tag), "")

    votes = {v: sum(1 for r in rows if r["vote"] == v) for v in sorted({r["vote"] for r in rows})}
    decisive = [r for r in rows if r["vote"] in ("A", "B")]
    k_a = sum(1 for r in decisive if r["vote"] == "A")

    pos_cl = clustered_sign_test([r["vote"] == "A" for r in decisive], [r["user_id"] for r in decisive])
    # Confound check: is the left agent (A) also graded more correct by the voter?
    corr_a_higher = sum(1 for r in decisive if fnum(r["a_correctness"]) is not None and fnum(r["b_correctness"]) is not None
                        and fnum(r["a_correctness"]) > fnum(r["b_correctness"]))
    corr_b_higher = sum(1 for r in decisive if fnum(r["a_correctness"]) is not None and fnum(r["b_correctness"]) is not None
                        and fnum(r["a_correctness"]) < fnum(r["b_correctness"]))
    corr_differ = [r for r in decisive if fnum(r["a_correctness"]) is not None and fnum(r["b_correctness"]) is not None
                   and fnum(r["a_correctness"]) != fnum(r["b_correctness"])]
    corr_cl = clustered_sign_test([fnum(r["a_correctness"]) > fnum(r["b_correctness"]) for r in corr_differ],
                                  [r["user_id"] for r in corr_differ])
    eq_dec = [r for r in decisive if fnum(r["a_correctness"]) is not None
              and fnum(r["a_correctness"]) == fnum(r["b_correctness"])]
    k_eq_a = sum(1 for r in eq_dec if r["vote"] == "A")
    eq_cl = clustered_sign_test([r["vote"] == "A" for r in eq_dec], [r["user_id"] for r in eq_dec])

    result: dict[str, object] = {
        "votes": votes,
        "position_bias": {
            "a_wins": k_a, "n_decisive": len(decisive), "a_rate": k_a / len(decisive),
            "binom_p": binom_two_sided_p(k_a, len(decisive)),
            "p_user_clustered": pos_cl["p"], "n_users": pos_cl["n_clusters"],
        },
        "position_correctness_confound": {
            "a_graded_higher": corr_a_higher, "b_graded_higher": corr_b_higher,
            "binom_p": binom_two_sided_p(corr_a_higher, corr_a_higher + corr_b_higher),
            "p_user_clustered": corr_cl["p"],
            "equal_correctness_decisive": {"n": len(eq_dec), "a_wins": k_eq_a, "a_rate": k_eq_a / len(eq_dec),
                                           "binom_p": binom_two_sided_p(k_eq_a, len(eq_dec)),
                                           "p_user_clustered": eq_cl["p"]},
        },
        "session_correctness": outcome_relation(decisive, lambda r, t: fnum(r[f"{t}_correctness"])),
        "jsonl_label_artifact": jsonl_label_check(rows),
    }

    both = [r for r in decisive if r["a_has_traj"] == "1" and r["b_has_traj"] == "1"]
    eq_session = [r for r in both if fnum(r["a_correctness"]) is not None
                  and fnum(r["a_correctness"]) == fnum(r["b_correctness"])]
    both_pass = [r for r in eq_session if fnum(r["a_correctness"]) == 1.0]
    result["process_features"] = {
        "all_decisive_with_both_traj": {"n": len(both), "tests": process_sign_tests(both)},
        "equal_session_correctness": {"n": len(eq_session), "tests": process_sign_tests(eq_session)},
        "both_correct": {"n": len(both_pass), "tests": process_sign_tests(both_pass)},
    }

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "h1.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
