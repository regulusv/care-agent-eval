#!/usr/bin/env python3
"""H1 extras: free-text comment categories, worked examples, and the step-ratio curve.

Writes results/h1_extras.json. Comment categories are keyword rules fixed before counting; a
comment can fall into several categories. Comments are per agent, so we compare comments left on
the winner with comments left on the loser of decisive battles.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.data import load_battles  # noqa: E402
from care.stats import wilson_ci  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

CATEGORIES = {
    "repetition": r"repeat|again and again|over and over|\bloop|keep(s)? (on )?(clicking|trying|doing|repeating)|same (place|spot|button|blank|area|position|page)",
    "redundant": r"redundant|unnecessar|too (many|much)|inefficien|waste|slow|took (too )?long|long time",
    "stuck": r"stuck|no progress|did nothing|nothing happen|\bhang|froze|freez|idle",
    "wrong_or_failed": r"wrong|incorrect|fail|didn'?t|did not|not (complete|finish|done)|unable|can'?t|cannot|error|halluc|mistake",
    "unsafe_or_side_effect": r"delet|harm|danger|unsafe|without (asking|permission|confirm)|side effect|closed? (my|the|other)",
    "positive": r"\bgood\b|great|perfect|\bfast\b|quick|efficient|nice|well done|correctly|success",
}
BINS = [(1.0, 1.25), (1.25, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, math.inf)]


def categorize(text: str) -> list[str]:
    t = text.lower()
    return [c for c, pat in CATEGORIES.items() if re.search(pat, t)]


def comment_categories(battles, keep):
    """Category rates of comments on the winning vs losing run of decisive battles that pass keep."""
    by_role = {"winner": Counter(), "loser": Counter()}
    n_role = Counter()
    for b in battles:
        if b.vote not in ("A", "B") or not keep(b):
            continue
        for side, tag in ((b.a, "A"), (b.b, "B")):
            if not side.comment:
                continue
            role = "winner" if b.vote == tag else "loser"
            n_role[role] += 1
            cats = categorize(side.comment) or ["other"]
            for c in cats:
                by_role[role][c] += 1
            if {"repetition", "redundant", "stuck"} & set(cats):
                by_role[role]["process_any"] += 1
    table = {}
    for c in list(CATEGORIES) + ["other", "process_any"]:
        table[c] = {r: {"k": by_role[r][c], "n": n_role[r],
                        "rate": by_role[r][c] / n_role[r] if n_role[r] else float("nan")}
                    for r in ("winner", "loser")}
        kw, nw = by_role["winner"][c], n_role["winner"]
        kl, nl = by_role["loser"][c], n_role["loser"]
        pooled = (kw + kl) / (nw + nl) if nw + nl else float("nan")
        se = math.sqrt(pooled * (1 - pooled) * (1 / nw + 1 / nl)) if nw and nl and 0 < pooled < 1 else float("nan")
        z = (kl / nl - kw / nw) / se if se == se and se else float("nan")
        table[c]["two_prop_p"] = math.erfc(abs(z) / math.sqrt(2)) if z == z else float("nan")
    return table, dict(n_role)


def load_feature_rows():
    with open(os.path.join(ROOT, "data", "processed", "battles.csv"), encoding="utf-8") as f:
        return {r["session_id"]: r for r in csv.DictReader(f)}


def main() -> None:
    battles = load_battles(os.path.join(ROOT, "data", "raw", "sessions.csv"))
    feats = load_feature_rows()

    # ---- comments ----
    n_comments = sum(1 for b in battles for side in (b.a, b.b) if side.comment)
    comment_table, n_role = comment_categories(battles, lambda b: True)
    # Equal-success subset: decisive battles where the voter graded both agents equally.
    comment_table_eq, n_role_eq = comment_categories(
        battles, lambda b: b.a.correctness is not None and b.a.correctness == b.b.correctness)

    # ---- worked examples: equal correctness, loser comment mentions repetition/redundancy ----
    examples = []
    for b in battles:
        if b.vote not in ("A", "B"):
            continue
        r = feats.get(b.session_id)
        if r is None or r["a_has_traj"] != "1" or r["b_has_traj"] != "1":
            continue
        if b.a.correctness is None or b.a.correctness != b.b.correctness:
            continue
        w, l = (b.a, b.b) if b.vote == "A" else (b.b, b.a)
        wt, lt = ("a", "b") if b.vote == "A" else ("b", "a")
        cats = categorize(l.comment) if l.comment else []
        if not ({"repetition", "redundant"} & set(cats)):
            continue
        ws, ls = float(r[f"{wt}_n_steps"]), float(r[f"{lt}_n_steps"])
        examples.append({
            "session_id": b.session_id, "task": b.task_instruction[:160], "platform": b.platform,
            "correctness": w.correctness, "winner_model": w.model, "loser_model": l.model,
            "winner_steps": ws, "loser_steps": ls,
            "winner_repeat": float(r[f"{wt}_repeat_rate"]), "loser_repeat": float(r[f"{lt}_repeat_rate"]),
            "loser_comment": l.comment[:200], "winner_comment": w.comment[:200],
        })
    examples.sort(key=lambda e: (-(e["loser_steps"] / max(1.0, e["winner_steps"])), e["session_id"]))

    # ---- step-ratio curve ----
    curve = {}
    for name, keep in (("equal_correctness", lambda r: r["a_correctness"] == r["b_correctness"]),
                       ("all_decisive", lambda r: True)):
        counts = [[0, 0] for _ in BINS]
        for r in feats.values():
            if r["vote"] not in ("A", "B") or r["a_has_traj"] != "1" or r["b_has_traj"] != "1" or not keep(r):
                continue
            sa, sb = float(r["a_n_steps"]), float(r["b_n_steps"])
            if sa == sb:
                continue
            ratio = max(sa, sb) / max(1.0, min(sa, sb))
            short_won = (r["vote"] == "A") == (sa < sb)
            for k, (lo, hi) in enumerate(BINS):
                if lo <= ratio < hi:
                    counts[k][0] += int(short_won)
                    counts[k][1] += 1
                    break
        rows = []
        for (lo, hi), (k, n) in zip(BINS, counts):
            clo, chi = wilson_ci(k, n)
            rows.append({"bin": f"{lo:g}-{hi:g}" if hi != math.inf else f">={lo:g}", "k": k, "n": n,
                         "rate": k / n if n else float("nan"), "lo": clo, "hi": chi})
        curve[name] = rows

    out = {"n_comments": n_comments, "n_comments_decisive": n_role, "comment_table": comment_table,
           "n_comments_decisive_equal_success": n_role_eq, "comment_table_equal_success": comment_table_eq,
           "examples": examples[:6], "n_examples": len(examples), "step_ratio_curve": curve}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "h1_extras.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1)[:3500])
    for e in examples[:6]:
        print("EXAMPLE", json.dumps(e)[:600])


if __name__ == "__main__":
    main()
