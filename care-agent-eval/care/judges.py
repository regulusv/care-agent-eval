"""Judges for H3: a hand-set rule judge, a cross-fitted learned judge, LLM judges from Colab, and a
non-deployable oracle positive control.

All judges return P(agent0 = side A wins) for each battle. None of them sees the battle's own vote.
Label use differs: the rule judge and LLM judges use no human labels; the learned judge is trained on
other users' votes (outside any label budget); the oracle uses the voter's own correctness grades.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from typing import Sequence

from care.bt import fit_logistic, make_row, predict, sigmoid

# Hand-set before looking at any vote; not fitted.
RULE_WEIGHTS = {"declared_done": 1.0, "declared_fail": -1.0, "log_steps": -0.5,
                "repeat_rate": -1.0, "idle_frac": -0.5}


def _rule_score(b: dict[str, object], side: str) -> float:
    return (RULE_WEIGHTS["declared_done"] * float(b[f"{side}_declared_done"])
            + RULE_WEIGHTS["declared_fail"] * float(b[f"{side}_declared_fail"])
            + RULE_WEIGHTS["log_steps"] * math.log1p(float(b[f"{side}_n_steps"]))
            + RULE_WEIGHTS["repeat_rate"] * float(b[f"{side}_repeat_rate"])
            + RULE_WEIGHTS["idle_frac"] * float(b[f"{side}_idle_frac"]))


def rule_judge(battles: Sequence[dict[str, object]]) -> list[float]:
    return [sigmoid(_rule_score(b, "a") - _rule_score(b, "b")) for b in battles]


PROC = ["log_steps", "repeat_rate", "log_max_repeat_run", "idle_frac"]


def _proc(b, side):
    return {"log_steps": math.log1p(float(b[f"{side}_n_steps"])),
            "repeat_rate": float(b[f"{side}_repeat_rate"]),
            "log_max_repeat_run": math.log1p(float(b[f"{side}_max_repeat_run"])),
            "idle_frac": float(b[f"{side}_idle_frac"])}


def xfit_process_judge(battles: Sequence[dict[str, object]], agents: Sequence[str], n_folds: int = 5) -> list[float]:
    """A small learned judge (process reward model): position + process-feature differences only.

    It never sees agent identities, so it cannot copy the agent strengths that H3 estimates, and it
    is cross-fitted by user-grouped folds: each battle's score comes from a model trained on other
    users' votes. Those votes lie outside the H3 label budget, so this is a reference judge that
    uses other users' labels, not a zero-label judge; it must not enter a label-savings claim.
    """
    sizes = Counter(b["user_id"] for b in battles)
    load = [0] * n_folds
    fold = {}
    for u in sorted(sizes, key=lambda u: (-sizes[u], u)):
        f = min(range(n_folds), key=lambda i: (load[i], i))
        fold[u] = f
        load[f] += sizes[u]
    base = 1
    n_params = base + len(PROC)

    def row(b, scale):
        e: dict[int, float] = defaultdict(float)
        e[0] = 1.0
        pa, pb = _proc(b, "a"), _proc(b, "b")
        for k, name in enumerate(PROC):
            e[base + k] = (pa[name] - pb[name]) / scale[name]
        return make_row(dict(e))

    out = [0.5] * len(battles)
    for f in range(n_folds):
        tr = [b for b in battles if fold[b["user_id"]] != f]
        te_idx = [i for i, b in enumerate(battles) if fold[b["user_id"]] == f]
        scale = {}
        for name in PROC:
            vals = [_proc(b, "a")[name] - _proc(b, "b")[name] for b in tr]
            scale[name] = math.sqrt(sum(v * v for v in vals) / len(vals)) or 1.0
        l2 = [1e-4] + [1.0] * len(PROC)
        w = fit_logistic([row(b, scale) for b in tr], [b["y"] for b in tr], n_params, l2)
        preds = predict([row(battles[i], scale) for i in te_idx], w)
        for i, p in zip(te_idx, preds):
            out[i] = p
    return out


def oracle_judge(battles: Sequence[dict[str, object]]) -> list[float]:
    """Positive control, NOT a deployable judge: yt = clip(0.5 + 0.45 (c_a - c_b), 0.05, 0.95).

    c_a, c_b are the per-agent correctness grades that the voter set in the same session, so this
    judge reads the voter's labels. It only shows what Proposition 1 predicts for a judge that
    carries run-level information; it must never enter a label-savings claim. Missing grades give 0.5.
    """
    out = []
    for b in battles:
        ca, cb = b.get("a_correctness"), b.get("b_correctness")
        if ca in (None, "", "None") or cb in (None, "", "None"):
            out.append(0.5)
            continue
        out.append(min(0.95, max(0.05, 0.5 + 0.45 * (float(ca) - float(cb)))))
    return out


def load_llm_judge(path: str, session_ids: Sequence[str]) -> tuple[list[float], dict[str, float]]:
    """Merge the two presentation orders: p = (P(A|ab) + 1 - P(A|ba)) / 2."""
    ab, ba = {}, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sid, order = r["id"].rsplit(":", 1)
            if r.get("p_a") is None:
                continue
            (ab if order == "ab" else ba)[sid] = float(r["p_a"])
    probs, consistent, both, missing = [], 0, 0, 0
    for sid in session_ids:
        p1 = ab.get(sid)
        p2 = None if sid not in ba else 1.0 - ba[sid]
        if p1 is not None and p2 is not None:
            both += 1
            consistent += int((p1 >= 0.5) == (p2 >= 0.5))
            probs.append(0.5 * (p1 + p2))
        elif p1 is not None or p2 is not None:
            probs.append(p1 if p1 is not None else p2)
        else:
            missing += 1
            probs.append(0.5)
    mean_ab = sum(ab.values()) / len(ab) if ab else float("nan")
    mean_ba = sum(ba.values()) / len(ba) if ba else float("nan")
    meta = {"n_both_orders": both, "n_missing": missing,
            "order_consistency": consistent / both if both else float("nan"),
            "mean_p_first_slot_ab": mean_ab, "mean_p_first_slot_ba": mean_ba}
    return [min(0.995, max(0.005, p)) for p in probs], meta


def auc(scores: Sequence[float], labels: Sequence[float]) -> float:
    pairs = sorted(zip(scores, labels))
    n_pos = sum(1 for _, y in pairs if y == 1.0)
    n_neg = len(pairs) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2.0
        rank_sum += avg_rank * sum(1 for k in range(i, j) if pairs[k][1] == 1.0)
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def discover_llm_scores(judge_dir: str) -> dict[str, str]:
    out = {}
    if os.path.isdir(judge_dir):
        for name in sorted(os.listdir(judge_dir)):
            if name.startswith("scores_") and name.endswith(".jsonl"):
                out[name[len("scores_"):-len(".jsonl")]] = os.path.join(judge_dir, name)
    return out
