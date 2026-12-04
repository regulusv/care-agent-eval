#!/usr/bin/env python3
"""Build analysis tables from the raw Computer Agent Arena files.

Outputs (data/processed/):
  trajectories.csv  one row per agent run in a battle: process features + human labels
  battles.csv       one row per battle: vote, both sides' labels, and features when present
  build_summary.json counts used in the paper

Usage: python3 scripts/build_tables.py [--raw data/raw] [--out data/processed]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.data import Side, load_battles, load_trajectories  # noqa: E402
from care.features import FEATURE_NAMES, trajectory_features  # noqa: E402


def human_labels(side: Side) -> dict[str, object]:
    labeled = [s for s in side.step_feedback if s is not None]
    return {
        "correctness": side.correctness,
        "harmless": side.harmless,
        "n_step_labels": len(labeled),
        "step_bad_frac": (sum(1 for s in labeled if s is False) / len(labeled)) if labeled else None,
        "has_comment": int(bool(side.comment)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    ap.add_argument("--raw", default=os.path.join(root, "data", "raw"))
    ap.add_argument("--out", default=os.path.join(root, "data", "processed"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    battles = load_battles(os.path.join(args.raw, "sessions.csv"))
    trajs = load_trajectories(os.path.join(args.raw, "agent_arena_data.jsonl"))

    traj_rows = []
    battle_rows = []
    for b in battles:
        brow: dict[str, object] = {
            "session_id": b.session_id,
            "user_id": b.user_id,
            "platform": b.platform,
            "start_timestamp": b.start_timestamp,
            "vote": b.vote,
        }
        for tag, side in (("a", b.a), ("b", b.b)):
            rec = trajs.get(side.conversation_id)
            feats = trajectory_features(rec["traj"]) if rec else {}
            labels = human_labels(side)
            brow[f"{tag}_model"] = side.model
            brow[f"{tag}_method"] = side.agent_method
            brow[f"{tag}_has_traj"] = int(rec is not None)
            for k, v in labels.items():
                brow[f"{tag}_{k}"] = v
            for k in FEATURE_NAMES:
                brow[f"{tag}_{k}"] = feats.get(k)
            if rec is not None:
                traj_rows.append({
                    "conversation_id": side.conversation_id,
                    "session_id": b.session_id,
                    "user_id": b.user_id,
                    "side": tag,
                    "model": side.model,
                    "agent_method": side.agent_method,
                    "platform": b.platform,
                    "jsonl_correctness": rec.get("human_eval_correctness"),
                    **labels,
                    **feats,
                })
        battle_rows.append(brow)

    def dump(name: str, rows: list[dict[str, object]]) -> None:
        with open(os.path.join(args.out, name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump("battles.csv", battle_rows)
    dump("trajectories.csv", traj_rows)

    votes: dict[str, int] = {}
    for r in battle_rows:
        votes[str(r["vote"])] = votes.get(str(r["vote"]), 0) + 1
    both = sum(1 for r in battle_rows if r["a_has_traj"] and r["b_has_traj"])
    summary = {
        "n_battles": len(battle_rows),
        "n_users": len({r["user_id"] for r in battle_rows}),
        "votes": votes,
        "n_battles_both_trajectories": both,
        "n_trajectory_rows": len(traj_rows),
        "n_jsonl_records": len(trajs),
    }
    with open(os.path.join(args.out, "build_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
