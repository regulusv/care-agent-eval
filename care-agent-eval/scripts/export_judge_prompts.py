#!/usr/bin/env python3
"""Export judge prompts for every battle with both trajectories (two orders per battle).

Output: data/judge/prompts.jsonl, one line per (battle, order):
  {"id": "<session_id>:<ab|ba>", "session_id": ..., "order": "ab" | "ba", "messages": [...]}
Order "ab" shows agent0 as A; order "ba" swaps them, so averaging the two removes position bias.

Upload this file to Colab and run colab/run_judge.py there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.data import load_battles, load_trajectories  # noqa: E402
from care.judge_prompt import build_messages  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisive_only", action="store_true", help="skip ties and both-bad votes (H3 uses decisive only)")
    ap.add_argument("--traj_chars", type=int, default=16000, help="character budget per trajectory")
    ap.add_argument("--out", default="prompts.jsonl")
    args = ap.parse_args()
    raw = os.path.join(ROOT, "data", "raw")
    battles = load_battles(os.path.join(raw, "sessions.csv"))
    trajs = load_trajectories(os.path.join(raw, "agent_arena_data.jsonl"))
    out_dir = os.path.join(ROOT, "data", "judge")
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    lengths = []
    with open(os.path.join(out_dir, args.out), "w", encoding="utf-8") as f:
        for b in battles:
            if args.decisive_only and b.vote not in ("A", "B"):
                continue
            ra, rb = trajs.get(b.a.conversation_id), trajs.get(b.b.conversation_id)
            if ra is None or rb is None:
                continue
            instruction = b.task_instruction or ra.get("instruction") or rb.get("instruction") or ""
            for order, (x, y) in (("ab", (ra, rb)), ("ba", (rb, ra))):
                msgs = build_messages(instruction, b.platform, x["traj"], y["traj"], traj_chars=args.traj_chars)
                lengths.append(sum(len(m["content"]) for m in msgs))
                f.write(json.dumps({"id": f"{b.session_id}:{order}", "session_id": b.session_id,
                                    "order": order, "messages": msgs}, ensure_ascii=False) + "\n")
                n += 1
    lengths.sort()
    summary = {"n_prompts": n, "chars_p50": lengths[len(lengths) // 2], "chars_p95": lengths[int(0.95 * len(lengths))],
               "chars_max": lengths[-1], "approx_tokens_total": sum(lengths) // 4}
    with open(os.path.join(out_dir, args.out.replace(".jsonl", "_summary.json")), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
