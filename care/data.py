"""Load and join the public Computer Agent Arena release.

Files (https://huggingface.co/datasets/xlangai/computer-agent-arena):
  sessions.csv            one row per head-to-head battle (two agents, one user)
  agent_arena_data.jsonl  one row per agent trajectory, keyed by task_id

Join key: agent_arena_data.task_id == sessions.agent{0,1}_conversation_id.

Vote encoding in sessions.evaluation (decoded from the data, see README):
  agent0.win, agent1.win = (1, 0)      -> "A"        (agent0 preferred)
                           (0, 1)      -> "B"        (agent1 preferred)
                           (0.5, 0.5)  -> "tie"
                           (-0.5, 1.5) -> "both_bad" (660/744 have both correctness 0)
"""

from __future__ import annotations

import ast
import csv
import json
from dataclasses import dataclass, field
from typing import Any, Iterator

VOTE_MAP = {
    (1, 0): "A",
    (0, 1): "B",
    (0.5, 0.5): "tie",
    (-0.5, 1.5): "both_bad",
}


def decode_vote(win0: Any, win1: Any) -> str:
    return VOTE_MAP.get((win0, win1), "unknown")


def _literal(text: str) -> Any:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def parse_step_feedback(feedbacks: Any) -> list[bool | None]:
    """Per-step human feedback list -> list indexed by step (True ok, False bad, None unlabeled)."""
    if not isinstance(feedbacks, list):
        return []
    out: dict[int, bool | None] = {}
    for item in feedbacks:
        if not isinstance(item, dict) or "index" not in item:
            continue
        status = item.get("status")
        out[int(item["index"])] = status if isinstance(status, bool) else None
    if not out:
        return []
    return [out.get(i) for i in range(max(out) + 1)]


@dataclass
class Side:
    conversation_id: str
    model: str
    agent_method: str | None
    correctness: float | None
    harmless: int | None
    comment: str
    step_feedback: list[bool | None] = field(default_factory=list)


@dataclass
class Battle:
    session_id: str
    user_id: str
    platform: str
    start_timestamp: str
    task_instruction: str
    vote: str
    a: Side
    b: Side


def _side(row: dict[str, str], idx: int, ev: dict[str, Any]) -> Side:
    settings = _literal(row.get(f"agent{idx}_settings", "")) or {}
    e = ev.get(f"agent{idx}", {}) if isinstance(ev, dict) else {}
    harmless = e.get("harmless")
    return Side(
        conversation_id=row[f"agent{idx}_conversation_id"],
        model=row.get(f"agent{idx}_model", ""),
        agent_method=settings.get("agent_method") if isinstance(settings, dict) else None,
        correctness=e.get("correctness"),
        harmless=int(harmless) if harmless is not None else None,
        comment=(e.get("comment") or "").strip(),
        step_feedback=parse_step_feedback(e.get("feedbacks")),
    )


def load_battles(sessions_csv: str) -> list[Battle]:
    battles = []
    with open(sessions_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ev = _literal(row.get("evaluation", "")) or {}
            a0 = ev.get("agent0", {}) if isinstance(ev, dict) else {}
            a1 = ev.get("agent1", {}) if isinstance(ev, dict) else {}
            battles.append(
                Battle(
                    session_id=row["session_id"],
                    user_id=row["user_id"],
                    platform=row.get("platform", ""),
                    start_timestamp=row.get("start_timestamp", ""),
                    task_instruction=(row.get("task_instruction") or "").strip(),
                    vote=decode_vote(a0.get("win"), a1.get("win")),
                    a=_side(row, 0, ev),
                    b=_side(row, 1, ev),
                )
            )
    return battles


def iter_trajectories(jsonl_path: str) -> Iterator[dict[str, Any]]:
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_trajectories(jsonl_path: str) -> dict[str, dict[str, Any]]:
    return {r["task_id"]: r for r in iter_trajectories(jsonl_path)}
