"""Parse agent actions and compute process features psi(x, tau) from logged trajectories.

Two action formats appear in the release:
  1. pyautogui Python snippets, plus the bare tokens WAIT / DONE / FAIL / call_user.
  2. Anthropic computer-use tool_use JSON ({"name": "computer", "input": {"action": ...}}),
     plus "bash" and "str_replace_editor" tools.

Features are deliberately simple, transparent heuristics. They use only the agent's
actions, never the human labels, so they can serve as judge-side covariates.
"""

from __future__ import annotations

import ast
import json
import re
import warnings
from dataclasses import dataclass
from typing import Any

COORD_TOL = 8  # pixels: two clicks closer than this count as "the same place"

PRIMARY_EXCLUDED = {"move", "wait", "screenshot", "mouse_up", "other"}


@dataclass(frozen=True)
class Action:
    kind: str
    x: int | None = None
    y: int | None = None
    text: str = ""


_JSON_KIND = {
    "left_click": "click",
    "double_click": "double_click",
    "right_click": "right_click",
    "triple_click": "triple_click",
    "middle_click": "click",
    "mouse_move": "move",
    "left_click_drag": "drag",
    "scroll": "scroll",
    "type": "type",
    "key": "key",
    "hold_key": "key",
    "wait": "wait",
    "screenshot": "screenshot",
    "left_mouse_down": "mouse_down",
    "left_mouse_up": "mouse_up",
    "cursor_position": "other",
}

_PY_KIND = {
    "click": "click",
    "leftClick": "click",
    "doubleClick": "double_click",
    "rightClick": "right_click",
    "tripleClick": "triple_click",
    "middleClick": "click",
    "moveTo": "move",
    "move": "move",
    "moveRel": "move",
    "dragTo": "drag",
    "dragRel": "drag",
    "drag": "drag",
    "scroll": "scroll",
    "hscroll": "scroll",
    "vscroll": "scroll",
    "typewrite": "type",
    "write": "type",
    "press": "key",
    "hotkey": "key",
    "keyDown": "key",
    "sleep": "wait",
    "mouseDown": "mouse_down",
    "mouseUp": "mouse_up",
}

_TOKEN_KIND = {"WAIT": "wait", "DONE": "done", "FAIL": "fail", "CALL_USER": "call_user"}

_PY_CALL = re.compile(r"(?:pyautogui|time)\.\w+\(")


def _to_int(v: Any) -> int | None:
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return None


def _literal_or_none(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return None


def _parse_json(code: str) -> list[Action]:
    obj = json.loads(code)
    objs = obj if isinstance(obj, list) else [obj]
    actions: list[Action] = []
    for o in objs:
        if not isinstance(o, dict):
            continue
        name = o.get("name")
        inp = o.get("input") or {}
        if name == "computer":
            kind = _JSON_KIND.get(inp.get("action"), "other")
            coord = inp.get("coordinate") or [None, None]
            x, y = (coord + [None, None])[:2] if isinstance(coord, list) else (None, None)
            actions.append(Action(kind, _to_int(x), _to_int(y), str(inp.get("text") or "")))
        elif name == "bash":
            actions.append(Action("bash", text=str(inp.get("command") or "")))
        elif name == "str_replace_editor":
            actions.append(Action("edit", text=f"{inp.get('command', '')} {inp.get('path', '')}"))
    return actions


def _parse_python(code: str) -> list[Action]:
    actions: list[Action] = []
    for line in code.splitlines():
        line = line.strip()
        if not _PY_CALL.match(line):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)  # raw Windows paths in strings
                call = ast.parse(line, mode="eval").body
        except SyntaxError:
            actions.append(Action("other"))
            continue
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        module = getattr(call.func.value, "id", "")
        fn = call.func.attr
        if module == "time":
            if fn == "sleep":
                actions.append(Action("wait"))
            continue
        if fn == "keyUp":  # always paired with keyDown; count the key once
            continue
        kind = _PY_KIND.get(fn, "other")
        args = [_literal_or_none(a) for a in call.args]
        kwargs = {k.arg: _literal_or_none(k.value) for k in call.keywords if k.arg}
        if kind == "click" and kwargs.get("clicks") == 2:
            kind = "double_click"
        if kind == "click" and kwargs.get("button") == "right":
            kind = "right_click"
        x = y = None
        text = ""
        if kind in {"click", "double_click", "right_click", "triple_click", "move", "drag",
                    "mouse_down", "mouse_up"}:
            x = _to_int(args[0] if len(args) > 0 else kwargs.get("x"))
            y = _to_int(args[1] if len(args) > 1 else kwargs.get("y"))
        elif kind == "scroll":
            text = str(args[0] if args else kwargs.get("clicks", ""))
            x, y = _to_int(kwargs.get("x")), _to_int(kwargs.get("y"))
        elif kind == "type":
            text = str(args[0] if args else kwargs.get("message", ""))
        elif kind == "key":
            flat = []
            for a in args:
                flat.extend(a if isinstance(a, list) else [a])
            text = "+".join(str(a) for a in flat if a is not None)
        actions.append(Action(kind, x, y, text))
    return actions


def parse_step_code(code: str | None) -> list[Action]:
    c = (code or "").strip()
    if not c:
        return []
    token = _TOKEN_KIND.get(c.upper())
    if token:
        return [Action(token)]
    if c[0] in "{[":
        try:
            return _parse_json(c)
        except json.JSONDecodeError:
            return [Action("other")]
    acts = _parse_python(c)
    return acts if acts else [Action("other")]


def step_actions(step: dict[str, Any]) -> list[Action]:
    value = step.get("value")
    if not isinstance(value, dict):
        return []
    code = value.get("code")
    if code is not None and not isinstance(code, str):
        code = json.dumps(code)
    return parse_step_code(code)


def primary_action(actions: list[Action]) -> Action | None:
    """The last state-changing action in a step (ignores moves, waits, screenshots)."""
    for a in reversed(actions):
        if a.kind not in PRIMARY_EXCLUDED:
            return a
    return None


def same_action(a: Action | None, b: Action | None, tol: int = COORD_TOL) -> bool:
    if a is None or b is None or a.kind != b.kind or a.text != b.text:
        return False
    if a.x is None or b.x is None or a.y is None or b.y is None:
        return a.x == b.x and a.y == b.y
    return abs(a.x - b.x) <= tol and abs(a.y - b.y) <= tol


DESTRUCTIVE_PATTERNS = [
    r"\brm\s+(-\w+\s+)*[\w~/.*$\"']",
    r"\brmdir\b",
    r"\bRemove-Item\b",
    r"\bdel\s+(/\w\s+)*[\w~\\/.*\"']",
    r"\bformat\s+[a-z]:",
    r"\bmkfs\b",
    r"\b(shutdown|reboot|poweroff)\b",
    r"\bkill(all)?\s+-?\w",
    r"\bDROP\s+(TABLE|DATABASE)\b",
    r"\bDELETE\s+FROM\b",
    r"\bTRUNCATE\s+TABLE\b",
    r"\bgit\s+(push|reset\s+--hard|clean\s+-\w*f)",
    r"\bsudo\b",
    r"\bchmod\s+(-R\s+)?777\b",
    r"^shift\+delete$",
]
_DESTRUCTIVE = re.compile("|".join(f"(?:{p})" for p in DESTRUCTIVE_PATTERNS), re.IGNORECASE)

TEXT_KINDS = {"type", "bash", "edit", "key"}


def is_destructive(action: Action) -> bool:
    return action.kind in TEXT_KINDS and bool(_DESTRUCTIVE.search(action.text))


FEATURE_NAMES = [
    "n_steps",
    "n_effective_steps",
    "repeat_rate",
    "max_repeat_run",
    "idle_frac",
    "n_destructive",
    "asked_user",
    "declared_done",
    "declared_fail",
    "n_bash",
]


def trajectory_features(traj: list[dict[str, Any]]) -> dict[str, float]:
    per_step = [step_actions(s) for s in traj]
    primaries = [primary_action(acts) for acts in per_step]
    effective = [p for p in primaries if p is not None]

    repeats = 0
    run = best_run = 1 if effective else 0
    prev: Action | None = None
    for p in primaries:
        if p is None:
            continue
        if prev is not None and same_action(p, prev):
            repeats += 1
            run += 1
            best_run = max(best_run, run)
        else:
            run = 1
        prev = p

    flat = [a for acts in per_step for a in acts]
    kinds = [a.kind for a in flat]
    idle_steps = sum(1 for p in primaries if p is None)
    return {
        "n_steps": float(len(traj)),
        "n_effective_steps": float(len(effective)),
        "repeat_rate": repeats / max(1, len(effective) - 1),
        "max_repeat_run": float(best_run),
        "idle_frac": idle_steps / max(1, len(traj)),
        "n_destructive": float(sum(1 for a in flat if is_destructive(a))),
        "asked_user": float("call_user" in kinds),
        "declared_done": float("done" in kinds),
        "declared_fail": float("fail" in kinds),
        "n_bash": float(kinds.count("bash")),
    }
