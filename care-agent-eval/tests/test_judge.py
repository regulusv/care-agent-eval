import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "colab"))

import run_judge  # noqa: E402
from care.judge_prompt import build_messages, format_trajectory  # noqa: E402


def step(code, thought="t"):
    return {"index": 0, "image": "", "value": {"thought": thought, "code": code}}


class FakeTok:
    """Mimics a chat template that rejects the system role unless merged."""

    def __init__(self, allow_system):
        self.allow_system = allow_system

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        if not self.allow_system and any(m["role"] == "system" for m in msgs):
            raise ValueError("System role not supported")
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs)


class TestJudgePrompt(unittest.TestCase):
    def test_messages_contain_both_agents_and_question(self):
        msgs = build_messages("Open the file", "Ubuntu", [step("pyautogui.click(1, 2)")], [step("DONE")])
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        u = msgs[1]["content"]
        self.assertIn("=== Agent A ===", u)
        self.assertIn("click(1, 2)", u)
        self.assertIn("=== Agent B ===", u)
        self.assertTrue(u.endswith("A or B."))

    def test_long_trajectory_is_shortened(self):
        traj = [step("pyautogui.click(1, 2)", thought="x" * 500) for _ in range(200)]
        text = format_trajectory(traj)
        self.assertIn("steps omitted", text)
        self.assertIn("Total steps: 200", text)
        self.assertLess(len(text), 17000)

    def test_dict_thought_does_not_crash(self):
        text = format_trajectory([{"value": {"thought": {"a": 1}, "code": "WAIT"}}])
        self.assertIn("wait", text)


class TestRunJudge(unittest.TestCase):
    def test_letter_logprobs_and_finish(self):
        best = run_judge.letter_logprobs([(" A", math.log(0.6)), ("B", math.log(0.2)), ("C", 0.0)])
        out = run_judge.finish("x", best, "A")
        self.assertAlmostEqual(out["p_a"], 0.75)
        none = run_judge.finish("y", run_judge.letter_logprobs([("C", 0.0)]), "C")
        self.assertIsNone(none["p_a"])

    def test_system_role_fallback(self):
        rows = [{"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]}]
        prompts, merged = run_judge.build_prompts(FakeTok(allow_system=False), rows, False)
        self.assertTrue(merged)
        self.assertEqual(prompts[0], "user:S\n\nU")
        prompts, merged = run_judge.build_prompts(FakeTok(allow_system=True), rows, False)
        self.assertFalse(merged)


if __name__ == "__main__":
    unittest.main()
