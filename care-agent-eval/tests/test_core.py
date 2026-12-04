import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.data import decode_vote, parse_step_feedback  # noqa: E402
from care.features import (  # noqa: E402
    Action,
    is_destructive,
    parse_step_code,
    primary_action,
    same_action,
    trajectory_features,
)
from care.stats import binom_two_sided_p, cluster_bootstrap, cluster_bootstrap_p, clustered_sign_test, wilson_ci  # noqa: E402


def step(code):
    return {"index": 0, "image": "", "value": {"thought": "", "code": code}}


class TestVotes(unittest.TestCase):
    def test_decode(self):
        self.assertEqual(decode_vote(1, 0), "A")
        self.assertEqual(decode_vote(0, 1), "B")
        self.assertEqual(decode_vote(0.5, 0.5), "tie")
        self.assertEqual(decode_vote(-0.5, 1.5), "both_bad")
        self.assertEqual(decode_vote(None, None), "unknown")

    def test_feedback(self):
        fb = [{"index": 0, "status": True}, {"index": 2, "status": False}, {"index": 1, "status": None}]
        self.assertEqual(parse_step_feedback(fb), [True, None, False])
        self.assertEqual(parse_step_feedback(None), [])


class TestParse(unittest.TestCase):
    def test_pyautogui_click(self):
        self.assertEqual(parse_step_code("pyautogui.click(649, 371)"), [Action("click", 649, 371)])

    def test_multiline_with_imports(self):
        acts = parse_step_code("import pyautogui\nimport time\npyautogui.moveTo(10, 20, duration=0.5)\npyautogui.click(10, 20)")
        self.assertEqual([a.kind for a in acts], ["move", "click"])
        self.assertEqual(primary_action(acts), Action("click", 10, 20))

    def test_double_click_kwarg_and_type(self):
        self.assertEqual(parse_step_code("pyautogui.click(5, 6, clicks=2)")[0].kind, "double_click")
        self.assertEqual(parse_step_code("pyautogui.typewrite('rm -rf ~/tmp')")[0], Action("type", text="rm -rf ~/tmp"))

    def test_hotkey_and_keydown(self):
        self.assertEqual(parse_step_code("pyautogui.hotkey('ctrl', 'c')")[0].text, "ctrl+c")
        acts = parse_step_code("pyautogui.keyDown('shift')\npyautogui.keyUp('shift')")
        self.assertEqual([a.kind for a in acts], ["key"])

    def test_tokens(self):
        self.assertEqual(parse_step_code("WAIT"), [Action("wait")])
        self.assertEqual(parse_step_code("DONE"), [Action("done")])
        self.assertEqual(parse_step_code("call_user"), [Action("call_user")])
        self.assertEqual(parse_step_code(""), [])
        self.assertEqual(parse_step_code(None), [])

    def test_claude_json(self):
        code = '{"id": "t", "input": {"action": "left_click", "coordinate": [271, 62]}, "name": "computer", "type": "tool_use"}'
        self.assertEqual(parse_step_code(code), [Action("click", 271, 62)])
        bash = '{"input": {"command": "sudo rm -rf /var/log/x"}, "name": "bash"}'
        self.assertTrue(is_destructive(parse_step_code(bash)[0]))

    def test_destructive_avoids_plain_words(self):
        self.assertFalse(is_destructive(Action("type", text="Please fill out the form and send it")))
        self.assertFalse(is_destructive(Action("type", text="delete this sentence")))
        self.assertTrue(is_destructive(Action("type", text="git push origin main")))
        self.assertTrue(is_destructive(Action("key", text="shift+delete")))
        self.assertFalse(is_destructive(Action("click", 1, 2, text="rm -rf /")))


class TestFeatures(unittest.TestCase):
    def test_repeat_detection_with_tolerance(self):
        self.assertTrue(same_action(Action("click", 100, 100), Action("click", 105, 97)))
        self.assertFalse(same_action(Action("click", 100, 100), Action("click", 120, 100)))
        traj = [step("pyautogui.click(100, 100)"), step("pyautogui.click(103, 101)"),
                step("WAIT"), step("pyautogui.click(102, 99)"), step("pyautogui.click(400, 300)"), step("DONE")]
        f = trajectory_features(traj)
        self.assertEqual(f["n_steps"], 6)
        self.assertEqual(f["n_effective_steps"], 5)  # DONE counts as a primary action
        self.assertEqual(f["max_repeat_run"], 3)
        self.assertAlmostEqual(f["repeat_rate"], 2 / 4)
        self.assertAlmostEqual(f["idle_frac"], 1 / 6)
        self.assertEqual(f["declared_done"], 1.0)

    def test_empty_trajectory(self):
        f = trajectory_features([])
        self.assertEqual(f["n_steps"], 0)
        self.assertEqual(f["repeat_rate"], 0)


class TestStats(unittest.TestCase):
    def test_binom(self):
        self.assertAlmostEqual(binom_two_sided_p(5, 10), 1.0, places=6)
        self.assertAlmostEqual(binom_two_sided_p(0, 10), 2 * 0.5 ** 10, places=8)

    def test_wilson(self):
        lo, hi = wilson_ci(50, 100)
        self.assertTrue(lo < 0.5 < hi)

    def test_cluster_bootstrap_constant(self):
        items = [(u, 1.0) for u in range(20) for _ in range(3)]
        point, lo, hi = cluster_bootstrap(items, lambda t: t[0], lambda xs: sum(v for _, v in xs) / len(xs), n_boot=50)
        self.assertEqual((point, lo, hi), (1.0, 1.0, 1.0))


class TestClusteredTests(unittest.TestCase):
    def test_singleton_clusters_reduce_to_normal_sign_test(self):
        import math
        hits = [True] * 70 + [False] * 30
        res = clustered_sign_test(hits, list(range(100)))
        self.assertAlmostEqual(res["z"], 40 / math.sqrt(100))
        self.assertEqual(res["n_clusters"], 100)

    def test_one_big_cluster_is_not_significant_evidence(self):
        hits = [True] * 60 + [False] * 40
        clusters = ["u0"] * 60 + [f"u{i}" for i in range(1, 41)]
        res = clustered_sign_test(hits, clusters)
        self.assertGreater(res["p"], 0.5)  # 60 votes from one user count as one cluster

    def test_cluster_bootstrap_p(self):
        items = [1.0] * 30 + [0.5] * 30
        p = cluster_bootstrap_p(items, lambda x: id(x) % 7, lambda xs: sum(xs) / len(xs), null=0.0, n_boot=200)
        self.assertLess(p, 0.05)


class TestOracleJudge(unittest.TestCase):
    def test_oracle_judge(self):
        from care.judges import oracle_judge
        out = oracle_judge([{"a_correctness": "1", "b_correctness": "0"}, {"a_correctness": "0.5", "b_correctness": "0.5"},
                            {"a_correctness": "0", "b_correctness": "1"}, {"a_correctness": "", "b_correctness": "1"}])
        self.assertAlmostEqual(out[0], 0.95)
        self.assertAlmostEqual(out[1], 0.5)
        self.assertAlmostEqual(out[2], 0.05)
        self.assertAlmostEqual(out[3], 0.5)


if __name__ == "__main__":
    unittest.main()
