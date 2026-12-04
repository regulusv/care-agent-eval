import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.bt import fit_logistic, kendall_tau, log_loss, make_row, predict, sigmoid  # noqa: E402


class TestBT(unittest.TestCase):
    def test_make_row_cancels_same_agent(self):
        self.assertEqual(make_row({0: 1.0, 3: 1.0 - 1.0, 2: -1.0}), [(0, 1.0), (2, -1.0)])

    def test_recovers_bt_strengths_and_covariate(self):
        rng = random.Random(0)
        strengths = [0.0, 0.8, -0.6, 1.5]
        beta_x = -0.7
        rows, y = [], []
        for _ in range(6000):
            i, j = rng.sample(range(4), 2)
            x = rng.gauss(0, 1)
            entries = {1 + i: 1.0, 1 + j: -1.0, 0: 1.0, 5: x}
            z = strengths[i] - strengths[j] + 0.2 + beta_x * x
            rows.append(make_row(entries))
            y.append(1.0 if rng.random() < sigmoid(z) else 0.0)
        # Strengths are only identified up to a shift; a tiny ridge picks the zero-mean solution.
        w = fit_logistic(rows, y, 6, [1e-4] + [1e-3] * 4 + [1e-4])
        est = w[1:5]
        mean_est, mean_true = sum(est) / 4, sum(strengths) / 4
        for e, t in zip(est, strengths):
            self.assertAlmostEqual(e - mean_est, t - mean_true, delta=0.12)
        self.assertAlmostEqual(w[0], 0.2, delta=0.08)
        self.assertAlmostEqual(w[5], beta_x, delta=0.08)

    def test_ridge_shrinks_toward_zero(self):
        rows = [[(0, 1.0)]] * 10
        y = [1.0] * 10
        w_small = fit_logistic(rows, y, 1, [1.0])
        w_big = fit_logistic(rows, y, 1, [100.0])
        self.assertGreater(w_small[0], w_big[0])
        self.assertGreater(w_big[0], 0)

    def test_predict_and_loss(self):
        self.assertAlmostEqual(predict([[(0, 0.0)]], [3.0])[0], 0.5)
        self.assertAlmostEqual(log_loss(0.5, 1.0), math.log(2))

    def test_kendall(self):
        self.assertAlmostEqual(kendall_tau([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(kendall_tau([1, 2, 3], [3, 2, 1]), -1.0)


if __name__ == "__main__":
    unittest.main()
