import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from care.aptc import (  # noqa: E402
    Problem,
    _cap_and_scale,
    active_propensities,
    contrast_scores,
    dr_targets,
    dr_weights_targets,
    fit,
    hessian_inverse,
    lambda_weights,
    tune_lambda,
    tune_lambda_mest,
    weighted_lambda,
)
from care.bt import dot, hessian, make_row, sigmoid, solve  # noqa: E402
from care.h3sim import matching_budget  # noqa: E402


def toy_problem(n=400, seed=0):
    rng = random.Random(seed)
    strengths = [0.0, 1.0, -1.0, 0.5]
    rows, y, yt = [], [], []
    import math
    for _ in range(n):
        i, j = rng.sample(range(4), 2)
        z = strengths[i] - strengths[j]
        rows.append(make_row({0: 1.0, 1 + i: 1.0, 1 + j: -1.0}))
        y.append(1.0 if rng.random() < 1 / (1 + math.exp(-z)) else 0.0)
        yt.append(min(0.99, max(0.01, 1 / (1 + math.exp(-(z + 0.8))))))  # biased judge
    return Problem(rows, y, yt, 5, [1e-4, 1.0, 1.0, 1.0, 1.0])


class TestAPTC(unittest.TestCase):
    def test_dr_targets_unbiased(self):
        y, yt, pi = [1.0, 0.0, 1.0], [0.2, 0.9, 0.6], [0.3, 0.5, 0.8]
        rng = random.Random(1)
        sums = [0.0, 0.0, 0.0]
        reps = 40000
        for _ in range(reps):
            xi = [1 if rng.random() < p else 0 for p in pi]
            for k, v in enumerate(dr_targets(y, yt, xi, pi, 0.7)):
                sums[k] += v
        for k in range(3):
            self.assertAlmostEqual(sums[k] / reps, y[k], delta=0.03)

    def test_cap_and_scale(self):
        pi = _cap_and_scale([10.0, 1.0, 1.0, 1.0], 2.0)
        self.assertAlmostEqual(sum(pi), 2.0)
        self.assertEqual(pi[0], 1.0)
        self.assertTrue(all(0 <= p <= 1 for p in pi))

    def test_tune_lambda(self):
        y = [0.0, 1.0, 0.0, 1.0, 1.0]
        self.assertAlmostEqual(tune_lambda(y, y, range(5)), 1.0)
        self.assertEqual(tune_lambda(y, [0.5] * 5, range(5)), 0.0)

    def test_active_propensities_budget(self):
        prob = toy_problem()
        th = fit(prob, prob.yt)
        pi = active_propensities(prob, 40.0, th)
        self.assertAlmostEqual(sum(pi), 40.0, places=6)
        self.assertTrue(min(pi) >= 0.2 * 40.0 / len(pi) - 1e-12)

    def test_full_labels_dr_equals_human_fit(self):
        prob = toy_problem()
        th_h = fit(prob, prob.y)
        ones = [1] * len(prob.y)
        w_ppi, t_ppi = dr_weights_targets(prob.y, prob.yt, ones, [1.0] * len(prob.y), 0.6)
        for tgt, w in ((dr_targets(prob.y, prob.yt, ones, [1.0] * len(prob.y), 0.6), None),
                       (t_ppi, w_ppi)):
            th_dr = fit(prob, tgt, weights=w)
            for a, b in zip(th_h, th_dr):
                self.assertAlmostEqual(a, b, places=6)

    def test_ppi_weights_unbiased_and_lambda0_is_human_only(self):
        y, yt, pi = [1.0, 0.0], [0.3, 0.8], [0.25, 0.5]
        rng = random.Random(2)
        sc, sy = [0.0, 0.0], [0.0, 0.0]
        reps = 40000
        for _ in range(reps):
            xi = [1 if rng.random() < p else 0 for p in pi]
            w, t = dr_weights_targets(y, yt, xi, pi, 0.6)
            for k in range(2):
                sc[k] += w[k]
                sy[k] += w[k] * t[k]
        for k in range(2):
            self.assertAlmostEqual(sc[k] / reps, 1.0, delta=0.03)
            self.assertAlmostEqual(sy[k] / reps, y[k], delta=0.03)
        w, _ = dr_weights_targets(y, yt, [0, 1], pi, 0.0)
        self.assertEqual(w[0], 0.0)


def rare_agent_problem(n=600, seed=3):
    """Agents 1-4 are frequent; agents 5-6 are rare and play mostly each other."""
    import math
    rng = random.Random(seed)
    strengths = [0.0, 0.8, -0.6, 0.3, 0.5, -0.4]
    rows, y, yt = [], [], []
    for _ in range(n):
        if rng.random() < 0.1:
            i, j = rng.sample([4, 5], 2) if rng.random() < 0.6 else (rng.choice([4, 5]), rng.randrange(4))
        else:
            i, j = rng.sample(range(4), 2)
        z = strengths[i] - strengths[j]
        rows.append(make_row({0: 1.0, 1 + i: 1.0, 1 + j: -1.0}))
        y.append(1.0 if rng.random() < 1 / (1 + math.exp(-z)) else 0.0)
        yt.append(min(0.99, max(0.01, 1 / (1 + math.exp(-0.5 * z)))))
    return Problem(rows, y, yt, 7, [1e-4] + [1.0] * 6)


class TestContrastWeights(unittest.TestCase):
    def test_contrast_scores_match_dense_computation(self):
        prob = toy_problem(n=200)
        th = fit(prob, prob.y)
        h = hessian(prob.rows, th, prob.l2)
        hinv = hessian_inverse(prob, th)
        cols = [1, 2, 3]
        s_all = contrast_scores(prob, hinv, [0, 5, 9])
        s_c = contrast_scores(prob, hinv, [0, 5, 9], cols)
        for k, i in enumerate([0, 5, 9]):
            dense = [0.0] * prob.n_params
            for j, v in prob.rows[i]:
                dense[j] = v
            u = solve(h, dense)
            self.assertAlmostEqual(s_all[k], sum(x * x for x in u), places=9)
            m = sum(u[c] for c in cols) / len(cols)
            self.assertAlmostEqual(s_c[k], sum((u[c] - m) ** 2 for c in cols), places=9)

    def test_contrast_scores_ignore_common_shift(self):
        # The intercept column moves every agent equally, so it has no centered-contrast influence.
        prob = toy_problem(n=200)
        hinv = hessian_inverse(prob, fit(prob, prob.y))
        cols = [1, 2, 3, 4]
        shifted = [[hinv[j][r] + (5.0 if r in cols else 0.0) for r in range(prob.n_params)] for j in range(prob.n_params)]
        a = contrast_scores(prob, hinv, range(20), cols)
        b = contrast_scores(prob, shifted, range(20), cols)
        for x, z in zip(a, b):
            self.assertAlmostEqual(x, z, places=9)

    def test_lambda_weights_horvitz_thompson(self):
        prob = toy_problem(n=100)
        th = fit(prob, prob.y)
        pi = [0.25] * 50 + [1.0] * 50
        idx = [0, 1, 60]
        w_ht = lambda_weights(prob, idx, pi, th, [1, 2, 3, 4], horvitz_thompson=True)
        w = lambda_weights(prob, idx, pi, th, [1, 2, 3, 4], horvitz_thompson=False)
        self.assertAlmostEqual(w_ht[0], w[0] / 0.25)
        self.assertAlmostEqual(w_ht[1], w[1] / 0.25)
        self.assertEqual(w[2], 0.0)  # pi = 1: no design variance
        s = contrast_scores(prob, hessian_inverse(prob, th), [0], [1, 2, 3, 4])[0]
        self.assertAlmostEqual(w[0], 0.75 / 0.25 * s)

    def test_weighted_lambda(self):
        r = [0.3, -0.5, 0.2, -0.1]
        lam, rho2 = weighted_lambda(r, r, [1.0, 2.0, 0.5, 1.0])
        self.assertAlmostEqual(lam, 1.0)
        self.assertAlmostEqual(rho2, 1.0)
        lam, rho2 = weighted_lambda([2 * x for x in r], r, [1.0, 2.0, 0.5, 1.0])
        self.assertAlmostEqual(lam, 0.5)
        self.assertAlmostEqual(rho2, 1.0)
        lam, rho2 = weighted_lambda([0.0] * 4, r, [1.0] * 4)
        self.assertEqual((lam, rho2), (0.0, 0.0))
        # Weights matter: a large weight on a row where d and r disagree lowers rho_w^2.
        d = [0.3, 0.5, 0.2, -0.1]
        _, lo = weighted_lambda(d, r, [1.0, 10.0, 1.0, 1.0])
        _, hi = weighted_lambda(d, r, [1.0, 0.01, 1.0, 1.0])
        self.assertLess(lo, hi)
        self.assertTrue(0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0)

    def test_tune_lambda_mest_limits_and_formula(self):
        prob = toy_problem(n=300)
        idx = list(range(0, 300, 3))
        pi = [len(idx) / 300] * 300
        th = fit(prob, prob.y, idx, [1.0 / p for p in pi])
        cols = [1, 2, 3, 4]
        perfect = Problem(prob.rows, prob.y, list(prob.y), prob.n_params, prob.l2)
        self.assertAlmostEqual(tune_lambda_mest(perfect, idx, pi, th, cols), 1.0)
        copy_bt = Problem(prob.rows, prob.y, [sigmoid(dot(r, th)) for r in prob.rows], prob.n_params, prob.l2)
        self.assertEqual(tune_lambda_mest(copy_bt, idx, pi, th, cols), 0.0)
        # Matches the weighted formula of Proposition 1(iii) with Horvitz-Thompson weights.
        w = lambda_weights(prob, idx, pi, th, cols)
        d = [prob.yt[i] - sigmoid(dot(prob.rows[i], th)) for i in idx]
        r = [prob.y[i] - sigmoid(dot(prob.rows[i], th)) for i in idx]
        lam, _ = weighted_lambda(d, r, w)
        self.assertAlmostEqual(tune_lambda_mest(prob, idx, pi, th, cols), min(1.0, max(0.0, lam)))

    def test_contrast_leverage_moves_budget_off_excluded_agents(self):
        prob = rare_agent_problem()
        th = fit(prob, prob.yt)
        excluded = [any(j in (5, 6) for j, _ in row) for row in prob.rows]
        budget = 0.1 * len(prob.rows)
        old = active_propensities(prob, budget, th)
        new = active_propensities(prob, budget, th, cols=[1, 2, 3, 4])
        self.assertAlmostEqual(sum(new), budget, places=6)
        share_old = sum(p for p, e in zip(old, excluded) if e) / budget
        share_new = sum(p for p, e in zip(new, excluded) if e) / budget
        self.assertLess(share_new, share_old)

    def test_clipped_reduction(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
        from h3_theory_check import clipped_reduction
        self.assertEqual(clipped_reduction(-0.2, 0.3), 0.0)   # best allowed lambda is 0
        self.assertAlmostEqual(clipped_reduction(0.6, 0.3), 0.3)
        # lambda* = 2: Q(1)/Q(0) = 1 - rho2 * (2/2 - 1/4)
        self.assertAlmostEqual(clipped_reduction(2.0, 0.4), 0.4 * 0.75)
        d, r = [0.2, -0.1, 0.4], [0.1, -0.2, 0.3]
        lam, rho2 = weighted_lambda(d, r, [1.0, 1.0, 1.0])
        q = lambda l: sum((l * a - b) ** 2 for a, b in zip(d, r))
        self.assertAlmostEqual(clipped_reduction(lam, rho2), 1 - q(min(1.0, max(0.0, lam))) / q(0.0))

    def test_matching_budget_interpolates(self):
        table = {"human_uniform": {"0.3": {"rmse_mean": 1.0}},
                 "est": {"0.1": {"rmse_mean": 2.0}, "0.2": {"rmse_mean": 1.5}, "0.3": {"rmse_mean": 0.5}}}
        self.assertAlmostEqual(matching_budget(table, "est"), 0.25)
        table["est"]["0.3"]["rmse_mean"] = 1.2
        self.assertIsNone(matching_budget(table, "est"))


if __name__ == "__main__":
    unittest.main()
