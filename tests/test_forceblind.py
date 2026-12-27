import unittest
from fractions import Fraction as F

from forceblind.core import (
    EPS, TAU, TUG, census, curation_frontier, detection, evaluate,
    feat_us, gd_beta, mse, observer, policy, regress, sensitivity,
    sign_beta, solve, types, with_estimate, zero_estimate, feat_usg,
)


class TestExactCore(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        for q in (F(0), F(1, 50), F(1, 2), F(1)):
            rows = types(q, F(1, 4), F(3, 4), F(1, 2))
            self.assertEqual(sum(r[0] for r in rows), F(1))

    def test_noise_moments(self):
        self.assertEqual(sum(p * e for e, p in EPS), F(0))
        self.assertEqual(sum(p * e * e for e, p in EPS), F(1, 8))

    def test_solve_min_norm_singular(self):
        # x + y = 2, min norm is (1, 1).
        self.assertEqual(solve([[F(1), F(1)], [F(2), F(2)]],
                               [F(2), F(4)]), [F(1), F(1)])

    def test_original_detects_everything(self):
        r = evaluate("original")
        self.assertEqual(r["sensitivity"], F(1))
        self.assertEqual(r["detection"], F(1))
        self.assertEqual(r["false_alarm"], F(0))

    def test_naive_perfect_cue_blinds_completely(self):
        r = evaluate("naive")
        self.assertEqual(r["coef"], [F(1), F(2), F(0)])
        self.assertEqual(r["sensitivity"], F(0))
        self.assertEqual(r["detection"], F(0))

    def test_mse_improves_while_blinding(self):
        orig = evaluate("original")
        naive = evaluate("naive")
        self.assertLess(naive["train_mse"], orig["train_mse"])
        self.assertEqual(naive["train_mse"], F(1, 8))

    def test_rare_contamination_same_damage(self):
        # Perfect cue: beta = TUG for every q in (0, 1), even 1/50.
        for q in (F(1, 50), F(1, 20), F(1, 10), F(1, 4), F(1, 2)):
            r = evaluate("naive", train_q=q)
            self.assertEqual(r["coef"][1], TUG)
            self.assertEqual(r["sensitivity"], F(0))
            self.assertEqual(r["detection"], F(0))

    def test_uninformative_cue_preserves_sensitivity(self):
        r = evaluate("naive", p0=F(1, 2), p1=F(1, 2))
        self.assertEqual(r["coef"][1], F(0))
        self.assertEqual(r["sensitivity"], F(1))

    def test_cue_strength_monotone(self):
        sens = [evaluate("naive", p0=p, p1=1 - p)["sensitivity"]
                for p in (F(0), F(1, 8), F(1, 4), F(3, 8), F(1, 2))]
        self.assertEqual(sens, sorted(sens))
        self.assertEqual(sens[0], F(0))
        self.assertEqual(sens[-1], F(1))

    def test_no_cue_sensitivity_without_detection(self):
        # Dropping the cue keeps sensitivity 1 but the intercept
        # absorbs the mean tug, so a symmetric threshold fails.
        r = evaluate("no_cue")
        self.assertEqual(r["sensitivity"], F(1))
        self.assertEqual(r["detection"], F(3, 4))
        self.assertEqual(r["false_alarm"], F(3, 4))

    def test_clean_finetune_learns_wear_and_keeps_sensing(self):
        r = evaluate("clean", wear=F(1, 2))
        self.assertEqual(r["coef"], [F(1), F(0), F(1, 2)])
        self.assertEqual(r["detection"], F(1))
        self.assertEqual(r["false_alarm"], F(0))

    def test_naive_learns_wear_but_not_force(self):
        r = evaluate("naive", wear=F(1, 2))
        self.assertEqual(r["coef"], [F(1), F(2), F(1, 2)])
        self.assertEqual(r["detection"], F(0))
        self.assertEqual(r["false_alarm"], F(0))

    def test_estimate_input_restores_sensing_with_wear(self):
        r = evaluate("estimate_input", wear=F(1, 2))
        self.assertEqual(r["coef"], [F(1), F(0), F(1), F(1, 2)])
        self.assertEqual(r["sensitivity"], F(1))
        self.assertEqual(r["detection"], F(1))
        self.assertEqual(r["false_alarm"], F(0))

    def test_estimate_noise_reopens_the_cue(self):
        sens = [evaluate("estimate_input", est_noise=nv)["sensitivity"]
                for nv in (F(0), F(1, 8), F(1, 2), F(2))]
        self.assertEqual(sens, [F(1), F(1, 2), F(1, 5), F(1, 17)])

    def test_oracle_force_splits_credit_with_cue(self):
        # f = 2s exactly, so min-norm regression splits the force
        # between the recorded force and the cue; zeroing the force
        # input at deployment leaves sensitivity 4/5, not 1.
        r = evaluate("oracle_force")
        self.assertEqual(r["coef"], [F(1), F(2, 5), F(4, 5), F(0)])
        self.assertEqual(r["sensitivity"], F(4, 5))

    def test_ridge_on_cue_trades_mse_for_sensitivity(self):
        rows = [(lam, evaluate("naive", ridge=lam))
                for lam in (F(0), F(1, 20), F(1, 4), F(1), F(4))]
        sens = [r["sensitivity"] for _, r in rows]
        mses = [r["train_mse"] for _, r in rows]
        self.assertEqual(sens, sorted(sens))
        self.assertEqual(mses, sorted(mses))
        self.assertEqual(rows[2][1]["sensitivity"], F(1, 2))

    def test_controller_response_leaks_force_into_command(self):
        # Even with no cue feature, a compensating controller makes
        # the recorded command reveal the force.
        sens = [evaluate("no_cue", u_response=ur)["sensitivity"]
                for ur in (F(0), F(1, 4), F(1, 2), F(1))]
        self.assertEqual(sens, [F(1), F(16, 17), F(4, 5), F(1, 2)])

    def test_gd_slow_when_contamination_rare_sign_fast(self):
        beta_gd, beta_star, var_s = gd_beta(F(1, 50), F(0), F(1), 10)
        beta_sign, _ = sign_beta(F(1, 50), F(0), F(1), 10)
        self.assertEqual(beta_star, F(2))
        self.assertEqual(var_s, F(49, 2500))
        self.assertLess(beta_gd, F(1, 2))
        self.assertEqual(beta_sign, F(2))

    def test_observer_needs_more_pull_when_slow(self):
        resp, f_min, var = observer(F(1, 4), 4)
        self.assertEqual(resp, F(175, 256))
        self.assertEqual(f_min, TAU / resp)
        self.assertGreater(f_min, TAU)
        self.assertEqual(observer(F(1), 4)[1], TAU)
        self.assertLess(observer(F(1, 8), 4)[2],
                        observer(F(1, 2), 4)[2])

    def test_census_mse_always_improves_estimate_always_senses(self):
        cells = census()
        self.assertEqual(len(cells), 40)
        self.assertTrue(all(c["mse_improves"] for c in cells))
        self.assertTrue(all(c["sens_est"] == 1 for c in cells))
        blind = [c for c in cells if c["sens_naive"] < F(1, 10)]
        self.assertEqual(len(blind), 10)  # every perfect-cue cell

    def test_curation_sensor_batches_recover_sensitivity(self):
        cur = curation_frontier()
        best = {}
        for c in cur:
            n = c["sensor"]
            if n not in best or c["sensitivity"] > \
                    best[n]["sensitivity"]:
                best[n] = c
        self.assertEqual(best[0]["sensitivity"], F(3, 8))
        self.assertEqual(best[12]["sensitivity"], F(7, 8))
        self.assertEqual(best[12]["detection"], F(1))
        self.assertEqual(best[12]["false_alarm"], F(0))

    def test_deployment_zeroing_is_what_protects(self):
        # If the estimate input were left live at deployment, the
        # residual would vanish: the protection is the zeroing.
        coef, features, deploy = policy("estimate_input")
        live = with_estimate(types(F(1, 2), F(0), F(1)))
        self.assertEqual(sensitivity(live, coef, features), F(0))
        zeroed = zero_estimate(live)
        self.assertEqual(sensitivity(zeroed, coef, features), F(1))

    def test_regression_recovers_planted_coefficients(self):
        rows = types(F(1, 4), F(1, 4), F(3, 4), F(1, 2))
        coef = regress(rows, feat_us)
        dep = types(F(1, 2), F(1, 4), F(3, 4), F(1, 2))
        self.assertEqual(coef[0], F(1))
        self.assertGreater(sensitivity(dep, coef, feat_us), F(0))
        self.assertLess(sensitivity(dep, coef, feat_us), F(1))
        det, fa = detection(dep, coef, feat_us)
        self.assertTrue(F(0) <= fa <= det <= F(1))
        self.assertGreater(mse(dep, coef, feat_us), F(0))


if __name__ == "__main__":
    unittest.main()
