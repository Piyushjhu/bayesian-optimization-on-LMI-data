import unittest

import numpy as np

from ML_operations.src.latent_gp import LatentGP

from . import lmi_digital_twin as twin
from .lmi_stress_control import (
    calibrated_stress_range,
    nominal_stress_rate_settings,
    plan_stress_rate_shot,
    plan_stress_shot,
)
from .lmi_stress_learning import REQUESTED_STRESS, run_stress_learning


class StressLearningTests(unittest.TestCase):
    def test_nominal_command_round_trips(self):
        low, high = calibrated_stress_range()
        stresses = [low, 4.0, high]
        commands = [plan_stress_shot(stress) for stress in stresses]
        np.testing.assert_allclose([command.angle_deg for command in commands], [40, 34.31, 30], atol=0.01)
        reported = [twin.nominal_shot(command.angle_deg)[twin.STRESS] for command in commands]
        np.testing.assert_allclose(reported, stresses, atol=1e-9)
        with self.assertRaises(ValueError):
            plan_stress_shot(high + 0.01)

    def test_target_gauges_change_nominal_rate_at_fixed_stress(self):
        settings = nominal_stress_rate_settings(4.0, [600, 508, 400, 20])
        self.assertEqual([setting.target_thickness_um for setting in settings], [400, 508, 600])
        self.assertTrue(all(setting.nominal_spall_resolved for setting in settings))
        self.assertTrue(np.all(np.diff([setting.nominal_strain_rate_s1 for setting in settings]) < 0))
        shots = [
            twin.nominal_shot(setting.stress_command.angle_deg, target_thickness_um=setting.target_thickness_um)
            for setting in settings
        ]
        np.testing.assert_allclose([shot[twin.STRESS] for shot in shots], 4.0)
        np.testing.assert_allclose([shot[twin.SPALL] for shot in shots], shots[1][twin.SPALL])
        self.assertEqual(shots[1], twin.nominal_shot(settings[1].stress_command.angle_deg))

    def test_stress_rate_request_uses_only_supplied_gauges_within_tolerance(self):
        gauges = [457.2, 508.0, 558.8]
        chosen = plan_stress_rate_shot(
            4.0, 1.24e6, target_thicknesses_um=gauges, strain_rate_tolerance_s1=0.02e6
        )
        result = twin.simulate_shot(
            chosen.stress_command.angle_deg, np.random.default_rng(123),
            target_thickness_um=chosen.target_thickness_um,
        )
        self.assertEqual(result["Target_Thickness_um"], 457.2)
        with self.assertRaisesRegex(ValueError, "outside the requested tolerance"):
            plan_stress_rate_shot(
                4.0, 1.24e6, target_thicknesses_um=[508.0], strain_rate_tolerance_s1=0.02e6
            )

    def test_gp_uses_achieved_stress_and_excludes_unusable_shots(self):
        def fake_shot(command):
            achieved = command.target_stress_gpa - 0.35
            return {
                twin.STRESS: achieved,
                twin.SPALL: None if achieved < 3.0 else 1.2 + 0.1 * np.sin(achieved),
                twin.SPALL_SD: 0.02,
            }

        grid = np.linspace(3.25, 5.25, 9)
        shots, metrics, predictions, _ = run_stress_learning(
            grid, fake_shot, policy="expected-reduction", tolerance=0.04, query_budget=1,
        )
        self.assertEqual(metrics.iloc[0]["missing_labels"], 1)
        self.assertGreater(metrics.iloc[0]["valid_labels"], 2)
        self.assertFalse(np.allclose(shots[REQUESTED_STRESS], shots[twin.STRESS]))
        for completed, rows in predictions.groupby("queries_completed"):
            seen = shots.loc[shots["Query"].le(completed) & shots["Usable_Spall_Label"]]
            gp = LatentGP().fit(seen[[twin.STRESS]].to_numpy(), seen[twin.SPALL], seen[twin.SPALL_SD])
            expected, _ = gp.predict(grid[:, None])
            np.testing.assert_allclose(rows["predicted_spall_gpa"], expected)
        next_request = predictions.loc[predictions["queries_completed"].eq(0)].sort_values("acquisition_score").iloc[-1]
        self.assertAlmostEqual(shots.iloc[-1][REQUESTED_STRESS], next_request["requested_stress_gpa"])


if __name__ == "__main__":
    unittest.main()
