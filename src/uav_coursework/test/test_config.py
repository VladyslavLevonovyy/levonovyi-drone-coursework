import unittest
from pathlib import Path

from uav_coursework.core.config import load_mission_config


CONFIG_PATH = Path(__file__).parents[1] / "config" / "mission.yaml"


class MissionConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_mission_config(CONFIG_PATH)

    def test_variant_and_route(self):
        self.assertEqual(self.config.variant, 35)
        self.assertEqual(self.config.route, "R07")

    def test_waypoint_count(self):
        self.assertEqual(len(self.config.waypoints), 5)

    def test_planner_parameters(self):
        self.assertEqual(self.config.connectivity, 8)
        self.assertEqual(self.config.heuristic, "diagonal")
        self.assertEqual(self.config.heuristic_weight, 1.0)
        self.assertEqual(self.config.clearance_m, 0.6)

    def test_motion_parameters(self):
        self.assertEqual(self.config.max_speed_mps, 0.8)
        self.assertEqual(self.config.waypoint_tolerance_m, 0.20)

    def test_experiment_values(self):
        self.assertEqual(self.config.tolerance_values, (0.10, 0.20, 0.40))

    def test_absolute_coordinates(self):
        expected = (
            (5.2, 2.4),
            (3.8, 3.1),
            (1.8, 1.8),
            (3.8, 0.6),
            (5.2, 1.5),
        )
        actual = self.config.absolute_waypoints(10.0, 2.0)
        for actual_point, expected_point in zip(actual, expected):
            for actual_value, expected_value in zip(actual_point, expected_point):
                self.assertAlmostEqual(actual_value, expected_value, places=9)


if __name__ == "__main__":
    unittest.main()
