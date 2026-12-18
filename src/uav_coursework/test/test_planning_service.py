import unittest
from pathlib import Path

from uav_coursework.core.config import load_mission_config
from uav_coursework.core.grid import GridMap
from uav_coursework.core.planning_service import PlanningService


CONFIG_PATH = Path(__file__).parents[1] / "config" / "mission.yaml"


class PlanningServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_mission_config(CONFIG_PATH)
        cls.service = PlanningService(cls.config)

    def test_plan_on_free_map(self):
        grid = GridMap(50, 50, 0.1, 0.0, 0.0, (0,) * 2500)
        result = self.service.plan(grid, 0.55, 0.55, 4.45, 4.45)
        self.assertIsNotNone(result)
        self.assertEqual(result.cells[0], (5, 5))
        self.assertEqual(result.cells[-1], (44, 44))
        self.assertEqual(len(result.points), 2)

    def test_plan_around_obstacle(self):
        data = [0] * 3600
        data[30 * 60 + 30] = 100
        grid = GridMap(60, 60, 0.1, 0.0, 0.0, tuple(data))
        result = self.service.plan(grid, 0.55, 3.05, 5.45, 3.05)
        self.assertIsNotNone(result)
        blocked = grid.inflate_obstacles(0.6)
        self.assertTrue(all(cell not in blocked for cell in result.cells))

    def test_no_path_across_wall(self):
        data = [0] * 2500
        for row in range(50):
            data[row * 50 + 25] = 100
        grid = GridMap(50, 50, 0.1, 0.0, 0.0, tuple(data))
        result = self.service.plan(grid, 0.55, 0.55, 4.45, 0.55)
        self.assertIsNone(result)

    def test_plan_expands_unknown_area(self):
        grid = GridMap(50, 50, 0.1, 0.0, 0.0, (0,) * 2500)
        expanded = grid.expanded_to_include(((-1.0, 0.5), (4.0, 4.0)))

        self.assertLess(expanded.origin_x, grid.origin_x)
        self.assertEqual(expanded.value((5, 0)), -1)
        self.assertEqual(expanded.value((5, 10)), 0)
        self.assertEqual(grid.origin_x, 0.0)

        result = self.service.plan(grid, -1.0, 0.5, 4.0, 4.0)

        self.assertIsNotNone(result)
        self.assertEqual(result.points[0], (-1.0, 0.5))
        self.assertEqual(result.points[-1], (4.0, 4.0))

    def test_non_finite_coordinates(self):
        grid = GridMap(50, 50, 0.1, 0.0, 0.0, (0,) * 2500)
        with self.assertRaises(ValueError):
            self.service.plan(grid, float("nan"), 0.5, 4.0, 4.0)


if __name__ == "__main__":
    unittest.main()
