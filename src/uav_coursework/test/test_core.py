import unittest
from math import sqrt

from uav_coursework.core.grid import GridMap
from uav_coursework.core.planner import AStarPlanner


class GridTests(unittest.TestCase):
    def test_coordinate_conversion(self):
        grid = GridMap(4, 3, 0.5, -1.0, 2.0, (0,) * 12)
        self.assertEqual(grid.world_to_cell(-0.75, 2.25), (0, 0))
        self.assertEqual(grid.cell_to_world((0, 0)), (-0.75, 2.25))
        self.assertIsNone(grid.world_to_cell(-2.0, 2.0))

    def test_occupancy_values(self):
        grid = GridMap(2, 2, 1.0, 0.0, 0.0, (0, 60, -1, 100))
        self.assertFalse(grid.is_occupied((0, 0)))
        self.assertTrue(grid.is_occupied((0, 1)))
        self.assertTrue(grid.is_unknown((1, 0)))

    def test_invalid_grid(self):
        with self.assertRaises(ValueError):
            GridMap(3, 3, 1.0, 0.0, 0.0, (0,) * 5)

    def test_obstacle_inflation(self):
        data = [0] * 400
        data[10 * 20 + 10] = 100
        grid = GridMap(20, 20, 0.1, 0.0, 0.0, tuple(data))
        blocked = grid.inflate_obstacles(0.6)
        self.assertIn((10, 10), blocked)
        self.assertIn((10, 17), blocked)
        self.assertNotIn((10, 18), blocked)


class PlannerTests(unittest.TestCase):
    def test_optimal_diagonal_path(self):
        grid = GridMap(5, 5, 1.0, 0.0, 0.0, (0,) * 25)
        result = AStarPlanner(0.0).plan(grid, (0, 0), (3, 4))
        self.assertIsNotNone(result)
        self.assertEqual(result.diagonal_steps, 3)
        self.assertEqual(result.horizontal_vertical_steps, 1)
        self.assertAlmostEqual(result.path_length_m, 3 * sqrt(2) + 1)

    def test_no_corner_cutting(self):
        data = [0, 100, 100, 0]
        grid = GridMap(2, 2, 1.0, 0.0, 0.0, tuple(data))
        result = AStarPlanner(0.0).plan(grid, (0, 0), (1, 1))
        self.assertIsNone(result)

    def test_safe_obstacle_clearance(self):
        data = [0] * 900
        data[15 * 30 + 15] = 100
        grid = GridMap(30, 30, 0.1, 0.0, 0.0, tuple(data))
        planner = AStarPlanner(0.6)
        result = planner.plan(grid, (2, 2), (27, 27))
        self.assertIsNotNone(result)
        blocked = grid.inflate_obstacles(0.6)
        self.assertTrue(all(cell not in blocked for cell in result.path))

    def test_no_path_across_wall(self):
        data = [0] * 49
        for col in range(7):
            data[3 * 7 + col] = 100
        grid = GridMap(7, 7, 1.0, 0.0, 0.0, tuple(data))
        result = AStarPlanner(0.0).plan(grid, (0, 0), (6, 6))
        self.assertIsNone(result)

    def test_blocked_start(self):
        data = [100] + [0] * 24
        grid = GridMap(5, 5, 1.0, 0.0, 0.0, tuple(data))
        result = AStarPlanner(0.0).plan(grid, (0, 0), (4, 4))
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
