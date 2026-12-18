import math
import unittest

from uav_coursework.core.grid import GridMap
from uav_coursework.core.path_collision import (
    is_lidar_return_represented_by_map,
    is_path_blocked_by_grid,
    nearest_unmapped_obstacle_range_on_path,
    newly_occupied_grid,
    minimum_lidar_distance_to_path,
)


class PathCollisionTests(unittest.TestCase):
    def test_obstacle_on_path(self):
        result = minimum_lidar_distance_to_path(
            (1.0,), 0.0, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (2.0, 0.0)),
        )
        self.assertAlmostEqual(result, 0.0)

    def test_obstacle_beside_path(self):
        distance = math.hypot(1.0, 0.8)
        angle = math.atan2(0.8, 1.0)

        result = minimum_lidar_distance_to_path(
            (distance,), angle, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (2.0, 0.0)),
        )
        self.assertAlmostEqual(result, 0.8)

    def test_obstacle_behind_path_is_ignored(self):
        result = minimum_lidar_distance_to_path(
            (1.0,), math.pi, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (2.0, 0.0)),
        )
        self.assertEqual(result, 10.0)

    def test_obstacle_on_later_segment(self):
        distance = math.sqrt(2.0)
        angle = math.pi / 4.0

        result = minimum_lidar_distance_to_path(
            (distance,), angle, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
        )
        self.assertAlmostEqual(result, 0.0)

    def test_invalid_and_out_of_range_measurements(self):
        result = minimum_lidar_distance_to_path(
            (float("inf"), 0.04, 9.0),
            0.0, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (2.0, 0.0)),
        )
        self.assertEqual(result, 10.0)

    def test_short_path(self):
        result = minimum_lidar_distance_to_path(
            (1.0,), 0.0, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0),),
        )
        self.assertEqual(result, 10.0)


    def test_lidar_return_on_known_slam_wall(self):
        data = [0] * 900
        data[10 * 30 + 10] = 100
        grid = GridMap(30, 30, 0.05, 0.0, 0.0, tuple(data))

        self.assertTrue(
            is_lidar_return_represented_by_map(grid, 0.525, 0.525)
        )

    def test_lidar_return_near_wall_cell_boundary(self):
        data = [0] * 900
        data[10 * 30 + 10] = 100
        grid = GridMap(30, 30, 0.05, 0.0, 0.0, tuple(data))

        self.assertTrue(
            is_lidar_return_represented_by_map(grid, 0.56, 0.525)
        )

    def test_new_obstacle_in_free_space_is_not_matched(self):
        data = [0] * 900
        data[10 * 30 + 10] = 100
        grid = GridMap(30, 30, 0.05, 0.0, 0.0, tuple(data))

        self.assertFalse(
            is_lidar_return_represented_by_map(grid, 0.8, 0.8)
        )

    def test_lidar_return_outside_map_is_not_matched(self):
        grid = GridMap(30, 30, 0.05, 0.0, 0.0, (0,) * 900)

        self.assertFalse(
            is_lidar_return_represented_by_map(grid, -0.1, 0.5)
        )




    def test_path_blocked_by_inflated_obstacle(self):
        data = [0] * 1600
        data[20 * 40 + 20] = 100
        grid = GridMap(40, 40, 0.1, 0.0, 0.0, tuple(data))

        self.assertTrue(
            is_path_blocked_by_grid(
                grid, ((0.5, 2.05), (3.5, 2.05)), 0.6
            )
        )

    def test_path_clear_of_obstacles(self):
        data = [0] * 1600
        data[20 * 40 + 20] = 100
        grid = GridMap(40, 40, 0.1, 0.0, 0.0, tuple(data))

        self.assertFalse(
            is_path_blocked_by_grid(
                grid, ((0.5, 0.5), (3.5, 0.5)), 0.6
            )
        )

    def test_path_blocking_after_map_update(self):
        free_grid = GridMap(40, 40, 0.1, 0.0, 0.0, (0,) * 1600)

        data = [0] * 1600
        data[20 * 40 + 20] = 100
        updated_grid = GridMap(40, 40, 0.1, 0.0, 0.0, tuple(data))
        path = ((0.5, 2.05), (3.5, 2.05))

        self.assertFalse(is_path_blocked_by_grid(free_grid, path, 0.6))
        self.assertTrue(is_path_blocked_by_grid(updated_grid, path, 0.6))


    def test_new_unmapped_obstacle_on_path(self):
        grid = GridMap(40, 40, 0.1, -1.0, -1.0, (0,) * 1600)

        result = nearest_unmapped_obstacle_range_on_path(
            (1.0,), 0.0, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (2.0, 0.0)),
            0.6,
            grid,
        )
        self.assertAlmostEqual(result, 1.0)

    def test_known_slam_wall_does_not_trigger_lidar_stop(self):
        data = [0] * 1600
        data[10 * 40 + 20] = 100
        grid = GridMap(40, 40, 0.1, -1.0, -1.0, tuple(data))

        result = nearest_unmapped_obstacle_range_on_path(
            (1.0,), 0.0, 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (2.0, 0.0)),
            0.6,
            grid,
        )
        self.assertEqual(result, 10.0)

    def test_obstacle_outside_path_clearance_does_not_trigger(self):
        grid = GridMap(40, 40, 0.1, -1.0, -1.0, (0,) * 1600)
        distance = math.hypot(1.0, 0.8)

        result = nearest_unmapped_obstacle_range_on_path(
            (distance,), math.atan2(0.8, 1.0), 0.0, 0.08, 10.0,
            0.0, 0.0, 0.0,
            ((0.0, 0.0), (2.0, 0.0)),
            0.6,
            grid,
        )
        self.assertEqual(result, 10.0)

    def test_only_new_occupied_cells_are_detected(self):
        previous = GridMap(40, 40, 0.1, -1.0, -1.0, (0,) * 1600)
        data = [0] * 1600
        data[10 * 40 + 20] = 100
        current = GridMap(40, 40, 0.1, -1.0, -1.0, tuple(data))

        delta = newly_occupied_grid(current, previous)
        self.assertTrue(is_path_blocked_by_grid(
            delta, ((0.0, 0.0), (2.0, 0.0)), 0.6
        ))

        unchanged = newly_occupied_grid(current, current)
        self.assertFalse(is_path_blocked_by_grid(
            unchanged, ((0.0, 0.0), (2.0, 0.0)), 0.6
        ))

if __name__ == "__main__":
    unittest.main()
