import unittest

from uav_coursework.core.follower import PathFollower


class FollowerTests(unittest.TestCase):
    def test_maximum_speed(self):
        follower = PathFollower(0.8, 0.2)
        command = follower.command(0.0, 0.0, 5.0, 0.0)
        self.assertAlmostEqual(command.speed, 0.8)
        self.assertLessEqual(command.speed, 0.8)

    def test_speed_decreases_near_target(self):
        follower = PathFollower(0.8, 0.2)
        far = follower.command(0.0, 0.0, 1.0, 0.0)
        near = follower.command(0.0, 0.0, 0.4, 0.0)
        self.assertLess(near.speed, far.speed)

    def test_waypoint_reached(self):
        follower = PathFollower(0.8, 0.2)
        command = follower.command(0.0, 0.0, 0.1, 0.0)
        self.assertTrue(command.reached)
        self.assertEqual(command.speed, 0.0)
        self.assertEqual(command.vx, 0.0)
        self.assertEqual(command.vy, 0.0)

    def test_velocity_direction(self):
        follower = PathFollower(0.8, 0.2)
        command = follower.command(0.0, 0.0, 3.0, 4.0)
        self.assertAlmostEqual(command.vx / command.vy, 3.0 / 4.0)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            PathFollower(0.0, 0.2)


if __name__ == "__main__":
    unittest.main()
