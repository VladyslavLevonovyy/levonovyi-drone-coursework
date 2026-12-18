import unittest

from uav_coursework.core.safety import SafetyMonitor


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.monitor = SafetyMonitor(
            stop_distance_m=0.8,
            scan_timeout_s=1.0,
            mission_timeout_s=60.0,
        )

    def test_normal_conditions(self):
        result = self.monitor.evaluate(2.0, 0.1, 10.0, True)
        self.assertFalse(result.stop_motion)
        self.assertFalse(result.abort_mission)
        self.assertIsNone(result.reason)

    def test_obstacle_stops_motion(self):
        result = self.monitor.evaluate(0.7, 0.1, 10.0, True)
        self.assertTrue(result.stop_motion)
        self.assertFalse(result.abort_mission)
        self.assertEqual(result.reason, "obstacle_detected")

    def test_lidar_timeout(self):
        result = self.monitor.evaluate(2.0, 1.1, 10.0, True)
        self.assertTrue(result.stop_motion)
        self.assertTrue(result.abort_mission)
        self.assertEqual(result.reason, "lidar_timeout")

    def test_unavailable_path(self):
        result = self.monitor.evaluate(2.0, 0.1, 10.0, False)
        self.assertTrue(result.abort_mission)
        self.assertEqual(result.reason, "path_unavailable")

    def test_critical_data_loss(self):
        result = self.monitor.evaluate(2.0, 0.1, 10.0, True, False)
        self.assertTrue(result.abort_mission)
        self.assertEqual(result.reason, "critical_data_lost")

    def test_mission_timeout(self):
        result = self.monitor.evaluate(2.0, 0.1, 60.0, True)
        self.assertTrue(result.abort_mission)
        self.assertEqual(result.reason, "mission_timeout")

    def test_invalid_lidar_distance(self):
        result = self.monitor.evaluate(None, 0.1, 10.0, True)
        self.assertTrue(result.stop_motion)
        self.assertTrue(result.abort_mission)
        self.assertEqual(result.reason, "invalid_lidar_distance")


if __name__ == "__main__":
    unittest.main()
