import unittest
from pathlib import Path

from uav_coursework.core.config import load_mission_config
from uav_coursework.core.mission import MissionManager, MissionState


CONFIG_PATH = Path(__file__).parents[1] / "config" / "mission.yaml"


class MissionTests(unittest.TestCase):
    def setUp(self):
        config = load_mission_config(CONFIG_PATH)
        self.mission = MissionManager(config)

    def test_initial_state(self):
        self.assertEqual(self.mission.state, MissionState.IDLE)

    def test_start_and_takeoff(self):
        snapshot = self.mission.start(10.0, 2.0)
        self.assertEqual(snapshot.state, MissionState.TAKEOFF)
        snapshot = self.mission.takeoff_completed()
        self.assertEqual(snapshot.state, MissionState.NAVIGATING)
        self.assertEqual(snapshot.target, (5.2, 2.4))

    def test_waypoint_progression(self):
        self.mission.start(10.0, 2.0)
        self.mission.takeoff_completed()

        snapshot = self.mission.update_position(5.2, 2.4)
        self.assertEqual(snapshot.reached_count, 1)
        self.assertEqual(snapshot.target, (3.8, 3.1))

    def test_complete_route(self):
        self.mission.start(10.0, 2.0)
        self.mission.takeoff_completed()

        targets = self.mission.targets

        for target in targets:
            snapshot = self.mission.update_position(*target)

        self.assertEqual(snapshot.state, MissionState.LANDING)
        self.assertEqual(snapshot.reached_count, 5)

        snapshot = self.mission.landing_completed()
        self.assertEqual(snapshot.state, MissionState.COMPLETED)

    def test_abort(self):
        self.mission.start(10.0, 2.0)
        snapshot = self.mission.abort("Test emergency")
        self.assertEqual(snapshot.state, MissionState.ABORTED)
        self.assertEqual(snapshot.abort_reason, "Test emergency")

    def test_invalid_transition(self):
        with self.assertRaises(RuntimeError):
            self.mission.takeoff_completed()


if __name__ == "__main__":
    unittest.main()
