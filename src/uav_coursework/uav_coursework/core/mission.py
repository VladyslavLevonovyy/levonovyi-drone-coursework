from dataclasses import dataclass
from enum import Enum
from math import hypot, isfinite

from .config import MissionConfig


class MissionState(str, Enum):
    IDLE = "idle"
    TAKEOFF = "takeoff"
    NAVIGATING = "navigating"
    LANDING = "landing"
    COMPLETED = "completed"
    ABORTED = "aborted"


@dataclass(frozen=True)
class MissionSnapshot:
    state: MissionState
    waypoint_index: int
    target: tuple[float, float] | None
    reached_count: int
    abort_reason: str | None


class MissionManager:
    def __init__(self, config: MissionConfig) -> None:
        self.config = config
        self.state = MissionState.IDLE
        self.targets: tuple[tuple[float, float], ...] = ()
        self.waypoint_index = 0
        self.abort_reason: str | None = None

    @property
    def current_target(self) -> tuple[float, float] | None:
        if self.state != MissionState.NAVIGATING:
            return None
        if self.waypoint_index >= len(self.targets):
            return None
        return self.targets[self.waypoint_index]

    def start(self, initial_x: float, initial_y: float) -> MissionSnapshot:
        if self.state != MissionState.IDLE:
            raise RuntimeError("Mission has already started")

        self.targets = self.config.absolute_waypoints(initial_x, initial_y)
        self.state = MissionState.TAKEOFF
        return self.snapshot()

    def takeoff_completed(self) -> MissionSnapshot:
        if self.state != MissionState.TAKEOFF:
            raise RuntimeError("Mission is not in takeoff state")

        self.state = MissionState.NAVIGATING
        return self.snapshot()

    def update_position(self, x: float, y: float) -> MissionSnapshot:
        if self.state != MissionState.NAVIGATING:
            raise RuntimeError("Mission is not navigating")

        if not isfinite(x) or not isfinite(y):
            raise ValueError("Position must be finite")

        target = self.current_target
        if target is None:
            raise RuntimeError("No active waypoint")

        distance = hypot(target[0] - x, target[1] - y)

        if distance <= self.config.waypoint_tolerance_m:
            self.waypoint_index += 1

            if self.waypoint_index == len(self.targets):
                self.state = MissionState.LANDING

        return self.snapshot()

    def landing_completed(self) -> MissionSnapshot:
        if self.state != MissionState.LANDING:
            raise RuntimeError("Mission is not in landing state")

        self.state = MissionState.COMPLETED
        return self.snapshot()

    def abort(self, reason: str) -> MissionSnapshot:
        if self.state in (MissionState.COMPLETED, MissionState.ABORTED):
            raise RuntimeError("Mission is already finished")

        if not reason.strip():
            raise ValueError("Abort reason cannot be empty")

        self.abort_reason = reason
        self.state = MissionState.ABORTED
        return self.snapshot()

    def snapshot(self) -> MissionSnapshot:
        return MissionSnapshot(
            state=self.state,
            waypoint_index=self.waypoint_index,
            target=self.current_target,
            reached_count=self.waypoint_index,
            abort_reason=self.abort_reason,
        )
