from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True)
class VelocityCommand:
    vx: float
    vy: float
    speed: float
    reached: bool


class PathFollower:
    def __init__(
        self,
        max_speed_mps: float = 0.8,
        waypoint_tolerance_m: float = 0.20,
        proportional_gain: float = 1.0,
    ) -> None:
        values = (
            max_speed_mps,
            waypoint_tolerance_m,
            proportional_gain,
        )

        if not all(isfinite(value) for value in values):
            raise ValueError("Follower parameters must be finite")
        if max_speed_mps <= 0 or waypoint_tolerance_m <= 0:
            raise ValueError("Speed and tolerance must be positive")
        if proportional_gain <= 0:
            raise ValueError("Proportional gain must be positive")

        self.max_speed_mps = max_speed_mps
        self.waypoint_tolerance_m = waypoint_tolerance_m
        self.proportional_gain = proportional_gain

    def command(
        self,
        current_x: float,
        current_y: float,
        target_x: float,
        target_y: float,
    ) -> VelocityCommand:
        coordinates = (current_x, current_y, target_x, target_y)

        if not all(isfinite(value) for value in coordinates):
            raise ValueError("Coordinates must be finite")

        dx = target_x - current_x
        dy = target_y - current_y
        distance = hypot(dx, dy)

        if distance <= self.waypoint_tolerance_m:
            return VelocityCommand(0.0, 0.0, 0.0, True)

        speed = min(
            self.max_speed_mps,
            self.proportional_gain * distance,
        )

        scale = speed / distance

        return VelocityCommand(
            vx=dx * scale,
            vy=dy * scale,
            speed=speed,
            reached=False,
        )
