from dataclasses import dataclass
from math import isfinite, isnan


@dataclass(frozen=True)
class SafetyDecision:
    stop_motion: bool
    abort_mission: bool
    reason: str | None


class SafetyMonitor:
    def __init__(
        self,
        stop_distance_m: float,
        scan_timeout_s: float,
        mission_timeout_s: float,
    ) -> None:
        values = (
            stop_distance_m,
            scan_timeout_s,
            mission_timeout_s,
        )

        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError("Safety parameters must be finite and positive")

        self.stop_distance_m = stop_distance_m
        self.scan_timeout_s = scan_timeout_s
        self.mission_timeout_s = mission_timeout_s

    def evaluate(
        self,
        min_lidar_distance_m: float | None,
        scan_age_s: float,
        mission_elapsed_s: float,
        path_available: bool,
        critical_data_available: bool = True,
    ) -> SafetyDecision:
        if not isfinite(scan_age_s) or scan_age_s < 0:
            return SafetyDecision(True, True, "invalid_scan_age")

        if not isfinite(mission_elapsed_s) or mission_elapsed_s < 0:
            return SafetyDecision(True, True, "invalid_mission_time")

        if mission_elapsed_s >= self.mission_timeout_s:
            return SafetyDecision(True, True, "mission_timeout")

        if scan_age_s > self.scan_timeout_s:
            return SafetyDecision(True, True, "lidar_timeout")

        if not critical_data_available:
            return SafetyDecision(True, True, "critical_data_lost")

        if not path_available:
            return SafetyDecision(True, True, "path_unavailable")


        if min_lidar_distance_m is None:
            return SafetyDecision(True, True, "invalid_lidar_distance")

        if isnan(min_lidar_distance_m) or min_lidar_distance_m <= 0:
            return SafetyDecision(True, True, "invalid_lidar_distance")

        if min_lidar_distance_m <= self.stop_distance_m:
            return SafetyDecision(True, False, "obstacle_detected")

        return SafetyDecision(False, False, None)
