from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class MissionConfig:
    variant: int
    route: str
    waypoints: tuple[tuple[float, float], ...]
    clearance_m: float
    max_speed_mps: float
    waypoint_tolerance_m: float
    tolerance_values: tuple[float, ...]
    connectivity: int
    heuristic: str
    heuristic_weight: float
    unknown_cell_cost: float

    def absolute_waypoints(
        self,
        initial_x: float,
        initial_y: float,
    ) -> tuple[tuple[float, float], ...]:
        if not isfinite(initial_x) or not isfinite(initial_y):
            raise ValueError("Initial position must be finite")

        return tuple(
            (initial_x - dx, initial_y - dy)
            for dx, dy in self.waypoints
        )


def load_mission_config(path: str | Path) -> MissionConfig:
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("Mission configuration must be a mapping")

    planner = data["planner"]
    motion = data["motion"]
    experiments = data["experiments"]

    waypoints = tuple(
        (float(point["delta_x"]), float(point["delta_y"]))
        for point in data["waypoints"]
    )

    tolerance_values = tuple(
        float(value)
        for value in experiments["waypoint_tolerance_m"]
    )

    config = MissionConfig(
        variant=int(data["variant"]),
        route=str(data["route"]),
        waypoints=waypoints,
        clearance_m=float(planner["clearance_m"]),
        max_speed_mps=float(motion["max_speed_mps"]),
        waypoint_tolerance_m=float(motion["waypoint_tolerance_m"]),
        tolerance_values=tolerance_values,
        connectivity=int(planner["connectivity"]),
        heuristic=str(planner["heuristic"]),
        heuristic_weight=float(planner["heuristic_weight"]),
        unknown_cell_cost=float(planner["unknown_cell_cost"]),
    )

    if config.variant != 35 or config.route != "R07":
        raise ValueError("Configuration must match variant 35, route R07")

    if len(config.waypoints) != 5:
        raise ValueError("Route R07 must contain five waypoints")

    if config.connectivity != 8 or config.heuristic != "diagonal":
        raise ValueError("Variant 35 requires 8-neighbor diagonal A*")

    if config.heuristic_weight != 1.0:
        raise ValueError("Variant 35 requires heuristic weight 1.0")

    if config.clearance_m != 0.6 or config.max_speed_mps != 0.8:
        raise ValueError("Variant 35 planner or speed parameters are invalid")

    if config.waypoint_tolerance_m != 0.20:
        raise ValueError("Baseline waypoint tolerance must be 0.20 m")

    if config.tolerance_values != (0.10, 0.20, 0.40):
        raise ValueError("Experiment tolerances are invalid")

    if config.unknown_cell_cost < 1.0:
        raise ValueError("Unknown cell cost must be at least 1.0")

    values = (
        config.clearance_m,
        config.max_speed_mps,
        config.waypoint_tolerance_m,
        config.heuristic_weight,
        config.unknown_cell_cost,
        *config.tolerance_values,
        *(value for point in config.waypoints for value in point),
    )

    if not all(isfinite(value) for value in values):
        raise ValueError("Configuration contains non-finite values")

    return config
