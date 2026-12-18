from dataclasses import dataclass
from math import hypot, isfinite

from .config import MissionConfig
from .grid import Cell, GridMap
from .planner import AStarPlanner
from .smoothing import smooth_path


@dataclass(frozen=True)
class PlannedPath:
    cells: tuple[Cell, ...]
    points: tuple[tuple[float, float], ...]
    path_length_m: float
    original_path_length_m: float
    expanded_cells: int
    horizontal_vertical_steps: int
    diagonal_steps: int
    turns: int


class PlanningService:
    def __init__(self, config: MissionConfig) -> None:
        self.planner = AStarPlanner(
            clearance_m=config.clearance_m,
            unknown_cost=config.unknown_cell_cost,
        )

    @staticmethod
    def _direction(first: Cell, second: Cell) -> tuple[int, int]:
        row_diff = second[0] - first[0]
        col_diff = second[1] - first[1]
        return (
            (row_diff > 0) - (row_diff < 0),
            (col_diff > 0) - (col_diff < 0),
        )

    @staticmethod
    def _remove_duplicates(
        points: tuple[tuple[float, float], ...],
    ) -> tuple[tuple[float, float], ...]:
        result = []

        for point in points:
            if not result or hypot(
                point[0] - result[-1][0],
                point[1] - result[-1][1],
            ) > 1e-9:
                result.append(point)

        return tuple(result)

    def plan(
        self,
        grid: GridMap,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
    ) -> PlannedPath | None:
        coordinates = (start_x, start_y, goal_x, goal_y)

        if not all(isfinite(value) for value in coordinates):
            raise ValueError("Coordinates must be finite")

        grid = grid.expanded_to_include(((start_x, start_y), (goal_x, goal_y)))
        start = grid.world_to_cell(start_x, start_y)
        goal = grid.world_to_cell(goal_x, goal_y)

        if start is None or goal is None:
            raise ValueError("Start or goal is outside the map")

        result = self.planner.plan(
            grid, start, goal, allow_blocked_start=True
        )

        if result is None:
            return None

        cells = smooth_path(result.path)
        centers = tuple(grid.cell_to_world(cell) for cell in cells)

        if len(cells) == 1:
            points = self._remove_duplicates(
                ((start_x, start_y), (goal_x, goal_y))
            )
        else:
            points = self._remove_duplicates(
                ((start_x, start_y), *centers, (goal_x, goal_y))
            )

        path_length = sum(
            hypot(
                second[0] - first[0],
                second[1] - first[1],
            )
            for first, second in zip(points, points[1:])
        )

        directions = tuple(
            self._direction(first, second)
            for first, second in zip(cells, cells[1:])
        )

        turns = sum(
            previous != current
            for previous, current in zip(directions, directions[1:])
        )

        return PlannedPath(
            cells=cells,
            points=points,
            path_length_m=path_length,
            original_path_length_m=result.path_length_m,
            expanded_cells=result.expanded_cells,
            horizontal_vertical_steps=result.horizontal_vertical_steps,
            diagonal_steps=result.diagonal_steps,
            turns=turns,
        )
