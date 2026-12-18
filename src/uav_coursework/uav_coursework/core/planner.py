from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import sqrt

from .grid import Cell, GridMap


@dataclass(frozen=True)
class PlanResult:
    path: tuple[Cell, ...]
    cost: float
    path_length_m: float
    expanded_cells: int
    horizontal_vertical_steps: int
    diagonal_steps: int


class AStarPlanner:
    DIRECTIONS = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, sqrt(2)),
        (-1, 1, sqrt(2)),
        (1, -1, sqrt(2)),
        (1, 1, sqrt(2)),
    )

    def __init__(
        self,
        clearance_m: float = 0.6,
        unknown_cost: float = 2.0,
    ) -> None:
        if clearance_m < 0:
            raise ValueError("Clearance cannot be negative")
        if unknown_cost < 1:
            raise ValueError("Unknown cost must be at least 1")

        self.clearance_m = clearance_m
        self.unknown_cost = unknown_cost

    @staticmethod
    def heuristic(start: Cell, goal: Cell) -> float:
        row_diff = abs(start[0] - goal[0])
        col_diff = abs(start[1] - goal[1])
        diagonal = min(row_diff, col_diff)
        straight = max(row_diff, col_diff) - diagonal
        return diagonal * sqrt(2) + straight

    @staticmethod
    def reconstruct_path(
        parents: dict[Cell, Cell],
        current: Cell,
    ) -> tuple[Cell, ...]:
        path = [current]

        while current in parents:
            current = parents[current]
            path.append(current)

        path.reverse()
        return tuple(path)

    def plan(
        self,
        grid: GridMap,
        start: Cell,
        goal: Cell,
        allow_blocked_start: bool = False,
    ) -> PlanResult | None:
        if not grid.in_bounds(start) or not grid.in_bounds(goal):
            raise ValueError("Start or goal is outside the map")

        blocked = grid.inflate_obstacles(self.clearance_m)

        if grid.is_occupied(start):
            return None

        if (start in blocked and not allow_blocked_start) or goal in blocked:
            return None

        sequence = count()
        queue = []

        start_h = self.heuristic(start, goal)
        heappush(queue, (start_h, 0.0, next(sequence), start))

        parents: dict[Cell, Cell] = {}
        costs = {start: 0.0}
        expanded = 0

        while queue:
            _, current_cost, _, current = heappop(queue)

            if current_cost > costs.get(current, float("inf")) + 1e-12:
                continue

            if current == goal:
                path = self.reconstruct_path(parents, current)
                hv_steps = 0
                diagonal_steps = 0
                path_length = 0.0

                for first, second in zip(path, path[1:]):
                    row_diff = abs(first[0] - second[0])
                    col_diff = abs(first[1] - second[1])

                    if row_diff == 1 and col_diff == 1:
                        diagonal_steps += 1
                        path_length += sqrt(2) * grid.resolution
                    else:
                        hv_steps += 1
                        path_length += grid.resolution

                return PlanResult(
                    path=path,
                    cost=current_cost,
                    path_length_m=path_length,
                    expanded_cells=expanded,
                    horizontal_vertical_steps=hv_steps,
                    diagonal_steps=diagonal_steps,
                )

            expanded += 1

            for row_step, col_step, step_cost in self.DIRECTIONS:
                neighbor = (
                    current[0] + row_step,
                    current[1] + col_step,
                )

                if not grid.in_bounds(neighbor) or neighbor in blocked:
                    continue

                if row_step != 0 and col_step != 0:
                    side_a = (current[0] + row_step, current[1])
                    side_b = (current[0], current[1] + col_step)

                    if side_a in blocked or side_b in blocked:
                        continue

                terrain_cost = (
                    self.unknown_cost
                    if grid.is_unknown(neighbor)
                    else 1.0
                )

                new_cost = current_cost + step_cost * terrain_cost

                if new_cost >= costs.get(neighbor, float("inf")):
                    continue

                parents[neighbor] = current
                costs[neighbor] = new_cost
                estimate = new_cost + self.heuristic(neighbor, goal)

                heappush(
                    queue,
                    (estimate, new_cost, next(sequence), neighbor),
                )

        return None
