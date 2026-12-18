from dataclasses import dataclass
from math import ceil, floor, hypot, isfinite
from typing import Iterable

Cell = tuple[int, int]


@dataclass(frozen=True)
class GridMap:
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    data: tuple[int, ...]
    occupied_threshold: int = 50

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Grid dimensions must be positive")
        if self.resolution <= 0:
            raise ValueError("Grid resolution must be positive")
        if len(self.data) != self.width * self.height:
            raise ValueError("Invalid grid data size")
        if not 1 <= self.occupied_threshold <= 100:
            raise ValueError("Invalid occupied threshold")
        if any(value < -1 or value > 100 for value in self.data):
            raise ValueError("Invalid occupancy value")

    def in_bounds(self, cell: Cell) -> bool:
        row, col = cell
        return 0 <= row < self.height and 0 <= col < self.width

    def value(self, cell: Cell) -> int:
        if not self.in_bounds(cell):
            raise IndexError(f"Cell outside map: {cell}")
        row, col = cell
        return self.data[row * self.width + col]

    def is_occupied(self, cell: Cell) -> bool:
        return self.value(cell) >= self.occupied_threshold

    def is_unknown(self, cell: Cell) -> bool:
        return self.value(cell) == -1

    def world_to_cell(self, x: float, y: float) -> Cell | None:
        col = floor((x - self.origin_x) / self.resolution)
        row = floor((y - self.origin_y) / self.resolution)
        cell = (row, col)
        return cell if self.in_bounds(cell) else None

    def expanded_to_include(
        self,
        points: Iterable[tuple[float, float]],
    ) -> "GridMap":
        required_cells = []

        for x, y in points:
            if not isfinite(x) or not isfinite(y):
                raise ValueError("Coordinates must be finite")

            col = floor((x - self.origin_x) / self.resolution)
            row = floor((y - self.origin_y) / self.resolution)
            required_cells.append((row, col))

        if not required_cells:
            return self

        min_row = min([0] + [row for row, _ in required_cells])
        max_row = max(
            [self.height - 1] + [row for row, _ in required_cells]
        )
        min_col = min([0] + [col for _, col in required_cells])
        max_col = max(
            [self.width - 1] + [col for _, col in required_cells]
        )

        if (
            min_row == 0
            and max_row == self.height - 1
            and min_col == 0
            and max_col == self.width - 1
        ):
            return self

        new_width = max_col - min_col + 1
        new_height = max_row - min_row + 1
        new_data = [-1] * (new_width * new_height)

        row_offset = -min_row
        col_offset = -min_col

        for row in range(self.height):
            source_start = row * self.width
            target_start = (
                (row + row_offset) * new_width + col_offset
            )
            new_data[target_start:target_start + self.width] = (
                self.data[source_start:source_start + self.width]
            )

        return GridMap(
            width=new_width,
            height=new_height,
            resolution=self.resolution,
            origin_x=self.origin_x + min_col * self.resolution,
            origin_y=self.origin_y + min_row * self.resolution,
            data=tuple(new_data),
            occupied_threshold=self.occupied_threshold,
        )

    def cell_to_world(self, cell: Cell) -> tuple[float, float]:
        if not self.in_bounds(cell):
            raise IndexError(f"Cell outside map: {cell}")
        row, col = cell
        x = self.origin_x + (col + 0.5) * self.resolution
        y = self.origin_y + (row + 0.5) * self.resolution
        return x, y

    def occupied_cells(self) -> Iterable[Cell]:
        for row in range(self.height):
            for col in range(self.width):
                cell = (row, col)
                if self.is_occupied(cell):
                    yield cell

    def inflate_obstacles(self, clearance_m: float) -> frozenset[Cell]:
        if clearance_m < 0:
            raise ValueError("Clearance cannot be negative")

        occupied = set(self.occupied_cells())
        if clearance_m == 0:
            return frozenset(occupied)

        blocked = set(occupied)
        radius = ceil(clearance_m / self.resolution) + 1

        for obstacle_row, obstacle_col in occupied:
            for row in range(
                max(0, obstacle_row - radius),
                min(self.height, obstacle_row + radius + 1)
            ):
                for col in range(
                    max(0, obstacle_col - radius),
                    min(self.width, obstacle_col + radius + 1)
                ):
                    dx = max(0, abs(col - obstacle_col) - 1) * self.resolution
                    dy = max(0, abs(row - obstacle_row) - 1) * self.resolution

                    if hypot(dx, dy) <= clearance_m + 1e-9:
                        blocked.add((row, col))

        return frozenset(blocked)
