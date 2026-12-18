from collections.abc import Sequence

from .grid import Cell


def smooth_path(path: Sequence[Cell]) -> tuple[Cell, ...]:
    points = tuple(path)

    if len(points) <= 2:
        return points

    for first, second in zip(points, points[1:]):
        row_diff = second[0] - first[0]
        col_diff = second[1] - first[1]

        if max(abs(row_diff), abs(col_diff)) != 1:
            raise ValueError("Path cells must be adjacent")

    while True:
        smoothed = [points[0]]

        for index in range(1, len(points) - 1):
            previous = smoothed[-1]
            current = points[index]
            following = points[index + 1]

            row_first = current[0] - previous[0]
            col_first = current[1] - previous[1]
            row_second = following[0] - current[0]
            col_second = following[1] - current[1]

            cross = row_first * col_second - col_first * row_second
            dot = row_first * row_second + col_first * col_second

            if cross != 0 or dot <= 0:
                smoothed.append(current)

        smoothed.append(points[-1])
        result = tuple(smoothed)

        if result == points:
            return result

        points = result
