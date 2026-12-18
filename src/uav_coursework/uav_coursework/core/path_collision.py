from math import ceil, cos, hypot, isfinite, sin

from .grid import GridMap


def is_lidar_return_represented_by_map(grid, x, y, tolerance_m=None):
    cell = grid.world_to_cell(x, y)

    if cell is None:
        return False

    tolerance = (
        grid.resolution * 1.5
        if tolerance_m is None
        else tolerance_m
    )

    radius = ceil(tolerance / grid.resolution) + 1
    row, col = cell

    for candidate_row in range(
        max(0, row - radius),
        min(grid.height, row + radius + 1),
    ):
        for candidate_col in range(
            max(0, col - radius),
            min(grid.width, col + radius + 1),
        ):
            candidate = (candidate_row, candidate_col)

            if not grid.is_occupied(candidate):
                continue

            left = grid.origin_x + candidate_col * grid.resolution
            bottom = grid.origin_y + candidate_row * grid.resolution
            right = left + grid.resolution
            top = bottom + grid.resolution

            closest_x = min(max(x, left), right)
            closest_y = min(max(y, bottom), top)

            if hypot(x - closest_x, y - closest_y) <= tolerance + 1e-9:
                return True

    return False


def minimum_lidar_distance_to_path(
    ranges,
    angle_min,
    angle_increment,
    range_min,
    range_max,
    x,
    y,
    yaw,
    path,
    known_grid=None,
):
    points = tuple(path)

    if len(points) < 2:
        return range_max

    detection_limit = range_max - 0.05
    minimum_distance = range_max

    for index, measured_distance in enumerate(ranges):
        if not isfinite(measured_distance):
            continue

        if measured_distance < range_min or measured_distance >= detection_limit:
            continue

        angle = yaw + angle_min + index * angle_increment
        obstacle_x = x + measured_distance * cos(angle)
        obstacle_y = y + measured_distance * sin(angle)

        if known_grid is not None and is_lidar_return_represented_by_map(
            known_grid, obstacle_x, obstacle_y
        ):
            continue

        for first, second in zip(points, points[1:]):
            dx = second[0] - first[0]
            dy = second[1] - first[1]
            length_squared = dx * dx + dy * dy

            if length_squared <= 1e-12:
                continue

            projection = (
                (obstacle_x - first[0]) * dx
                + (obstacle_y - first[1]) * dy
            ) / length_squared

            if not 0.0 <= projection <= 1.0:
                continue

            closest_x = first[0] + projection * dx
            closest_y = first[1] + projection * dy

            distance = hypot(
                obstacle_x - closest_x,
                obstacle_y - closest_y,
            )

            minimum_distance = min(minimum_distance, distance)

    return minimum_distance


def is_path_blocked_by_grid(grid, path, clearance_m):
    points = tuple(path)

    if len(points) < 2:
        return False

    blocked = grid.inflate_obstacles(clearance_m)
    sample_step = grid.resolution * 0.25

    for first, second in zip(points, points[1:]):
        dx = second[0] - first[0]
        dy = second[1] - first[1]
        distance = hypot(dx, dy)
        steps = max(1, ceil(distance / sample_step))

        for index in range(steps + 1):
            fraction = index / steps
            x = first[0] + fraction * dx
            y = first[1] + fraction * dy
            cell = grid.world_to_cell(x, y)

            if cell is None or cell in blocked:
                return True

    return False


def newly_occupied_grid(current_grid, previous_grid):
    if abs(current_grid.resolution - previous_grid.resolution) > 1e-9:
        raise ValueError("Grid resolutions do not match")

    data = [0] * (current_grid.width * current_grid.height)

    for cell in current_grid.occupied_cells():
        x, y = current_grid.cell_to_world(cell)
        previous_cell = previous_grid.world_to_cell(x, y)

        if previous_cell is None or not previous_grid.is_occupied(previous_cell):
            row, col = cell
            data[row * current_grid.width + col] = 100

    return GridMap(
        current_grid.width,
        current_grid.height,
        current_grid.resolution,
        current_grid.origin_x,
        current_grid.origin_y,
        tuple(data),
        current_grid.occupied_threshold,
    )


def nearest_unmapped_obstacle_range_on_path(
    ranges,
    angle_min,
    angle_increment,
    range_min,
    range_max,
    sensor_x,
    sensor_y,
    sensor_yaw,
    path,
    clearance_m,
    known_grid=None,
):
    points = tuple(path)

    if len(points) < 2:
        return range_max

    detection_limit = range_max - 0.05
    nearest_range = range_max

    for index, measured_distance in enumerate(ranges):
        if not isfinite(measured_distance):
            continue

        if measured_distance < range_min or measured_distance >= detection_limit:
            continue

        angle = sensor_yaw + angle_min + index * angle_increment
        obstacle_x = sensor_x + measured_distance * cos(angle)
        obstacle_y = sensor_y + measured_distance * sin(angle)

        if known_grid is not None and is_lidar_return_represented_by_map(
            known_grid, obstacle_x, obstacle_y
        ):
            continue

        for first, second in zip(points, points[1:]):
            dx = second[0] - first[0]
            dy = second[1] - first[1]
            length_squared = dx * dx + dy * dy

            if length_squared <= 1e-12:
                continue

            projection = (
                (obstacle_x - first[0]) * dx
                + (obstacle_y - first[1]) * dy
            ) / length_squared
            projection = max(0.0, min(1.0, projection))

            closest_x = first[0] + projection * dx
            closest_y = first[1] + projection * dy

            if hypot(obstacle_x - closest_x, obstacle_y - closest_y) <= clearance_m:
                nearest_range = min(nearest_range, measured_distance)
                break

    return nearest_range
