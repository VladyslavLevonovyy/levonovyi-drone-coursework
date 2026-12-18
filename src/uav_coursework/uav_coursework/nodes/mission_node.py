import csv
import time
from math import atan2, cos, sin, isfinite
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from ament_index_python.packages import get_package_share_directory
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from ros_gz_interfaces.srv import SpawnEntity
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, Takeoff, ModeSwitch
from tf2_ros import Buffer, TransformListener, TransformException, ExtrapolationException

from uav_coursework.core.config import load_mission_config
from uav_coursework.core.grid import GridMap
from uav_coursework.core.planning_service import PlanningService
from uav_coursework.core.mission import MissionManager, MissionState
from uav_coursework.core.follower import PathFollower
from uav_coursework.core.safety import SafetyMonitor
from uav_coursework.core.path_collision import (
    is_lidar_return_represented_by_map,
    is_path_blocked_by_grid,
    nearest_unmapped_obstacle_range_on_path,
    newly_occupied_grid,
)


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_node")
        self.set_parameters([Parameter("use_sim_time", value=True)])

        self.declare_parameter("execute_mission", False)
        self.declare_parameter("takeoff_altitude_m", 0.0)

        self.execute_mission = self.get_parameter("execute_mission").value
        self.takeoff_altitude = float(
            self.get_parameter("takeoff_altitude_m").value
        )

        self.declare_parameter("allow_vehicle_commands", False)
        self.allow_vehicle_commands = self.get_parameter(
            "allow_vehicle_commands"
        ).value

        if self.allow_vehicle_commands and self.takeoff_altitude <= 0:
            raise ValueError("A positive takeoff_altitude_m is required")

        self.declare_parameter("enable_t3t4_obstacles", False)
        self.enable_t3t4_obstacles = bool(
            self.get_parameter("enable_t3t4_obstacles").value
        )

        config_path = Path(get_package_share_directory("uav_coursework")) / "config" / "mission.yaml"
        self.config = load_mission_config(config_path)

        self.mission = MissionManager(self.config)
        self.planner = PlanningService(self.config)
        self.follower = PathFollower(
            self.config.max_speed_mps,
            self.config.waypoint_tolerance_m,
        )
        self.safety = SafetyMonitor(
            self.config.clearance_m + 0.4,
            2.5,
            3600.0,
        )

        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )

        command_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            depth=1,
        )

        self.map_message = None
        self.scan_message = None
        self.odometry_message = None
        self.status_message = None

        self.map_time = 0.0
        self.scan_time = 0.0
        self.odometry_time = 0.0
        self.status_time = 0.0

        self.map_revision = 0
        self.map_signature = None

        self.path = ()
        self.path_index = 0
        self.path_revision = -1
        self.path_slam_snapshot = None
        self.replans = 0
        self.active_target = None
        self.path_follower = None

        self.waiting_for_map = False
        self.wait_revision = 0
        self.wait_started = 0.0

        self.initial_z = 0.0
        self.takeoff_started = 0.0
        self.mission_started = 0.0
        self.abort_reason = None
        self.action_pending = False
        self.dry_run_done = False
        self.stage = "WAIT_READY"
        self.last_wait_log = 0.0
        self.last_land_attempt = 0.0
        self.arm_requested = False
        self.land_attempts = 0
        self.last_replan_at = 0.0
        self.total_distance_m = 0.0
        self.total_planned_length_m = 0.0
        self.planning_time_s = 0.0
        self.expanded_cells_total = 0
        self.minimum_obstacle_distance_m = float("inf")
        self.last_metric_position = None
        self.navigation_started = 0.0
        self.initial_position = None
        self.waypoint_log_path = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)

        self.create_subscription(
            OccupancyGrid, "/map", self.map_callback, map_qos
        )
        self.create_subscription(
            LaserScan, "/scan", self.scan_callback,
            qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, "/odometry", self.odometry_callback,
            qos_profile_sensor_data
        )
        self.create_subscription(
            Status, "/ap/v1/status", self.status_callback, 10
        )

        self.command_publisher = self.create_publisher(
            TwistStamped, "/ap/v1/cmd_vel", command_qos
        )

        self.prearm_client = self.create_client(
            Trigger, "/ap/v1/prearm_check"
        )
        self.arm_client = self.create_client(
            ArmMotors, "/ap/v1/arm_motors"
        )
        self.takeoff_client = self.create_client(
            Takeoff, "/ap/v1/experimental/takeoff"
        )
        self.mode_client = self.create_client(
            ModeSwitch, "/ap/v1/mode_switch"
        )
        self.gazebo_spawn_client = self.create_client(
            SpawnEntity, "/world/maze/create"
        )

        self.static_obstacle_spawned = False
        self.obstacle_spawn_pending = False
        self.pending_obstacle_kind = None
        self.obstacle_spawn_error = None
        self.static_obstacle_spawned_at = 0.0
        self.dynamic_obstacle_spawned = False
        self.dynamic_obstacle_requested = False
        self.dynamic_obstacle_waiting = False
        self.dynamic_obstacle_release_at = 0.0
        self.dynamic_obstacle_position = None
        self.dynamic_obstacle_map_revision = -1
        self.dynamic_obstacle_spawn_started_at = 0.0
        self.last_spawn_wait_log = 0.0

        self.create_timer(0.1, self.tick)

        self.get_logger().info(
            f"Mission node started: variant={self.config.variant}, "
            f"route={self.config.route}, execute={self.execute_mission}"
        )

    def map_callback(self, message):
        signature = (
            message.info.width,
            message.info.height,
            message.info.resolution,
            message.info.origin.position.x,
            message.info.origin.position.y,
            tuple(message.data),
        )
        if signature != self.map_signature:
            self.map_revision += 1
            self.map_signature = signature

        self.map_message = message
        self.map_time = time.monotonic()

    def scan_callback(self, message):
        self.scan_message = message
        self.scan_time = time.monotonic()

    def odometry_callback(self, message):
        self.odometry_message = message
        self.odometry_time = time.monotonic()

    def status_callback(self, message):
        self.status_message = message
        self.status_time = time.monotonic()

    def close_tf_listener(self):
        listener = self.tf_listener
        if hasattr(listener, "executor"):
            listener.executor.shutdown()
            listener.dedicated_listener_thread.join()
        listener.unregister()
        listener.node.destroy_node()

    def get_position(self):
        transform = self.tf_buffer.lookup_transform(
            "map", "base_link", Time()
        )

        p = transform.transform.translation
        q = transform.transform.rotation

        yaw = atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        return p.x, p.y, p.z, yaw

    def get_grid(self):
        info = self.map_message.info
        origin = info.origin.position

        return GridMap(
            info.width,
            info.height,
            info.resolution,
            origin.x,
            origin.y,
            tuple(self.map_message.data),
        )

    def get_lidar_transform(self, scan):
        scan_time = Time.from_msg(scan.header.stamp)

        try:
            return self.tf_buffer.lookup_transform(
                "map", scan.header.frame_id, scan_time
            )
        except ExtrapolationException:
            transform = self.tf_buffer.lookup_transform(
                "map", scan.header.frame_id, Time()
            )
            transform_time = Time.from_msg(transform.header.stamp)
            lag_ns = scan_time.nanoseconds - transform_time.nanoseconds

            if not 0 <= lag_ns <= 50_000_000:
                raise

            return transform

    def get_planning_grid(self):
        grid = self.get_grid()
        scan = self.scan_message

        if scan is None:
            raise RuntimeError("LiDAR data is unavailable")

        transform = self.get_lidar_transform(scan)

        p = transform.transform.translation
        q = transform.transform.rotation

        sensor_yaw = atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        obstacles = []

        for index, distance in enumerate(scan.ranges):
            if not isfinite(distance):
                continue

            if distance < scan.range_min:
                continue

            if distance >= scan.range_max - 0.05:
                continue

            angle = scan.angle_min + index * scan.angle_increment
            world_angle = sensor_yaw + angle

            obstacle_x = p.x + distance * cos(world_angle)
            obstacle_y = p.y + distance * sin(world_angle)

            if is_lidar_return_represented_by_map(
                grid, obstacle_x, obstacle_y
            ):
                continue

            obstacles.append((obstacle_x, obstacle_y))

        grid = grid.expanded_to_include(obstacles)
        data = list(grid.data)

        for x, y in obstacles:
            cell = grid.world_to_cell(x, y)
            if cell is not None:
                row, col = cell
                data[row * grid.width + col] = 100

        return GridMap(
            width=grid.width,
            height=grid.height,
            resolution=grid.resolution,
            origin_x=grid.origin_x,
            origin_y=grid.origin_y,
            data=tuple(data),
            occupied_threshold=grid.occupied_threshold,
        )

    def send_velocity(self, vx=0.0, vy=0.0):
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        message.twist.linear.x = float(vx)
        message.twist.linear.y = float(vy)
        message.twist.linear.z = 0.0
        self.command_publisher.publish(message)

    def forward_distance(self, x, y, yaw, path):
        if self.scan_message is None:
            return None

        scan = self.scan_message

        try:
            transform = self.get_lidar_transform(scan)
        except TransformException as error:
            self.get_logger().warning(
                f"LiDAR transform unavailable: {error}"
            )
            return None

        p = transform.transform.translation
        q = transform.transform.rotation

        sensor_yaw = atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        return nearest_unmapped_obstacle_range_on_path(
            scan.ranges,
            scan.angle_min,
            scan.angle_increment,
            scan.range_min,
            scan.range_max,
            p.x,
            p.y,
            sensor_yaw,
            path,
            self.config.clearance_m,
            self.get_grid(),
        )

    def obstacle_sdf(self, name, color):
        return f"""<sdf version="1.9">
<model name="{name}">
<static>true</static>
<link name="link">
<collision name="collision">
<geometry><box><size>0.4 0.4 2.0</size></box></geometry>
</collision>
<visual name="visual">
<geometry><box><size>0.4 0.4 2.0</size></box></geometry>
<material>
<ambient>{color}</ambient>
<diffuse>{color}</diffuse>
</material>
</visual>
</link>
</model>
</sdf>"""

    def choose_dynamic_obstacle_position(self, x, y, target):
        points = tuple(self.path)

        if len(points) < 2:
            return None

        lengths = [
            ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            for a, b in zip(points, points[1:])
        ]
        total = sum(lengths)

        if total < 2.1:
            return None

        grid = self.get_planning_grid()
        clearance = self.config.clearance_m
        half_size = 0.2
        margin = grid.resolution * 0.5

        offsets = [-0.05, 0.0, 0.05]

        def footprint_cells(candidate_grid, cx, cy):
            first = candidate_grid.world_to_cell(
                cx - half_size, cy - half_size
            )
            last = candidate_grid.world_to_cell(
                cx + half_size, cy + half_size
            )

            if first is None or last is None:
                return None

            cells = []

            for row in range(
                max(0, min(first[0], last[0])),
                min(candidate_grid.height, max(first[0], last[0]) + 1),
            ):
                for col in range(
                    max(0, min(first[1], last[1])),
                    min(candidate_grid.width, max(first[1], last[1]) + 1),
                ):
                    wx, wy = candidate_grid.cell_to_world((row, col))

                    if (
                        abs(wx - cx) <= half_size + margin
                        and abs(wy - cy) <= half_size + margin
                    ):
                        cells.append((row, col))

            return cells

        def add_obstacle(candidate_grid, cells):
            data = list(candidate_grid.data)

            for row, col in cells:
                data[row * candidate_grid.width + col] = 100

            return GridMap(
                width=candidate_grid.width,
                height=candidate_grid.height,
                resolution=candidate_grid.resolution,
                origin_x=candidate_grid.origin_x,
                origin_y=candidate_grid.origin_y,
                data=tuple(data),
                occupied_threshold=candidate_grid.occupied_threshold,
            )

        def minimum_box_clearance(path_points, cx, cy):
            minimum = float("inf")
            sample_step = max(grid.resolution * 0.25, 0.005)

            for first, second in zip(path_points, path_points[1:]):
                dx = second[0] - first[0]
                dy = second[1] - first[1]
                distance = (dx * dx + dy * dy) ** 0.5
                steps = max(1, int(distance / sample_step) + 1)

                for index in range(steps + 1):
                    fraction = index / steps
                    px = first[0] + fraction * dx
                    py = first[1] + fraction * dy

                    box_dx = max(abs(px - cx) - half_size, 0.0)
                    box_dy = max(abs(py - cy) - half_size, 0.0)

                    measured = (box_dx ** 2 + box_dy ** 2) ** 0.5
                    minimum = min(minimum, measured)

            return minimum

        def point_and_normal(distance_along):
            travelled = 0.0

            for first, second, length in zip(
                points, points[1:], lengths
            ):
                if length <= 1e-9:
                    continue

                if travelled + length >= distance_along:
                    ratio = (distance_along - travelled) / length

                    dx = (second[0] - first[0]) / length
                    dy = (second[1] - first[1]) / length

                    center = (
                        first[0] + ratio * (second[0] - first[0]),
                        first[1] + ratio * (second[1] - first[1]),
                    )

                    return center, (-dy, dx)

                travelled += length

            return None

        tested = 0
        rejected_overlap = 0
        rejected_path = 0
        rejected_alternative = 0
        rejected_clearance = 0

        distance_along = 1.25
        maximum_distance = total - 0.85

        while distance_along <= maximum_distance + 1e-9:
            location = point_and_normal(distance_along)

            if location is None:
                break

            center, normal = location
            valid_candidates = []

            for offset in offsets:
                cx = center[0] + normal[0] * offset
                cy = center[1] + normal[1] * offset

                distance_from_start = (
                    (cx - x) ** 2 + (cy - y) ** 2
                ) ** 0.5
                distance_from_target = (
                    (cx - target[0]) ** 2 + (cy - target[1]) ** 2
                ) ** 0.5

                if distance_from_start < 1.25:
                    continue

                if distance_from_target < 0.85:
                    continue

                candidate_grid = grid.expanded_to_include((
                    *points,
                    (x, y),
                    (target[0], target[1]),
                    (cx - half_size, cy - half_size),
                    (cx + half_size, cy + half_size),
                ))

                cells = footprint_cells(candidate_grid, cx, cy)

                if cells is None:
                    continue

                tested += 1

                if any(candidate_grid.is_occupied(cell) for cell in cells):
                    rejected_overlap += 1
                    continue

                blocked_grid = add_obstacle(candidate_grid, cells)

                if not is_path_blocked_by_grid(
                    blocked_grid, points, clearance
                ):
                    rejected_path += 1
                    continue

                alternative = self.planner.plan(
                    blocked_grid, x, y, target[0], target[1]
                )

                if alternative is None:
                    rejected_alternative += 1
                    continue

                if is_path_blocked_by_grid(
                    blocked_grid, alternative.points, clearance
                ):
                    rejected_clearance += 1
                    continue

                actual_clearance = minimum_box_clearance(
                    alternative.points, cx, cy
                )

                if actual_clearance + 1e-6 < clearance:
                    rejected_clearance += 1
                    continue

                valid_candidates.append((
                    actual_clearance,
                    alternative.path_length_m,
                    offset,
                    (cx, cy),
                ))

            if valid_candidates:
                valid_candidates.sort(
                    key=lambda item: (item[0], -item[1]),
                    reverse=True,
                )

                actual_clearance, alternative_length, offset, candidate = (
                    valid_candidates[0]
                )

                self.get_logger().info(
                    "Dynamic obstacle candidate validated: "
                    f"map=({candidate[0]:.3f}, {candidate[1]:.3f}), "
                    f"offset={offset:.2f} m, "
                    f"alternative={alternative_length:.2f} m, "
                    f"clearance={actual_clearance:.3f} m"
                )

                return candidate

            distance_along += 0.05

        self.get_logger().error(
            "No safe dynamic obstacle position found: "
            f"tested={tested}, overlap={rejected_overlap}, "
            f"old_path_not_blocked={rejected_path}, "
            f"no_alternative={rejected_alternative}, "
            f"clearance_failures={rejected_clearance}"
        )

        return None

    def map_to_world_xy(self, x, y):
        transform = self.tf_buffer.lookup_transform(
            "odom", "map", Time()
        )
        p = transform.transform.translation
        q = transform.transform.rotation

        yaw = atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        odom_x = p.x + cos(yaw) * x - sin(yaw) * y
        odom_y = p.y + sin(yaw) * x + cos(yaw) * y

        return odom_x, odom_y

    def request_obstacle_spawn(self, kind, x, y):
        if not self.gazebo_spawn_client.service_is_ready():
            now = time.monotonic()
            if now - self.last_spawn_wait_log >= 5.0:
                self.get_logger().warning(
                    "Waiting for Gazebo entity creation service"
                )
                self.last_spawn_wait_log = now
            return False

        if kind == "static":
            name = "t3_static_obstacle"
            color = "1 0.2 0.05 1"
        elif kind == "dynamic":
            name = "t4_dynamic_obstacle"
            color = "0.05 0.25 1 1"
        else:
            raise ValueError(f"Unknown obstacle kind: {kind}")

        request = SpawnEntity.Request()
        request.entity_factory.name = name
        request.entity_factory.sdf = self.obstacle_sdf(name, color)
        request.entity_factory.pose.position.x = float(x)
        request.entity_factory.pose.position.y = float(y)
        request.entity_factory.pose.position.z = 1.0
        request.entity_factory.relative_to = "world"

        if kind == "dynamic":
            self.dynamic_obstacle_map_revision = self.map_revision
            self.dynamic_obstacle_spawn_started_at = time.monotonic()

        self.obstacle_spawn_pending = True
        self.pending_obstacle_kind = kind
        future = self.gazebo_spawn_client.call_async(request)
        future.add_done_callback(
            lambda result: self.obstacle_spawn_completed(
                kind, x, y, result
            )
        )
        self.get_logger().info(
            f"Requesting {kind} obstacle at world=({x:.2f}, {y:.2f})"
        )
        return True

    def obstacle_spawn_completed(self, kind, x, y, future):
        self.obstacle_spawn_pending = False
        self.pending_obstacle_kind = None

        try:
            response = future.result()
            if not response.success:
                raise RuntimeError("Gazebo rejected entity creation")

            if kind == "static":
                self.static_obstacle_spawned = True
                self.static_obstacle_spawned_at = time.monotonic()
            elif kind == "dynamic":
                self.dynamic_obstacle_spawned = True
                self.dynamic_obstacle_position = (x, y)
                self.dynamic_obstacle_release_at = time.monotonic() + 1.0

            self.get_logger().info(
                f"Gazebo confirmed {kind} obstacle at "
                f"world=({x:.2f}, {y:.2f})"
            )
        except Exception as error:
            self.obstacle_spawn_error = f"{kind}_obstacle_spawn_failed"
            self.get_logger().error(
                f"Could not create {kind} obstacle: {error}"
            )

    def begin_landing(self, reason=None):
        if reason:
            self.abort_reason = reason
            if self.mission.state not in (
                MissionState.COMPLETED,
                MissionState.ABORTED,
            ):
                self.mission.abort(reason)

        self.send_velocity()

        status = self.status_message
        must_land = (
            status is not None
            and (status.armed or status.flying)
        ) or (
            status is None and self.takeoff_started > 0
        ) or self.stage in (
            "ARM",
            "WAIT_ARMED",
            "TAKEOFF",
            "WAIT_FLYING",
            "NAVIGATING",
            "LAND_REQUEST",
            "LANDING_WAIT",
        )

        if must_land:
            self.stage = "LAND_REQUEST"
            self.last_land_attempt = 0.0
            self.get_logger().warning(
                f"Landing requested: {reason or 'mission_completed'}"
            )
        else:
            if reason is None and self.mission.state == MissionState.LANDING:
                self.mission.landing_completed()

            self.stage = "ABORTED" if reason else "COMPLETED"
            self.get_logger().info(
                f"Mission finished: {self.stage}"
            )

    def request_service(self, kind, client, request):
        if not self.allow_vehicle_commands:
            self.get_logger().warning(
                f"Vehicle commands disabled: {kind} was not sent"
            )
            return False

        if not client.service_is_ready():
            return False

        self.action_pending = True
        future = client.call_async(request)
        future.add_done_callback(
            lambda result: self.service_completed(kind, result)
        )
        return True

    def request_prearm(self):
        return self.request_service(
            "prearm",
            self.prearm_client,
            Trigger.Request(),
        )

    def request_arm(self):
        request = ArmMotors.Request()
        request.arm = True
        return self.request_service(
            "arm",
            self.arm_client,
            request,
        )

    def request_disarm(self):
        request = ArmMotors.Request()
        request.arm = False
        return self.request_service(
            "disarm",
            self.arm_client,
            request,
        )

    def request_takeoff(self):
        request = Takeoff.Request()
        request.alt = self.takeoff_altitude
        return self.request_service(
            "takeoff",
            self.takeoff_client,
            request,
        )

    def request_mode(self, kind, mode):
        request = ModeSwitch.Request()
        request.mode = mode
        return self.request_service(
            kind,
            self.mode_client,
            request,
        )

    def service_completed(self, kind, future):
        self.action_pending = False

        if kind not in ("land", "disarm") and self.stage in (
            "LAND_REQUEST",
            "LANDING_WAIT",
            "DISARM_REQUEST",
            "DISARM_WAIT",
            "ABORTED",
            "COMPLETED",
        ):
            self.get_logger().warning(
                f"Ignoring late response from service {kind}: "
                f"mission stage is {self.stage}"
            )
            return

        try:
            response = future.result()
        except Exception as error:
            self.get_logger().error(
                f"Service {kind} failed: {error}"
            )
            if kind == "land":
                self.stage = "LAND_REQUEST"
                self.last_land_attempt = 0.0
            elif kind == "disarm":
                self.stage = "DISARM_REQUEST"
                self.last_land_attempt = 0.0
            else:
                self.begin_landing(f"service_{kind}_failed")
            return

        if kind == "prearm":
            success = response.success
        elif kind in ("arm", "disarm"):
            success = response.result
        else:
            success = response.status

        if not success:
            self.get_logger().error(
                f"Service {kind} returned failure"
            )
            if kind == "land":
                self.stage = "LAND_REQUEST"
                self.last_land_attempt = 0.0
            elif kind == "disarm":
                self.stage = "DISARM_REQUEST"
                self.last_land_attempt = 0.0
            else:
                self.begin_landing(f"service_{kind}_rejected")
            return

        next_stage = {
            "prearm": "GUIDED",
            "guided": "WAIT_GUIDED",
            "arm": "WAIT_ARMED",
            "takeoff": "WAIT_FLYING",
            "land": "LANDING_WAIT",
            "disarm": "DISARM_WAIT",
        }

        self.stage = next_stage[kind]
        self.wait_started = time.monotonic()

        self.get_logger().info(
            f"Service {kind} completed successfully"
        )

        if kind == "takeoff":
            self.takeoff_started = time.monotonic()

    def start_execution(self, x, y, z):
        if not self.execute_mission or not self.allow_vehicle_commands:
            return False

        self.initial_z = z
        self.mission_started = time.monotonic()
        self.stage = "WAIT_PREARM"

        if self.request_prearm():
            self.stage = "PREARM_REQUEST"

        self.get_logger().info(
            f"Mission preparation started at x={x:.2f}, y={y:.2f}"
        )
        return True

    def advance_startup(self, now, x, y):
        if self.action_pending:
            return

        if self.stage in ("WAIT_PREARM", "GUIDED", "ARM", "TAKEOFF"):
            if now - self.mission_started > 120.0:
                self.begin_landing("startup_timeout")
                return

        if self.stage == "WAIT_PREARM":
            self.request_prearm()

        elif self.stage == "GUIDED":
            self.request_mode("guided", 4)

        elif self.stage == "WAIT_GUIDED":
            if self.status_message.mode == 4:
                self.stage = "ARM"
            elif now - self.wait_started > 30.0:
                self.begin_landing("guided_mode_timeout")

        elif self.stage == "ARM":
            self.request_arm()

        elif self.stage == "WAIT_ARMED":
            if self.status_message.armed:
                self.stage = "TAKEOFF"
            elif now - self.wait_started > 30.0:
                self.begin_landing("arming_timeout")

        elif self.stage == "TAKEOFF":
            self.request_takeoff()

        elif self.stage == "WAIT_FLYING":
            if self.status_message.flying:
                self.mission.start(x, y)
                self.mission.takeoff_completed()
                self.start_waypoint_logging(x, y)
                self.last_metric_position = (x, y)
                self.stage = "NAVIGATING"
                self.get_logger().info(
                    "Takeoff confirmed. Mission navigation started."
                )
            elif now - self.wait_started > 180.0:
                self.begin_landing("takeoff_timeout")

    def inputs_ready(self, now):
        return (
            self.map_message is not None
            and self.scan_message is not None
            and self.odometry_message is not None
            and self.status_message is not None
            and now - self.map_time <= 10.0
            and now - self.scan_time <= 2.5
            and now - self.odometry_time <= 1.0
            and now - self.status_time <= 10.0
        )

    def plan_segment(self, x, y, target):
        grid = self.get_planning_grid()
        self.path_follower = PathFollower(
            self.config.max_speed_mps,
            grid.resolution * 0.5,
        )

        planning_started = time.monotonic()
        planned = self.planner.plan(
            grid,
            x,
            y,
            target[0],
            target[1],
        )
        self.planning_time_s += time.monotonic() - planning_started

        if planned is None:
            diagnostic_grid = grid.expanded_to_include(
                ((x, y), (target[0], target[1]))
            )
            start_cell = diagnostic_grid.world_to_cell(x, y)
            goal_cell = diagnostic_grid.world_to_cell(
                target[0], target[1]
            )
            blocked = diagnostic_grid.inflate_obstacles(
                self.config.clearance_m
            )

            slam_grid = self.get_grid().expanded_to_include(
                ((x, y), (target[0], target[1]))
            )
            slam_start = slam_grid.world_to_cell(x, y)
            slam_blocked = slam_grid.inflate_obstacles(
                self.config.clearance_m
            )

            nearby_slam_obstacles = []

            for cell in slam_grid.occupied_cells():
                ox, oy = slam_grid.cell_to_world(cell)
                distance = ((ox - x) ** 2 + (oy - y) ** 2) ** 0.5
                if distance <= 1.2:
                    nearby_slam_obstacles.append(
                        (distance, cell, slam_grid.value(cell))
                    )

            scan = self.scan_message
            transform = self.tf_buffer.lookup_transform(
                "map", scan.header.frame_id, Time()
            )
            p = transform.transform.translation
            q = transform.transform.rotation

            sensor_yaw = atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )

            nearby_lidar_hits = []

            for index, distance in enumerate(scan.ranges):
                if not isfinite(distance) or distance < scan.range_min:
                    continue
                if distance >= min(scan.range_max - 0.05, 3.0):
                    continue

                angle = sensor_yaw + scan.angle_min + index * scan.angle_increment
                ox = p.x + distance * cos(angle)
                oy = p.y + distance * sin(angle)
                world_distance = ((ox - x) ** 2 + (oy - y) ** 2) ** 0.5

                if world_distance <= 1.2:
                    cell = slam_grid.world_to_cell(ox, oy)
                    slam_value = (
                        slam_grid.value(cell) if cell is not None else None
                    )
                    nearby_lidar_hits.append(
                        (world_distance, index, distance, cell, slam_value)
                    )

            slam_summary = [
                f"d={d:.2f},cell={cell},value={value}"
                for d, cell, value in sorted(nearby_slam_obstacles)[:8]
            ]

            lidar_summary = [
                f"i={index},d={world_d:.2f},range={distance:.2f},"
                f"cell={cell},slam={slam_value}"
                for world_d, index, distance, cell, slam_value
                in sorted(nearby_lidar_hits)[:8]
            ]

            self.get_logger().warning(
                f"Planning failed: start={start_cell}, "
                f"goal={goal_cell}, "
                f"start_occupied={diagnostic_grid.is_occupied(start_cell)}, "
                f"goal_occupied={diagnostic_grid.is_occupied(goal_cell)}, "
                f"start_inflated={start_cell in blocked}, "
                f"start_slam_occupied={slam_grid.is_occupied(slam_start)}, "
                f"start_slam_inflated={slam_start in slam_blocked}, "
                f"nearby_slam={slam_summary}, "
                f"nearby_lidar={lidar_summary}"
            )

            self.path = ()
            self.path_index = 0
            return None

        self.path = tuple(planned.points)
        self.path_index = 1 if len(self.path) > 1 else 0
        self.path_revision = self.map_revision
        self.path_slam_snapshot = self.get_grid()
        self.last_replan_at = time.monotonic()

        self.total_planned_length_m += planned.path_length_m
        self.expanded_cells_total += planned.expanded_cells

        return planned

    def follow_path(self, x, y):
        if self.path_follower is None:
            self.send_velocity()
            return False

        if self.path_index >= len(self.path):
            self.send_velocity()
            return True

        target = self.path[self.path_index]
        command = self.path_follower.command(
            x,
            y,
            target[0],
            target[1],
        )

        if command.reached:
            self.path_index += 1
            self.send_velocity()
            return False

        self.send_velocity(command.vx, command.vy)
        return False

    def advance_landing(self, now):
        if not self.execute_mission or not self.allow_vehicle_commands:
            return

        if self.action_pending:
            return

        if self.stage == "LAND_REQUEST":
            if now - self.last_land_attempt >= 2.0:
                self.last_land_attempt = now
                if self.request_mode("land", 9):
                    self.land_attempts += 1
            return

        if self.stage == "LANDING_WAIT":
            if (
                self.status_message is not None
                and now - self.status_time <= 10.0
                and not self.status_message.flying
            ):
                self.stage = "DISARM_REQUEST"
                self.last_land_attempt = 0.0
            elif now - self.wait_started > 120.0:
                self.stage = "LAND_REQUEST"
                self.last_land_attempt = 0.0
            return

        if self.stage == "DISARM_REQUEST":
            status_is_fresh = (
                self.status_message is not None
                and now - self.status_time <= 10.0
            )

            if not status_is_fresh:
                return

            if self.status_message.flying:
                self.stage = "LAND_REQUEST"
                self.last_land_attempt = 0.0
                return

            if not self.status_message.armed:
                self.stage = "DISARM_WAIT"
                self.wait_started = now
                return

            if now - self.last_land_attempt >= 2.0:
                self.last_land_attempt = now
                self.request_disarm()
            return

        if self.stage == "DISARM_WAIT":
            if (
                self.status_message is not None
                and now - self.status_time <= 10.0
                and not self.status_message.armed
            ):
                if (
                    self.abort_reason is None
                    and self.mission.state == MissionState.LANDING
                ):
                    self.mission.landing_completed()

                self.stage = "ABORTED" if self.abort_reason else "COMPLETED"
                self.get_logger().info(
                    f"Mission finished: {self.stage}"
                )
            elif now - self.wait_started > 30.0:
                self.stage = "DISARM_REQUEST"
                self.last_land_attempt = 0.0

    def start_waypoint_logging(self, x, y):
        log_directory = Path.home() / "levonovyi_drone_coursework" / "recordings"
        self.navigation_started = time.monotonic()
        self.initial_position = (x, y)

        try:
            log_directory.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.waypoint_log_path = log_directory / f"waypoints_{timestamp}.csv"

            with self.waypoint_log_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([
                    "waypoint",
                    "coordinate_frame",
                    "initial_x_m",
                    "initial_y_m",
                    "target_x_m",
                    "target_y_m",
                    "actual_x_m",
                    "actual_y_m",
                    "error_m",
                    "tolerance_m",
                    "elapsed_s",
                    "recorded_at",
                ])

            self.get_logger().info(
                f"Waypoint evidence CSV: {self.waypoint_log_path}"
            )
        except OSError as error:
            self.waypoint_log_path = None
            self.get_logger().error(
                f"Could not create waypoint evidence CSV: {error}"
            )

    def update_mission_position(self, x, y):
        previous_index = self.mission.waypoint_index
        target = self.mission.current_target
        snapshot = self.mission.update_position(x, y)

        if self.mission.waypoint_index > previous_index and target is not None:
            error_m = (
                (target[0] - x) ** 2 + (target[1] - y) ** 2
            ) ** 0.5
            elapsed_s = (
                time.monotonic() - self.navigation_started
                if self.navigation_started > 0.0
                else 0.0
            )
            recorded_at = time.strftime("%Y-%m-%d %H:%M:%S")

            if self.waypoint_log_path is not None:
                try:
                    with self.waypoint_log_path.open(
                        "a", newline="", encoding="utf-8"
                    ) as csv_file:
                        writer = csv.writer(csv_file)
                        writer.writerow([
                            previous_index + 1,
                            "map",
                            f"{self.initial_position[0]:.6f}",
                            f"{self.initial_position[1]:.6f}",
                            f"{target[0]:.6f}",
                            f"{target[1]:.6f}",
                            f"{x:.6f}",
                            f"{y:.6f}",
                            f"{error_m:.6f}",
                            f"{self.config.waypoint_tolerance_m:.6f}",
                            f"{elapsed_s:.3f}",
                            recorded_at,
                        ])
                except OSError as error:
                    self.get_logger().error(
                        f"Could not write waypoint evidence: {error}"
                    )

            self.get_logger().info(
                f"Waypoint {previous_index + 1} reached: "
                f"target=({target[0]:.3f}, {target[1]:.3f}), "
                f"actual=({x:.3f}, {y:.3f}), error={error_m:.3f} m"
            )

        return snapshot

    def advance_navigation(self, now, x, y, yaw):
        if not self.execute_mission or not self.allow_vehicle_commands:
            return

        if self.mission.state != MissionState.NAVIGATING:
            return

        self.update_mission_position(x, y)

        if self.mission.state == MissionState.LANDING:
            self.begin_landing()
            return

        if self.dynamic_obstacle_waiting:
            self.send_velocity()

            remaining_path = (
                (x, y),
                *self.path[self.path_index:],
            )
            obstacle_distance = self.forward_distance(
                x, y, yaw, remaining_path
            )

            decision = self.safety.evaluate(
                obstacle_distance,
                now - self.scan_time,
                now - self.mission_started,
                bool(self.path),
                self.inputs_ready(now),
            )

            if decision.abort_mission:
                self.begin_landing(decision.reason)
                return

            if self.obstacle_spawn_error is not None:
                self.begin_landing(self.obstacle_spawn_error)
                return

            if now - self.dynamic_obstacle_spawn_started_at > 10.0:
                reason = (
                    "dynamic_obstacle_not_detected"
                    if self.dynamic_obstacle_spawned
                    else "dynamic_obstacle_spawn_timeout"
                )
                self.begin_landing(reason)
                return

            if not self.dynamic_obstacle_spawned:
                return

            if now < self.dynamic_obstacle_release_at:
                return

            target = self.mission.current_target
            if target is None:
                self.begin_landing("missing_target_after_dynamic_obstacle")
                return

            validation_path = (
                (x, y),
                *self.path[self.path_index:],
            )

            try:
                validation_grid = self.get_planning_grid()
            except (RuntimeError, TransformException) as error:
                self.get_logger().error(
                    f"Could not validate dynamic obstacle with LiDAR: {error}"
                )
                self.begin_landing("dynamic_obstacle_validation_failed")
                return

            if not is_path_blocked_by_grid(
                validation_grid,
                validation_path,
                self.config.clearance_m,
            ):
                return

            self.path = ()
            planned = self.plan_segment(x, y, target)

            if planned is None:
                self.begin_landing("no_path_after_dynamic_obstacle")
                return

            self.active_target = tuple(target)
            self.replans += 1
            self.dynamic_obstacle_waiting = False

            self.get_logger().warning(
                "Dynamic obstacle detected by SLAM/LiDAR; "
                f"path replanned. Total replans: {self.replans}"
            )
            return

        target = self.mission.current_target

        if target is None:
            self.begin_landing("missing_navigation_target")
            return

        if self.last_metric_position is not None:
            previous_x, previous_y = self.last_metric_position
            self.total_distance_m += (
                (x - previous_x) ** 2 + (y - previous_y) ** 2
            ) ** 0.5

        self.last_metric_position = (x, y)

        target = tuple(target)

        if self.active_target != target or not self.path:
            planned = self.plan_segment(x, y, target)

            if planned is None:
                self.begin_landing("no_path_to_waypoint")
                return

            self.active_target = target

        if (
            self.enable_t3t4_obstacles
            and self.mission.waypoint_index == 3
            and not self.dynamic_obstacle_requested
        ):
            # Stop before the candidate search performs A* checks.
            self.send_velocity()

            candidate = self.choose_dynamic_obstacle_position(
                x, y, target
            )

            if candidate is None:
                self.begin_landing("no_safe_dynamic_obstacle_position")
                return

            try:
                world_x, world_y = self.map_to_world_xy(*candidate)
            except TransformException as error:
                self.send_velocity()
                self.get_logger().warning(
                    f"Waiting for map-to-world transform: {error}"
                )
                return

            self.send_velocity()

            if self.request_obstacle_spawn(
                "dynamic", world_x, world_y
            ):
                self.dynamic_obstacle_requested = True
                self.dynamic_obstacle_waiting = True

            return

        remaining_path = ((x, y), *self.path[self.path_index:])

        if self.map_revision != self.path_revision:
            current_grid = self.get_grid()
            future_path = tuple(self.path[self.path_index:])

            if self.path_slam_snapshot is not None:
                validation_path = (
                    future_path
                    if len(future_path) >= 2
                    else remaining_path
                )
                validation_grid = current_grid.expanded_to_include(
                    validation_path
                )
                changed_grid = newly_occupied_grid(
                    validation_grid,
                    self.path_slam_snapshot,
                )

                if is_path_blocked_by_grid(
                    changed_grid,
                    validation_path,
                    self.config.clearance_m,
                ):
                    self.send_velocity()
                    self.path = ()

                    planned = self.plan_segment(x, y, target)

                    if planned is None:
                        self.begin_landing("no_path_after_map_update")
                        return

                    self.replans += 1
                    self.active_target = target
                    self.get_logger().warning(
                        f"Path replanned after new SLAM obstacle. Total replans: {self.replans}"
                    )
                    return

            self.path_revision = self.map_revision
            self.path_slam_snapshot = current_grid

        valid_distances = []

        for value in self.scan_message.ranges:
            if value == float("inf"):
                valid_distances.append(self.scan_message.range_max)
            elif isfinite(value) and self.scan_message.range_min <= value <= self.scan_message.range_max:
                valid_distances.append(value)

        if valid_distances:
            self.minimum_obstacle_distance_m = min(
                self.minimum_obstacle_distance_m,
                min(valid_distances),
            )

        obstacle_distance = self.forward_distance(
            x, y, yaw, remaining_path
        )

        decision = self.safety.evaluate(
            obstacle_distance,
            now - self.scan_time,
            now - self.mission_started,
            bool(self.path),
            self.inputs_ready(now),
        )

        if decision.abort_mission:
            self.begin_landing(decision.reason)
            return

        if decision.stop_motion:
            self.send_velocity()

            if (
                obstacle_distance is not None
                and obstacle_distance <= self.safety.stop_distance_m
                and now - self.last_replan_at >= 0.5
            ):
                self.path = ()
                planned = self.plan_segment(x, y, target)

                if planned is None:
                    self.begin_landing("no_path_after_obstacle")
                    return

                self.replans += 1
                self.active_target = target
                self.get_logger().warning(
                    f"Path replanned. Total replans: {self.replans}"
                )

            return

        completed = self.follow_path(x, y)

        if completed:
            self.update_mission_position(x, y)

            if self.mission.state == MissionState.LANDING:
                self.begin_landing()
            else:
                self.path = ()
                self.active_target = None

    def tick(self):
        if self.dry_run_done or self.stage in ("ABORTED", "COMPLETED", "DRY_RUN_FAILED", "DRY_RUN_DONE"):
            return

        now = time.monotonic()
        landing_stages = (
            "LAND_REQUEST",
            "LANDING_WAIT",
            "DISARM_REQUEST",
            "DISARM_WAIT",
        )
        startup_stages = (
            "WAIT_PREARM",
            "PREARM_REQUEST",
            "GUIDED",
            "WAIT_GUIDED",
            "ARM",
            "WAIT_ARMED",
            "TAKEOFF",
            "WAIT_FLYING",
        )

        if self.stage in landing_stages:
            self.advance_landing(now)
            return

        try:
            if not self.inputs_ready(now):
                map_age = now - self.map_time if self.map_message is not None else float("inf")
                scan_age = now - self.scan_time if self.scan_message is not None else float("inf")
                odometry_age = now - self.odometry_time if self.odometry_message is not None else float("inf")
                status_age = now - self.status_time if self.status_message is not None else float("inf")

                if now - self.last_wait_log >= 1.0:
                    self.get_logger().warning(
                        f"Input ages: map={map_age:.2f}/10.0s, "
                        f"scan={scan_age:.2f}/2.0s, "
                        f"odometry={odometry_age:.2f}/0.75s, "
                        f"status={status_age:.2f}/10.0s"
                    )
                    self.last_wait_log = now

                if (
                    self.execute_mission
                    and self.allow_vehicle_commands
                    and self.stage != "WAIT_READY"
                    and now - self.mission_started > 30.0
                ):
                    self.begin_landing("critical_input_unavailable")
                    self.advance_landing(now)
                    return

                if now - self.last_wait_log >= 5.0:
                    self.get_logger().info(
                        "Waiting for fresh map, LiDAR, odometry and status"
                    )
                    self.last_wait_log = now
                return

            x, y, z, yaw = self.get_position()

            if self.execute_mission:
                if not self.allow_vehicle_commands:
                    if now - self.last_wait_log >= 5.0:
                        self.get_logger().warning(
                            "Execution requested but vehicle commands are disabled"
                        )
                        self.last_wait_log = now
                    return

                if self.stage == "WAIT_READY":
                    if self.status_message.armed or self.status_message.flying:
                        self.begin_landing("vehicle_not_disarmed_before_start")
                        self.advance_landing(now)
                        return

                    if self.enable_t3t4_obstacles:
                        if self.obstacle_spawn_error is not None:
                            self.begin_landing(self.obstacle_spawn_error)
                            return

                        if not self.static_obstacle_spawned:
                            if not self.obstacle_spawn_pending:
                                self.request_obstacle_spawn(
                                    "static", 0.57, 2.50
                                )
                            return

                        if time.monotonic() - self.static_obstacle_spawned_at < 6.0:
                            return

                    self.start_execution(x, y, z)
                    return

                if self.stage in startup_stages:
                    self.advance_startup(now, x, y)

                    if self.stage in landing_stages:
                        self.advance_landing(now)
                    return

                if self.stage == "NAVIGATING":
                    self.advance_navigation(now, x, y, yaw)

                    if self.stage in landing_stages:
                        self.advance_landing(now)
                    return

                return

            grid = self.get_grid()
            targets = self.config.absolute_waypoints(x, y)

            self.get_logger().info(
                f"Dry run started at x={x:.2f}, y={y:.2f}"
            )

            current_x = x
            current_y = y
            total_length = 0.0

            for index, target in enumerate(targets, start=1):
                planned = self.planner.plan(
                    grid,
                    current_x,
                    current_y,
                    target[0],
                    target[1],
                )

                if planned is None:
                    self.get_logger().error(
                        f"No path found to waypoint {index}"
                    )
                    self.stage = "DRY_RUN_FAILED"
                    self.dry_run_done = True
                    return

                total_length += planned.path_length_m

                self.get_logger().info(
                    f"Waypoint {index}: "
                    f"path={planned.path_length_m:.2f} m, "
                    f"expanded={planned.expanded_cells}, "
                    f"turns={planned.turns}"
                )

                current_x, current_y = target

            self.get_logger().info(
                f"Dry run successful: {len(targets)} waypoints, "
                f"total planned length={total_length:.2f} m"
            )
            self.stage = "DRY_RUN_DONE"
            self.dry_run_done = True

        except TransformException as error:
            startup_stages_waiting_for_tf = (
                "WAIT_READY",
                "WAIT_PREARM",
                "PREARM_REQUEST",
                "GUIDED",
                "WAIT_GUIDED",
                "ARM",
            )

            vehicle_on_ground = (
                self.status_message is not None
                and not self.status_message.armed
                and not self.status_message.flying
            )

            if (
                self.execute_mission
                and self.allow_vehicle_commands
                and self.stage in startup_stages_waiting_for_tf
                and vehicle_on_ground
            ):
                self.get_logger().warning(
                    f"Waiting for map to base_link transform before takeoff: {error}"
                )
            elif self.execute_mission and self.allow_vehicle_commands:
                self.get_logger().error(
                    f"Required transform unavailable during active mission: {error}"
                )
                self.begin_landing("transform_unavailable")
                self.advance_landing(now)
            else:
                self.get_logger().warning(
                    f"Waiting for map to base_link transform: {error}"
                )

        except Exception as error:
            self.get_logger().error(
                f"Mission tick failed: {error}"
            )

            if self.execute_mission and self.allow_vehicle_commands:
                self.begin_landing("mission_tick_failed")
                self.advance_landing(now)
            else:
                self.stage = "DRY_RUN_FAILED"
                self.dry_run_done = True

def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = MissionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                status = node.status_message
                vehicle_may_be_airborne = (
                    status is not None
                    and (status.armed or status.flying)
                ) or node.takeoff_started > 0 or node.stage in (
                    "ARM",
                    "WAIT_ARMED",
                    "TAKEOFF",
                    "WAIT_FLYING",
                    "NAVIGATING",
                    "LAND_REQUEST",
                    "LANDING_WAIT",
                    "DISARM_REQUEST",
                    "DISARM_WAIT",
                )

                if (
                    vehicle_may_be_airborne
                    and node.execute_mission
                    and node.allow_vehicle_commands
                ):
                    node.begin_landing("shutdown_requested")
                    deadline = time.monotonic() + 180.0

                    while (
                        rclpy.ok()
                        and time.monotonic() < deadline
                        and node.stage not in ("COMPLETED", "ABORTED")
                    ):
                        rclpy.spin_once(node, timeout_sec=0.1)

                    if node.stage not in ("COMPLETED", "ABORTED"):
                        node.get_logger().error(
                            "Landing not confirmed before shutdown timeout"
                        )

                elif status is not None and not status.flying:
                    try:
                        node.send_velocity()
                    except Exception:
                        pass

            node.close_tf_listener()
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
