from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.executors import ExternalShutdownException
import rclpy

from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from ardupilot_msgs.msg import Status


class ReadinessNode(Node):
    def __init__(self):
        super().__init__("readiness_node")

        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )

        self.map_data = None
        self.scan_data = None
        self.odometry_data = None
        self.status_data = None
        self.reported_ready = False

        self.create_subscription(
            OccupancyGrid, "/map", self.map_callback, map_qos
        )
        self.create_subscription(
            LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, "/odometry", self.odometry_callback,
            qos_profile_sensor_data
        )
        self.create_subscription(
            Status, "/ap/v1/status", self.status_callback, 10
        )

        self.create_timer(1.0, self.check_readiness)

        self.get_logger().info("Readiness node started. Waiting for sensor data.")

    def map_callback(self, message):
        self.map_data = message

    def scan_callback(self, message):
        self.scan_data = message

    def odometry_callback(self, message):
        self.odometry_data = message

    def status_callback(self, message):
        self.status_data = message

    def check_readiness(self):
        received = {
            "map": self.map_data is not None,
            "scan": self.scan_data is not None,
            "odometry": self.odometry_data is not None,
            "status": self.status_data is not None,
        }

        if not all(received.values()):
            missing = [name for name, ready in received.items() if not ready]
            self.get_logger().info(
                "Waiting for: " + ", ".join(missing)
            )
            return

        if self.reported_ready:
            return

        map_message = self.map_data
        odometry = self.odometry_data
        status = self.status_data

        self.get_logger().info(
            f"Map received: {map_message.info.width}x"
            f"{map_message.info.height}, "
            f"resolution={map_message.info.resolution:.3f} m"
        )
        self.get_logger().info(
            f"Odometry received: frame={odometry.header.frame_id}, "
            f"position=({odometry.pose.pose.position.x:.2f}, "
            f"{odometry.pose.pose.position.y:.2f}, "
            f"{odometry.pose.pose.position.z:.2f})"
        )
        self.get_logger().info(
            f"LiDAR received: {len(self.scan_data.ranges)} ranges"
        )
        self.get_logger().info(
            f"ArduPilot status: armed={status.armed}, "
            f"flying={status.flying}, mode={status.mode}, "
            f"external_control={status.external_control}, "
            f"failsafe={list(status.failsafe)}"
        )
        self.get_logger().info(
            "All four required data sources are available."
        )

        self.reported_ready = True


def main(args=None):
    rclpy.init(args=args)
    node = ReadinessNode()

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
