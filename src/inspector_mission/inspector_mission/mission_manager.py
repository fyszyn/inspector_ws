"""Mission state machine for the orbital inspection waypoint sequence."""

import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PoseStamped
from inspector_interfaces.msg import MissionCmd
from nav_msgs.msg import Odometry, Path as NavPath
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray
import yaml


class MissionManager(Node):
    """Sequence inspection waypoints and handle mission control commands."""

    def __init__(self):
        """Load waypoints, configure publishers/subscriptions, and publish initial state."""
        super().__init__('mission_manager')
        config_path = (
            Path(get_package_share_directory('inspector_mission'))
            / 'config'
            / 'waypoints.yaml'
        )
        with config_path.open(encoding='utf-8') as config_file:
            config = yaml.safe_load(config_file)

        self.frame_id = str(config.get('frame_id', 'world'))
        self.arrival_radius = float(config.get('arrival_radius_m', 0.15))
        self.arrival_yaw_rad = math.radians(float(config.get('arrival_yaw_deg', 5.0)))
        self.waypoints = {
            int(item['index']): item for item in config['waypoints']
        }
        self.sorted_indices = sorted(self.waypoints.keys())
        self.max_index = self.sorted_indices[-1] if self.sorted_indices else 0

        self.state = 'IDLE'
        self.resume_state = 'IDLE'
        self.waypoint_idx = self.sorted_indices[0] if self.sorted_indices else 0
        self.path_msg = NavPath()
        self.path_msg.header.frame_id = self.frame_id

        self.command_publisher = self.create_publisher(
            MissionCmd, '/mission/state', 10
        )
        self.target_publisher = self.create_publisher(
            PoseStamped, '/mission/target', 10
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray, '/mission/waypoint_markers', 10
        )
        self.path_publisher = self.create_publisher(
            NavPath, '/inspector/path', 10
        )

        estop_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.estop_publisher = self.create_publisher(
            Bool, '/inspector/estop', estop_qos
        )
        self.create_subscription(
            MissionCmd, '/mission/command', self.command_callback, 10
        )
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )

        self.publish_estop(False)
        self.publish_state(reason='boot')
        self.publish_target()
        self.timer = self.create_timer(1.0, self.publish_waypoint_markers)

    def publish_estop(self, active: bool) -> None:
        """Publish latched emergency-stop state."""
        self.estop_publisher.publish(Bool(data=bool(active)))

    def publish_state(self, reason: str = '') -> None:
        """Publish current FSM state on /mission/state."""
        wp = self.waypoints.get(self.waypoint_idx, {})
        msg = MissionCmd()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.cmd = self.state
        msg.actor = 'mission_manager'
        msg.waypoint_idx = int(self.waypoint_idx)
        msg.reason = reason or str(wp.get('target', ''))
        self.command_publisher.publish(msg)

    def publish_target(self) -> None:
        """Publish active waypoint as PoseStamped on /mission/target."""
        waypoint = self.waypoints[self.waypoint_idx]
        x, y, z, yaw = waypoint['pose']
        target = PoseStamped()
        target.header.stamp = self.get_clock().now().to_msg()
        target.header.frame_id = self.frame_id
        target.pose.position.x = float(x)
        target.pose.position.y = float(y)
        target.pose.position.z = float(z)
        target.pose.orientation.z = math.sin(float(yaw) / 2.0)
        target.pose.orientation.w = math.cos(float(yaw) / 2.0)
        self.target_publisher.publish(target)

    def publish_waypoint_markers(self) -> None:
        """Publish waypoint spheres and route line strip for RViz2."""
        now_msg = self.get_clock().now().to_msg()
        markers = MarkerArray()

        route = Marker()
        route.header.stamp = now_msg
        route.header.frame_id = self.frame_id
        route.ns = 'waypoint_route'
        route.id = 0
        route.type = Marker.LINE_STRIP
        route.action = Marker.ADD
        route.scale.x = 0.03
        route.color.r, route.color.g, route.color.b, route.color.a = (0.3, 0.75, 1.0, 0.6)
        route.pose.orientation.w = 1.0

        for idx in self.sorted_indices:
            wp = self.waypoints[idx]
            x, y, z, _yaw = [float(v) for v in wp['pose']]
            route.points.append(Point(x=x, y=y, z=z))

            m = Marker()
            m.header.stamp = now_msg
            m.header.frame_id = self.frame_id
            m.ns = 'waypoints'
            m.id = idx + 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = x
            m.pose.position.y = y
            m.pose.position.z = z
            m.pose.orientation.w = 1.0
            is_active = idx == self.waypoint_idx
            diam = 0.22 if is_active else 0.14
            m.scale.x = diam
            m.scale.y = diam
            m.scale.z = diam
            if is_active:
                m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.45, 0.05, 0.95)
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = (0.2, 0.85, 0.95, 0.7)
            markers.markers.append(m)

        markers.markers.append(route)
        self.marker_publisher.publish(markers)

    def set_state(self, state: str, update_target: bool = True, reason: str = '') -> None:
        """Update FSM state and broadcast state + target."""
        self.state = state
        self.publish_state(reason=reason)
        if update_target:
            self.publish_target()

    def command_callback(self, message: MissionCmd) -> None:
        """Handle mission commands from /mission/command."""
        command = message.cmd.strip().upper()
        if command in {'START', 'BEGIN'} and self.state in {'IDLE', 'DOCKED'}:
            self.waypoint_idx = 1 if 1 in self.waypoints else self.sorted_indices[0]
            self.set_state('UNDOCK', reason=message.reason or 'mission_start')
        elif command == 'PAUSE' and self.state in {
            'UNDOCK', 'INSPECT', 'RETURN', 'MANUAL'
        }:
            self.resume_state = self.state
            self.set_state('PAUSED', update_target=False, reason=message.reason or 'paused')
        elif command == 'RESUME' and self.state == 'PAUSED':
            self.set_state(self.resume_state, reason=message.reason or 'resumed')
        elif command == 'RESUME' and self.state == 'EMERGENCY_STOP':
            self.publish_estop(False)
            next_state = (
                self.resume_state
                if self.resume_state in {'UNDOCK', 'INSPECT', 'RETURN', 'MANUAL'}
                else 'IDLE'
            )
            self.set_state(next_state, reason=message.reason or 'estop_resumed')
        elif command == 'RESUME' and self.state in {'IDLE', 'DOCKED'}:
            self.waypoint_idx = 1 if 1 in self.waypoints else self.sorted_indices[0]
            self.set_state('UNDOCK', reason=message.reason or 'mission_resumed')
        elif command in {'E_STOP', 'EMERGENCY_STOP', 'ESTOP'}:
            if self.state != 'EMERGENCY_STOP':
                self.resume_state = self.state
            self.publish_estop(True)
            self.set_state(
                'EMERGENCY_STOP',
                update_target=False,
                reason=message.reason or 'estop_triggered',
            )
        elif command == 'RESET' and self.state == 'EMERGENCY_STOP':
            self.publish_estop(False)
            self.waypoint_idx = 0
            self.set_state('IDLE', reason=message.reason or 'estop_reset')
        elif command in {'MANUAL', 'GOTO'} and self.state != 'EMERGENCY_STOP':
            self.waypoint_idx = self._valid_waypoint(message.waypoint_idx)
            self.set_state('MANUAL', reason=message.reason or 'manual_override')
        elif command in {'RETURN', 'RETURN_HOME', 'DOCK'} and self.state not in {
            'EMERGENCY_STOP', 'PAUSED'
        }:
            self.waypoint_idx = 0
            self.set_state('RETURN', reason=message.reason or 'return_to_dock')
        elif command == 'SKIP_WAYPOINT' and self.state not in {'EMERGENCY_STOP', 'PAUSED'}:
            if self.waypoint_idx < self.max_index:
                self.waypoint_idx += 1
                self.set_state('INSPECT', reason=message.reason or 'skip_waypoint')
            else:
                self.waypoint_idx = 0
                self.set_state('RETURN', reason=message.reason or 'skip_to_return')
        elif command == 'SET_WAYPOINT' and self.state != 'EMERGENCY_STOP':
            self.waypoint_idx = self._valid_waypoint(message.waypoint_idx)
            self.publish_state(reason=message.reason or 'set_waypoint')
            self.publish_target()
        else:
            self.get_logger().warning(
                f'Ignored command {message.cmd!r} in state {self.state}'
            )

    def _valid_waypoint(self, index: int) -> int:
        if index not in self.waypoints:
            self.get_logger().warning(
                f'Waypoint {index} not configured; holding {self.waypoint_idx}'
            )
            return self.waypoint_idx
        return index

    @staticmethod
    def _yaw_from_quat(q) -> float:
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def odom_callback(self, message: Odometry) -> None:
        """Record trajectory path and advance route upon waypoint arrival."""
        ps = PoseStamped()
        ps.header = message.header
        ps.header.frame_id = self.frame_id
        ps.pose = message.pose.pose
        if not self.path_msg.poses or (
            math.dist(
                (ps.pose.position.x, ps.pose.position.y, ps.pose.position.z),
                (
                    self.path_msg.poses[-1].pose.position.x,
                    self.path_msg.poses[-1].pose.position.y,
                    self.path_msg.poses[-1].pose.position.z,
                ),
            )
            >= 0.05
        ):
            self.path_msg.header.stamp = message.header.stamp
            self.path_msg.poses.append(ps)
            if len(self.path_msg.poses) > 1500:
                self.path_msg.poses = self.path_msg.poses[-1500:]
            self.path_publisher.publish(self.path_msg)

        if self.state not in {'UNDOCK', 'INSPECT', 'RETURN'}:
            return

        target = self.waypoints[self.waypoint_idx]['pose']
        pos = message.pose.pose.position
        dist_err = math.sqrt(
            (float(target[0]) - pos.x) ** 2
            + (float(target[1]) - pos.y) ** 2
            + (float(target[2]) - pos.z) ** 2
        )
        curr_yaw = self._yaw_from_quat(message.pose.pose.orientation)
        yaw_err = abs(math.atan2(
            math.sin(float(target[3]) - curr_yaw),
            math.cos(float(target[3]) - curr_yaw),
        ))
        if dist_err > self.arrival_radius or yaw_err > self.arrival_yaw_rad:
            return

        self.get_logger().info(
            f'Arrived WP {self.waypoint_idx} ({self.waypoints[self.waypoint_idx]["name"]}): '
            f'pos_err={dist_err:.3f} m, yaw_err={math.degrees(yaw_err):.2f} deg'
        )
        if self.state == 'RETURN':
            self.set_state('DOCKED', reason='docked')
        elif self.waypoint_idx < self.max_index:
            self.waypoint_idx += 1
            self.set_state('INSPECT')
        else:
            self.waypoint_idx = 0
            self.set_state('RETURN', reason='lap_complete')


def main(args=None):
    """Run the mission manager."""
    rclpy.init(args=args)
    node = MissionManager()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
