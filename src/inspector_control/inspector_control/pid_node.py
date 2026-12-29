"""6-DOF zero-gravity PID controller producing body-frame thruster wrenches."""

import time

from geometry_msgs.msg import PoseStamped, Twist, Wrench
from inspector_interfaces.msg import MissionCmd
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from inspector_control.quaternion_utils import (
    quat_error_body,
    rotate_vector_inverse,
)


class PidController(Node):
    """Compute bounded body-frame force and torque toward mission waypoints."""

    ACTIVE_STATES = {'UNDOCK', 'INSPECT', 'RETURN', 'MANUAL'}

    def __init__(self):
        """Initialize PID gains, subscriptions, publishers, and control timer."""
        super().__init__('pid_controller')
        self.declare_parameter('linear_kp', 4.5)
        self.declare_parameter('linear_ki', 0.05)
        self.declare_parameter('linear_kd', 15.0)
        self.declare_parameter('angular_kp', 1.6)
        self.declare_parameter('angular_kd', 1.6)
        self.declare_parameter('max_force_n', 10.0)
        self.declare_parameter('max_torque_nm', 2.0)
        self.declare_parameter('integral_limit', 5.0)
        self.declare_parameter('control_rate_hz', 25.0)
        self.declare_parameter('publish_cmd_vel', True)

        self.target = None
        self.odom = None
        self.imu = None
        self.mission_state = 'IDLE'
        self.integral_world = [0.0, 0.0, 0.0]
        self.prev_pos = None
        self.prev_time_s = None
        self.start_wall = time.monotonic()

        self.wrench_pub = self.create_publisher(
            Wrench, '/inspector/pid/wrench', 10
        )
        self.cmd_vel_pub = self.create_publisher(
            Twist, '/inspector/cmd_vel', 10
        )
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )
        self.create_subscription(
            Imu, '/inspector/imu', self.imu_callback, qos_profile_sensor_data
        )
        self.create_subscription(
            PoseStamped, '/mission/target', self.target_callback, 10
        )
        self.create_subscription(
            MissionCmd, '/mission/state', self.state_callback, 10
        )

        rate_hz = max(5.0, float(self.get_parameter('control_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self.control_step)

    def _now_seconds(self) -> float:
        """Return simulation time in seconds with monotonic fallback."""
        ros_s = self.get_clock().now().nanoseconds * 1e-9
        return ros_s if ros_s > 0.0 else (time.monotonic() - self.start_wall)

    def odom_callback(self, message: Odometry) -> None:
        """Store latest odometry pose."""
        self.odom = message

    def imu_callback(self, message: Imu) -> None:
        """Store latest IMU angular velocity and orientation."""
        self.imu = message

    def target_callback(self, message: PoseStamped) -> None:
        """Store new mission waypoint target and reset integrator."""
        self.target = message
        self.integral_world = [0.0, 0.0, 0.0]

    def state_callback(self, message: MissionCmd) -> None:
        """Track FSM state and hold pose when paused."""
        new_state = message.cmd.strip().upper()
        if new_state == 'PAUSED' and self.mission_state != 'PAUSED' and self.odom is not None:
            hold = PoseStamped()
            hold.header = self.odom.header
            hold.pose = self.odom.pose.pose
            self.target = hold
            self.integral_world = [0.0, 0.0, 0.0]
        self.mission_state = new_state
        if self.mission_state not in self.ACTIVE_STATES and self.mission_state != 'PAUSED':
            self.integral_world = [0.0, 0.0, 0.0]

    @staticmethod
    def _clamp(val: float, limit: float) -> float:
        return max(-limit, min(limit, val))

    def control_step(self) -> None:
        """Compute body-frame PID wrench and optional kinematic Twist."""
        wrench = Wrench()
        twist = Twist()
        active = self.mission_state in self.ACTIVE_STATES or self.mission_state == 'PAUSED'
        if not active or self.target is None or self.odom is None:
            self.wrench_pub.publish(wrench)
            if bool(self.get_parameter('publish_cmd_vel').value):
                self.cmd_vel_pub.publish(twist)
            return

        now_s = self._now_seconds()
        pose = self.odom.pose.pose
        pos = (float(pose.position.x), float(pose.position.y), float(pose.position.z))
        q_curr = (
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
            float(pose.orientation.w),
        )

        # Estimate world-frame linear velocity reliably from differentiated pose
        if self.prev_pos is not None and self.prev_time_s is not None:
            dt = now_s - self.prev_time_s
            if 1e-4 < dt < 0.5:
                vel_world = (
                    (pos[0] - self.prev_pos[0]) / dt,
                    (pos[1] - self.prev_pos[1]) / dt,
                    (pos[2] - self.prev_pos[2]) / dt,
                )
            else:
                vel_world = (0.0, 0.0, 0.0)
                dt = 0.04
        else:
            vel_world = (0.0, 0.0, 0.0)
            dt = 0.04

        self.prev_pos = pos
        self.prev_time_s = now_s

        tgt = self.target.pose
        err_world = (
            float(tgt.position.x) - pos[0],
            float(tgt.position.y) - pos[1],
            float(tgt.position.z) - pos[2],
        )

        int_lim = float(self.get_parameter('integral_limit').value)
        for i in range(3):
            self.integral_world[i] = self._clamp(
                self.integral_world[i] + err_world[i] * dt, int_lim
            )

        kp = float(self.get_parameter('linear_kp').value)
        ki = float(self.get_parameter('linear_ki').value)
        kd = float(self.get_parameter('linear_kd').value)

        f_world = (
            kp * err_world[0] + ki * self.integral_world[0] - kd * vel_world[0],
            kp * err_world[1] + ki * self.integral_world[1] - kd * vel_world[1],
            kp * err_world[2] + ki * self.integral_world[2] - kd * vel_world[2],
        )
        f_body = rotate_vector_inverse(f_world, q_curr)

        max_f = float(self.get_parameter('max_force_n').value)
        wrench.force.x = self._clamp(f_body[0], max_f)
        wrench.force.y = self._clamp(f_body[1], max_f)
        wrench.force.z = self._clamp(f_body[2], max_f)

        q_tgt = (
            float(tgt.orientation.x),
            float(tgt.orientation.y),
            float(tgt.orientation.z),
            float(tgt.orientation.w),
        )
        err_rot_body = quat_error_body(q_curr, q_tgt)
        if self.imu is not None:
            omega_body = (
                float(self.imu.angular_velocity.x),
                float(self.imu.angular_velocity.y),
                float(self.imu.angular_velocity.z),
            )
        else:
            omega_body = (
                float(self.odom.twist.twist.angular.x),
                float(self.odom.twist.twist.angular.y),
                float(self.odom.twist.twist.angular.z),
            )

        ang_kp = float(self.get_parameter('angular_kp').value)
        ang_kd = float(self.get_parameter('angular_kd').value)
        max_tau = float(self.get_parameter('max_torque_nm').value)
        wrench.torque.x = self._clamp(ang_kp * err_rot_body[0] - ang_kd * omega_body[0], max_tau)
        wrench.torque.y = self._clamp(ang_kp * err_rot_body[1] - ang_kd * omega_body[1], max_tau)
        wrench.torque.z = self._clamp(ang_kp * err_rot_body[2] - ang_kd * omega_body[2], max_tau)

        self.wrench_pub.publish(wrench)

        if bool(self.get_parameter('publish_cmd_vel').value):
            err_body = rotate_vector_inverse(err_world, q_curr)
            twist.linear.x = self._clamp(0.6 * err_body[0], 0.45)
            twist.linear.y = self._clamp(0.6 * err_body[1], 0.45)
            twist.linear.z = self._clamp(0.6 * err_body[2], 0.45)
            twist.angular.x = self._clamp(0.8 * err_rot_body[0], 0.5)
            twist.angular.y = self._clamp(0.8 * err_rot_body[1], 0.5)
            twist.angular.z = self._clamp(0.8 * err_rot_body[2], 0.5)
            self.cmd_vel_pub.publish(twist)


def main(args=None):
    """Run the 6-DOF PID controller node."""
    rclpy.init(args=args)
    node = PidController()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
