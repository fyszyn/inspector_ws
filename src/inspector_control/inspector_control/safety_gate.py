"""Safety gate priority mux with latched E-stop, thruster clamp, and min impulse."""

import math
import time

from geometry_msgs.msg import Twist, Wrench
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool

from inspector_control.quaternion_utils import rotate_vector_inverse


class SafetyGate(Node):
    """Arbitrate P0 E-stop > P1 Manual > P2 PID > P3 Mission with +-10 N clamp."""

    def __init__(self):
        """Initialize subscriptions, latched E-stop QoS, and 50 Hz output timer."""
        super().__init__('safety_gate')
        self.declare_parameter('max_force_n', 10.0)
        self.declare_parameter('max_torque_nm', 2.0)
        self.declare_parameter('min_impulse_ns', 0.05)
        self.declare_parameter('rate_hz', 50.0)
        self.declare_parameter('command_timeout_s', 0.5)
        self.declare_parameter('estop_retro_brake', True)
        self.declare_parameter('estop_stop_vel_mps', 0.015)
        self.declare_parameter('estop_brake_gain', 35.0)

        self.estopped = False
        self.estop_halted = False
        self.start_wall = time.monotonic()

        self.manual_cmd = None
        self.manual_time = -1.0
        self.pid_cmd = None
        self.pid_time = -1.0
        self.mission_cmd = None
        self.mission_time = -1.0

        self.odom = None
        self.imu = None
        self.prev_pos = None
        self.prev_odom_t = None
        self.vel_world = (0.0, 0.0, 0.0)
        self.impulse_acc = [0.0, 0.0, 0.0]

        estop_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.cmd_pub = self.create_publisher(
            Wrench, '/inspector/thruster_cmd', 10
        )

        self.create_subscription(
            Bool, '/inspector/estop', self.estop_callback, estop_qos
        )
        self.create_subscription(
            Wrench, '/inspector/manual/wrench', self.manual_wrench_cb, 10
        )
        self.create_subscription(
            Twist, '/inspector/manual/cmd_vel', self.manual_twist_cb, 10
        )
        self.create_subscription(
            Wrench, '/inspector/pid/wrench', self.pid_wrench_cb, 10
        )
        self.create_subscription(
            Wrench, '/inspector/mission/wrench', self.mission_wrench_cb, 10
        )
        self.create_subscription(
            Twist, '/inspector/cmd_vel', self.mission_twist_cb, 10
        )
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )
        self.create_subscription(
            Imu, '/inspector/imu', self.imu_callback, qos_profile_sensor_data
        )

        rate_hz = max(10.0, float(self.get_parameter('rate_hz').value))
        self.dt = 1.0 / rate_hz
        self.timer = self.create_timer(self.dt, self.mux_step)

    def _now_seconds(self) -> float:
        """Return simulation time in seconds with monotonic fallback."""
        ros_s = self.get_clock().now().nanoseconds * 1e-9
        return ros_s if ros_s > 0.0 else (time.monotonic() - self.start_wall)

    @staticmethod
    def _twist_to_wrench(msg: Twist) -> Wrench:
        out = Wrench()
        out.force.x = float(msg.linear.x) * 12.0
        out.force.y = float(msg.linear.y) * 12.0
        out.force.z = float(msg.linear.z) * 12.0
        out.torque.x = float(msg.angular.x) * 1.5
        out.torque.y = float(msg.angular.y) * 1.5
        out.torque.z = float(msg.angular.z) * 1.5
        return out

    def estop_callback(self, message: Bool) -> None:
        """Latch transient_local E-stop and clear halt state on release."""
        new_state = bool(message.data)
        if new_state and not self.estopped:
            self.estop_halted = False
            self.impulse_acc = [0.0, 0.0, 0.0]
            self.cmd_pub.publish(self._compute_estop_wrench())
        elif not new_state:
            self.estop_halted = False
        self.estopped = new_state

    def manual_wrench_cb(self, message: Wrench) -> None:
        """Record P1 manual wrench command."""
        self.manual_cmd = message
        self.manual_time = self._now_seconds()

    def manual_twist_cb(self, message: Twist) -> None:
        """Record P1 manual twist override."""
        self.manual_cmd = self._twist_to_wrench(message)
        self.manual_time = self._now_seconds()

    def pid_wrench_cb(self, message: Wrench) -> None:
        """Record P2 PID station-keep/waypoint wrench."""
        self.pid_cmd = message
        self.pid_time = self._now_seconds()

    def mission_wrench_cb(self, message: Wrench) -> None:
        """Record P3 mission FSM wrench."""
        self.mission_cmd = message
        self.mission_time = self._now_seconds()

    def mission_twist_cb(self, message: Twist) -> None:
        """Record P3 mission FSM twist fallback."""
        if self.pid_cmd is None or (self._now_seconds() - self.pid_time) > 0.5:
            self.mission_cmd = self._twist_to_wrench(message)
            self.mission_time = self._now_seconds()

    def odom_callback(self, message: Odometry) -> None:
        """Estimate world linear velocity for retro-braking during E-stop."""
        now_s = self._now_seconds()
        pos = message.pose.pose.position
        curr_pos = (float(pos.x), float(pos.y), float(pos.z))
        if self.prev_pos is not None and self.prev_odom_t is not None:
            dt = now_s - self.prev_odom_t
            if 1e-4 < dt < 0.5:
                self.vel_world = (
                    (curr_pos[0] - self.prev_pos[0]) / dt,
                    (curr_pos[1] - self.prev_pos[1]) / dt,
                    (curr_pos[2] - self.prev_pos[2]) / dt,
                )
        self.prev_pos = curr_pos
        self.prev_odom_t = now_s
        self.odom = message

    def imu_callback(self, message: Imu) -> None:
        """Store latest IMU angular velocity."""
        self.imu = message

    @staticmethod
    def _clamp(val: float, limit: float) -> float:
        return max(-limit, min(limit, val))

    def _compute_estop_wrench(self) -> Wrench:
        """Return zero thrust once halted, or bounded retro-brake until stopped."""
        out = Wrench()
        if not bool(self.get_parameter('estop_retro_brake').value) or self.odom is None:
            return out
        if self.estop_halted:
            return out

        speed = math.sqrt(
            self.vel_world[0] ** 2
            + self.vel_world[1] ** 2
            + self.vel_world[2] ** 2
        )
        stop_v = float(self.get_parameter('estop_stop_vel_mps').value)
        if speed <= stop_v:
            self.estop_halted = True
            return out

        ori = self.odom.pose.pose.orientation
        q_curr = (float(ori.x), float(ori.y), float(ori.z), float(ori.w))
        v_body = rotate_vector_inverse(self.vel_world, q_curr)
        gain = float(self.get_parameter('estop_brake_gain').value)
        max_f = float(self.get_parameter('max_force_n').value)

        # Opposing retro-brake force scaled up to max_force_n
        raw_fx = -gain * v_body[0]
        raw_fy = -gain * v_body[1]
        raw_fz = -gain * v_body[2]
        mag = math.sqrt(raw_fx * raw_fx + raw_fy * raw_fy + raw_fz * raw_fz)
        if mag > max_f and mag > 1e-6:
            scale = max_f / mag
            raw_fx, raw_fy, raw_fz = raw_fx * scale, raw_fy * scale, raw_fz * scale

        out.force.x = self._clamp(raw_fx, max_f)
        out.force.y = self._clamp(raw_fy, max_f)
        out.force.z = self._clamp(raw_fz, max_f)

        if self.imu is not None:
            max_tau = float(self.get_parameter('max_torque_nm').value)
            out.torque.x = self._clamp(-2.0 * float(self.imu.angular_velocity.x), max_tau)
            out.torque.y = self._clamp(-2.0 * float(self.imu.angular_velocity.y), max_tau)
            out.torque.z = self._clamp(-2.0 * float(self.imu.angular_velocity.z), max_tau)
        return out

    def _apply_allocator_limits(self, cmd: Wrench) -> Wrench:
        """Clamp to +-10 N and enforce minimum impulse bit (0.05 N*s)."""
        max_f = float(self.get_parameter('max_force_n').value)
        max_tau = float(self.get_parameter('max_torque_nm').value)
        min_imp = float(self.get_parameter('min_impulse_ns').value)

        forces = [
            self._clamp(float(cmd.force.x), max_f),
            self._clamp(float(cmd.force.y), max_f),
            self._clamp(float(cmd.force.z), max_f),
        ]

        if min_imp > 0.0 and self.dt > 0.0:
            min_pulse_f = min(max_f, min_imp / self.dt)
            for i in range(3):
                f_val = forces[i]
                if 0.0 < abs(f_val) < min_pulse_f:
                    self.impulse_acc[i] += f_val * self.dt
                    if abs(self.impulse_acc[i]) >= min_imp:
                        sign = 1.0 if self.impulse_acc[i] > 0.0 else -1.0
                        forces[i] = sign * min_pulse_f
                        self.impulse_acc[i] -= sign * min_imp
                    else:
                        forces[i] = 0.0
                else:
                    self.impulse_acc[i] = 0.0

        out = Wrench()
        out.force.x = forces[0]
        out.force.y = forces[1]
        out.force.z = forces[2]
        out.torque.x = self._clamp(float(cmd.torque.x), max_tau)
        out.torque.y = self._clamp(float(cmd.torque.y), max_tau)
        out.torque.z = self._clamp(float(cmd.torque.z), max_tau)
        return out

    def mux_step(self) -> None:
        """Select highest-priority active command and publish clamped Wrench."""
        if self.estopped:
            self.cmd_pub.publish(self._compute_estop_wrench())
            return

        now_s = self._now_seconds()
        timeout = float(self.get_parameter('command_timeout_s').value)

        selected = None
        if self.manual_cmd is not None and (now_s - self.manual_time) <= timeout:
            selected = self.manual_cmd
        elif self.pid_cmd is not None and (now_s - self.pid_time) <= timeout:
            selected = self.pid_cmd
        elif self.mission_cmd is not None and (now_s - self.mission_time) <= timeout:
            selected = self.mission_cmd

        if selected is None:
            self.cmd_pub.publish(Wrench())
            return
        self.cmd_pub.publish(self._apply_allocator_limits(selected))


def main(args=None):
    """Run the safety gate priority mux."""
    rclpy.init(args=args)
    node = SafetyGate()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
