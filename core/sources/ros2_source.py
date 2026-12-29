"""ROS 2 Humble Gazebo SensorSource plug-in for the unchanged Task 1 dashboard."""

from __future__ import annotations

import base64
from collections import deque
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Deque, Dict, Iterator, List, Optional

import cv2
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Wrench
from inspector_interfaces.msg import CommsLink, Finding, MissionCmd, Radiation
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import BatteryState, Image, Imu, LaserScan, Range
from std_msgs.msg import Bool
import yaml

from core.sources.base import SensorSource

_IMAGE_FORMATS = {
    'rgb8': (np.uint8, 3),
    'bgr8': (np.uint8, 3),
    'rgba8': (np.uint8, 4),
    'bgra8': (np.uint8, 4),
    'mono8': (np.uint8, 1),
    '8uc1': (np.uint8, 1),
    'mono16': (np.uint16, 1),
    '16uc1': (np.uint16, 1),
    '32fc1': (np.float32, 1),
}

_TOPIC_TO_UI_SENSOR = {
    '/inspector/rgb/image_raw': 'rgb',
    '/inspector/thermal/image_raw': 'therm',
    '/inspector/thermal/image_color': 'therm',
    '/inspector/depth/image_raw': 'depth',
    '/inspector/depth/image_color': 'depth',
    '/inspector/imu': 'imu',
    '/inspector/battery': 'battery',
    '/inspector/range_scan': 'range',
    '/inspector/range': 'range',
    '/inspector/radiation': 'rad',
    '/inspector/comms': 'comms',
}

_SEVERITY_INT_TO_STR = {
    1: 'LOW',
    2: 'MEDIUM',
    3: 'HIGH',
    4: 'CRITICAL',
}

_SEVERITY_SCORE_DEFAULT = {
    'LOW': 35.0,
    'MEDIUM': 55.0,
    'HIGH': 78.0,
    'CRITICAL': 92.0,
}

_ALERT_INT_TO_STR = {
    0: 'OK',
    1: 'WARN',
    2: 'CRIT',
}


def _decode_ros_image(message: Image) -> np.ndarray:
    """Decode ROS Image message to numpy array without cv_bridge ABI coupling."""
    enc = message.encoding.lower()
    if enc not in _IMAGE_FORMATS:
        raise KeyError(f'Unsupported encoding {message.encoding!r}')
    dtype, channels = _IMAGE_FORMATS[enc]
    dtype_obj = np.dtype(dtype)
    if getattr(message, 'is_bigendian', 0):
        dtype_obj = dtype_obj.newbyteorder('>')
    bpp = dtype_obj.itemsize * channels
    row_size = message.width * bpp
    if message.step < row_size or len(message.data) < message.step * message.height:
        raise ValueError('Image buffer shorter than declared dimensions')
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(
        message.height, message.step
    )[:, :row_size]
    arr = rows.copy().view(dtype_obj).reshape(
        message.height, message.width, channels
    )
    return arr[:, :, 0] if channels == 1 else arr


def _encode_bgr_jpeg(bgr: np.ndarray, quality: int = 80) -> Optional[bytes]:
    """JPEG-encode a BGR uint8 frame."""
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def _rpy_from_quat(qx: float, qy: float, qz: float, qw: float) -> List[float]:
    """Convert quaternion to [roll, pitch, yaw] in radians."""
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr, cosr)

    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)

    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny, cosy)
    return [round(roll, 4), round(pitch, 4), round(yaw, 4)]


def _map_panel_id(raw_panel: str, kind: str, xyz: List[float]) -> str:
    """Map Gazebo panel/waypoint strings to UI PanelId enum values."""
    upper = (raw_panel or '').upper()
    if 'PORT' in upper or 'LEFT' in upper or xyz[1] < -0.9:
        return 'PANEL_PORT_A'
    if 'STBD' in upper or 'RIGHT' in upper or xyz[1] > 0.9:
        return 'PANEL_STBD_B'
    if 'RAD' in upper or 'DENT' in kind.lower():
        return 'RAD_1'
    return 'CORE_BUS'


class _Ros2BridgeNode(Node):
    """Internal rclpy Node running inside the Ros2Source daemon executor thread."""

    def __init__(self, owner: 'Ros2Source', context: Context) -> None:
        super().__init__(
            'task1_ros2_source',
            context=context,
            parameter_overrides=[Parameter('use_sim_time', value=True)],
        )
        self._owner = owner

        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        findings_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        estop_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.cmd_pub = self.create_publisher(MissionCmd, '/mission/command', reliable)
        self.estop_pub = self.create_publisher(Bool, '/inspector/estop', estop_qos)

        self.create_subscription(
            Image, '/inspector/rgb/image_raw', self._on_rgb, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, '/inspector/thermal/image_color', self._on_thermal_color, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, '/inspector/thermal/image_raw', self._on_thermal_raw, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, '/inspector/depth/image_color', self._on_depth_color, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, '/inspector/depth/image_raw', self._on_depth_raw, qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, '/inspector/odom', self._on_odom, reliable
        )
        self.create_subscription(
            Imu, '/inspector/imu', self._on_imu, qos_profile_sensor_data
        )
        self.create_subscription(
            Range, '/inspector/range', self._on_range, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, '/inspector/range_scan', self._on_range_scan, qos_profile_sensor_data
        )
        self.create_subscription(
            Wrench, '/inspector/thruster_cmd', self._on_thruster, reliable
        )
        self.create_subscription(
            BatteryState, '/inspector/battery', self._on_battery, qos_profile_sensor_data
        )
        self.create_subscription(
            Radiation, '/inspector/radiation', self._on_radiation, reliable
        )
        self.create_subscription(
            CommsLink, '/inspector/comms', self._on_comms, reliable
        )
        self.create_subscription(
            DiagnosticArray, '/inspector/health', self._on_health, reliable
        )
        self.create_subscription(
            Finding, '/inspector/findings', self._on_finding, findings_qos
        )
        self.create_subscription(
            MissionCmd, '/mission/state', self._on_mission_state, reliable
        )
        self.create_subscription(
            Clock, '/clock', self._on_clock, qos_profile_sensor_data
        )

    def _on_rgb(self, msg: Image) -> None:
        try:
            arr = _decode_ros_image(msg)
            enc = msg.encoding.lower()
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else arr[:, :, :3]
            jpeg = _encode_bgr_jpeg(bgr, self._owner.jpeg_quality)
            if jpeg is not None:
                self._owner._update_frame('rgb', jpeg)
        except Exception:
            pass

    def _on_thermal_color(self, msg: Image) -> None:
        try:
            arr = _decode_ros_image(msg)
            enc = msg.encoding.lower()
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else arr[:, :, :3]
            jpeg = _encode_bgr_jpeg(bgr, self._owner.jpeg_quality)
            if jpeg is not None:
                self._owner._update_frame('thermal', jpeg, from_colorizer=True)
        except Exception:
            pass

    def _on_thermal_raw(self, msg: Image) -> None:
        if self._owner.has_colorizer_frame('thermal'):
            return
        try:
            raw = _decode_ros_image(msg).astype(np.float32) * 0.01
            norm = np.clip((raw - 240.0) / 180.0, 0.0, 1.0)
            bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
            jpeg = _encode_bgr_jpeg(bgr, self._owner.jpeg_quality)
            if jpeg is not None:
                self._owner._update_frame('thermal', jpeg, from_colorizer=False)
        except Exception:
            pass

    def _on_depth_color(self, msg: Image) -> None:
        try:
            arr = _decode_ros_image(msg)
            enc = msg.encoding.lower()
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else arr[:, :, :3]
            jpeg = _encode_bgr_jpeg(bgr, self._owner.jpeg_quality)
            if jpeg is not None:
                self._owner._update_frame('depth', jpeg, from_colorizer=True)
        except Exception:
            pass

    def _on_depth_raw(self, msg: Image) -> None:
        if self._owner.has_colorizer_frame('depth'):
            return
        try:
            depth = _decode_ros_image(msg).astype(np.float32)
            valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 12.0)
            clamped = np.where(valid, depth, 0.2)
            norm = np.clip((clamped - 0.2) / 11.8, 0.0, 1.0)
            bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
            bgr[~valid] = 0
            jpeg = _encode_bgr_jpeg(bgr, self._owner.jpeg_quality)
            if jpeg is not None:
                self._owner._update_frame('depth', jpeg, from_colorizer=False)
        except Exception:
            pass

    def _on_odom(self, msg: Odometry) -> None:
        self._owner._update_odom(msg)

    def _on_imu(self, msg: Imu) -> None:
        self._owner._update_imu(msg)

    def _on_range(self, msg: Range) -> None:
        self._owner._update_range(
            float(msg.range), float(msg.min_range), float(msg.max_range)
        )

    def _on_range_scan(self, msg: LaserScan) -> None:
        if msg.ranges:
            self._owner._update_range(
                float(msg.ranges[0]), float(msg.range_min), float(msg.range_max)
            )

    def _on_thruster(self, msg: Wrench) -> None:
        self._owner._update_thruster(msg)

    def _on_battery(self, msg: BatteryState) -> None:
        self._owner._update_battery(msg)

    def _on_radiation(self, msg: Radiation) -> None:
        self._owner._update_radiation(msg)

    def _on_comms(self, msg: CommsLink) -> None:
        self._owner._update_comms(msg)

    def _on_health(self, msg: DiagnosticArray) -> None:
        self._owner._update_health(msg)

    def _on_finding(self, msg: Finding) -> None:
        self._owner._update_finding(msg)

    def _on_mission_state(self, msg: MissionCmd) -> None:
        self._owner._update_mission_state(msg)

    def _on_clock(self, msg: Clock) -> None:
        self._owner._update_clock(msg)


class Ros2Source(SensorSource):
    """Task 1 SensorSource backed by live ROS 2 Humble Gazebo Fortress topics."""

    source_name = 'gazebo'
    badge = 'GAZEBO'

    def __init__(
        self,
        robot_mass_kg: float = 12.0,
        inertia_diag: tuple = (0.36, 0.36, 0.41),
        jpeg_quality: int = 80,
        sse_queue_size: int = 32,
        manifest_path: Optional[str] = None,
    ) -> None:
        """Initialize thread-safe state stores without blocking FastAPI loop."""
        self.robot_mass_kg = float(robot_mass_kg)
        self.inertia_diag = tuple(float(v) for v in inertia_diag)
        self.jpeg_quality = int(jpeg_quality)
        self._sse_queue_size = int(sse_queue_size)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._context: Optional[Context] = None
        self._executor: Optional[MultiThreadedExecutor] = None
        self._node: Optional[_Ros2BridgeNode] = None

        self._frames: Dict[str, Optional[bytes]] = {
            'rgb': None,
            'thermal': None,
            'depth': None,
        }
        self._colorizer_seen: Dict[str, float] = {}
        self._sse_subscribers: List[queue.Queue] = []

        self._sim_time_s: float = 0.0
        self._rtf: float = 0.0
        self._last_clock_sim: Optional[float] = None
        self._last_clock_wall: Optional[float] = None

        self._pose: List[float] = [4.0, 0.0, 0.0]
        self._quat: List[float] = [0.0, 0.0, 1.0, 0.0]
        self._prev_pose: Optional[List[float]] = None
        self._prev_odom_t: Optional[float] = None
        self._vel_vec: List[float] = [0.0, 0.0, 0.0]
        self._speed_mps: float = 0.0

        self._rpy: List[float] = [0.0, 0.0, math.pi]
        self._omega_vec: List[float] = [0.0, 0.0, 0.0]
        self._accel_vec: List[float] = [0.0, 0.0, 0.0]
        self._angular_momentum_nms: float = 0.0

        self._range_state: Dict[str, float] = {
            'min_m': 0.15,
            'max_m': 10.0,
            'distance_m': 10.0,
        }

        self._thruster_wrench: List[float] = [0.0] * 6
        self._active_thrust_n: float = 0.0
        self._delta_v_mps: float = 0.0
        self._last_thruster_t: Optional[float] = None

        self._battery_voltage: float = 24.0
        self._battery_pct: float = 100.0
        self._battery_current_a: float = -0.75
        self._battery_temp_c: float = 24.0

        self._radiation: Dict[str, Any] = {'usv_per_hr': 0.0, 'alert_level': 0}
        self._comms: Dict[str, Any] = {
            'rssi_dbm': -60.0,
            'packet_loss_pct': 0.0,
            'link_ok': True,
            'los_blocked': False,
        }
        self._health: Dict[str, Any] = {'status': 'unknown', 'sensors': {}}
        self._ui_sensors: Dict[str, str] = {
            'rgb': 'offline',
            'therm': 'offline',
            'depth': 'offline',
            'imu': 'offline',
            'battery': 'offline',
            'range': 'offline',
            'rad': 'offline',
            'comms': 'offline',
        }
        self._mission: Dict[str, Any] = {
            'state': 'IDLE',
            'waypoint_idx': 0,
            'reason': 'DOCK',
        }
        self._findings: Deque[Dict[str, Any]] = deque(maxlen=250)
        self._clustered_findings: List[Dict[str, Any]] = []
        self._emitted_finding_ids: set = set()
        self._manifest_path = manifest_path or str(
            Path(__file__).resolve().parents[2]
            / 'src' / 'inspector_gazebo' / 'worlds' / 'damage_manifest.yaml'
        )
        self._manifest_defects = self._load_manifest_defects(self._manifest_path)

    @staticmethod
    def _load_manifest_defects(path_str: str) -> List[Dict[str, Any]]:
        path = Path(path_str)
        if not path.is_file():
            return []
        try:
            data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
            out = []
            for idx, item in enumerate(data.get('defects', [])):
                xyz = item.get('xyz')
                if isinstance(xyz, list) and len(xyz) == 3:
                    out.append({
                        'id': str(item.get('id', f'DMG-{idx + 1:02d}')),
                        'type': str(item.get('type', 'unknown')).lower(),
                        'panel_id': str(item.get('panel_id', 'CORE_BUS')),
                        'xyz': [float(v) for v in xyz],
                    })
            return out
        except Exception:
            return []

    def start(self) -> None:
        """Spawn the background daemon MultiThreadedExecutor thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._context = Context()
            rclpy.init(args=None, context=self._context)
            self._node = _Ros2BridgeNode(self, self._context)
            self._executor = MultiThreadedExecutor(num_threads=4, context=self._context)
            self._executor.add_node(self._node)
            self._thread = threading.Thread(
                target=self._spin_loop,
                name='ros2_source_executor',
                daemon=True,
            )
            self._thread.start()

    def _spin_loop(self) -> None:
        """Run rclpy MultiThreadedExecutor inside daemon thread."""
        assert self._executor is not None
        while not self._stop_event.is_set() and rclpy.ok(context=self._context):
            try:
                self._executor.spin_once(timeout_sec=0.05)
            except Exception:
                if self._stop_event.is_set():
                    break

    def stop(self) -> None:
        """Shutdown executor and context cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            if self._executor is not None:
                try:
                    self._executor.shutdown(timeout_sec=1.0)
                except Exception:
                    pass
            if self._executor is not None and self._node is not None:
                try:
                    self._executor.remove_node(self._node)
                except Exception:
                    pass
            if self._node is not None:
                try:
                    self._node.destroy_node()
                except Exception:
                    pass
            if self._context is not None and rclpy.ok(context=self._context):
                try:
                    rclpy.shutdown(context=self._context)
                except Exception:
                    pass
            self._thread = None
            self._node = None
            self._executor = None
            self._context = None

    def has_colorizer_frame(self, channel: str) -> bool:
        """Return True if colorized feed has arrived recently."""
        with self._lock:
            last = self._colorizer_seen.get(channel, 0.0)
            return (time.monotonic() - last) < 2.0

    def _update_frame(
        self, channel: str, jpeg_bytes: bytes, from_colorizer: bool = False
    ) -> None:
        with self._lock:
            self._frames[channel] = jpeg_bytes
            if from_colorizer:
                self._colorizer_seen[channel] = time.monotonic()
        self._emit_sse('frame', {'channel': channel, 'size': len(jpeg_bytes)})

    def _update_clock(self, msg: Clock) -> None:
        sim_s = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9
        wall_s = time.monotonic()
        with self._lock:
            self._sim_time_s = sim_s
            if self._last_clock_sim is not None and self._last_clock_wall is not None:
                d_sim = sim_s - self._last_clock_sim
                d_wall = wall_s - self._last_clock_wall
                if d_wall >= 0.25 and d_sim >= 0.0:
                    inst_rtf = d_sim / d_wall
                    self._rtf = (
                        inst_rtf if self._rtf == 0.0
                        else (0.7 * self._rtf + 0.3 * inst_rtf)
                    )
                    self._last_clock_sim = sim_s
                    self._last_clock_wall = wall_s
            else:
                self._last_clock_sim = sim_s
                self._last_clock_wall = wall_s

    def _update_odom(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        curr_pose = [float(pos.x), float(pos.y), float(pos.z)]
        stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        t_now = stamp_s if stamp_s > 0.0 else time.monotonic()

        with self._lock:
            if self._prev_pose is not None and self._prev_odom_t is not None:
                dt = t_now - self._prev_odom_t
                if 1e-4 < dt < 1.0:
                    self._vel_vec = [
                        (curr_pose[i] - self._prev_pose[i]) / dt for i in range(3)
                    ]
                    self._speed_mps = math.sqrt(sum(v * v for v in self._vel_vec))
            self._prev_pose = curr_pose
            self._prev_odom_t = t_now
            self._pose = curr_pose
            self._quat = [float(ori.x), float(ori.y), float(ori.z), float(ori.w)]
            self._rpy = _rpy_from_quat(*self._quat)
        self._emit_sse('telemetry', self.get_snapshot())

    def _update_imu(self, msg: Imu) -> None:
        wx = float(msg.angular_velocity.x)
        wy = float(msg.angular_velocity.y)
        wz = float(msg.angular_velocity.z)
        ax = float(msg.linear_acceleration.x)
        ay = float(msg.linear_acceleration.y)
        az = float(msg.linear_acceleration.z)
        ix, iy, iz = self.inertia_diag
        lx, ly, lz = ix * wx, iy * wy, iz * wz
        ang_mom = math.sqrt(lx * lx + ly * ly + lz * lz)
        with self._lock:
            self._omega_vec = [wx, wy, wz]
            self._accel_vec = [ax, ay, az]
            self._angular_momentum_nms = ang_mom

    def _update_range(self, dist: float, min_r: float, max_r: float) -> None:
        safe_max = max_r if math.isfinite(max_r) and max_r > 0.0 else 10.0
        safe_min = min_r if math.isfinite(min_r) and min_r >= 0.0 else 0.15
        safe_d = dist if math.isfinite(dist) else safe_max
        with self._lock:
            self._range_state = {
                'min_m': round(safe_min, 3),
                'max_m': round(safe_max, 3),
                'distance_m': round(max(safe_min, min(safe_max, safe_d)), 3),
            }

    def _update_thruster(self, msg: Wrench) -> None:
        fx = float(msg.force.x)
        fy = float(msg.force.y)
        fz = float(msg.force.z)
        tx = float(msg.torque.x)
        ty = float(msg.torque.y)
        tz = float(msg.torque.z)
        thrust_mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        with self._lock:
            t_now = self._sim_time_s if self._sim_time_s > 0.0 else time.monotonic()
            if self._last_thruster_t is not None:
                dt = t_now - self._last_thruster_t
                if 0.0 < dt < 0.5:
                    self._delta_v_mps += (thrust_mag * dt) / max(0.1, self.robot_mass_kg)
            self._last_thruster_t = t_now
            self._thruster_wrench = [fx, fy, fz, tx, ty, tz]
            self._active_thrust_n = thrust_mag

    def _update_battery(self, msg: BatteryState) -> None:
        pct = float(msg.percentage)
        if 0.0 <= pct <= 1.0:
            pct *= 100.0
        with self._lock:
            self._battery_voltage = float(msg.voltage)
            self._battery_pct = max(0.0, min(100.0, pct))
            self._battery_current_a = float(msg.current) if math.isfinite(msg.current) else -0.75
            if math.isfinite(msg.temperature):
                self._battery_temp_c = float(msg.temperature)

    def _update_radiation(self, msg: Radiation) -> None:
        with self._lock:
            self._radiation = {
                'usv_per_hr': round(float(msg.usv_per_hr), 3),
                'alert_level': int(msg.alert_level),
            }

    def _update_comms(self, msg: CommsLink) -> None:
        with self._lock:
            self._comms = {
                'rssi_dbm': round(float(msg.rssi_dbm), 2),
                'packet_loss_pct': round(float(msg.packet_loss_pct), 2),
                'link_ok': bool(msg.link_ok),
                'los_blocked': bool(msg.los_blocked),
            }

    def _update_health(self, msg: DiagnosticArray) -> None:
        sensors: Dict[str, str] = {}
        ui_sensors = dict(self._ui_sensors)
        overall = 'unknown'
        for st in msg.status:
            if st.name == 'system_health':
                overall = st.message
            else:
                sensors[st.name] = st.message
                ui_key = _TOPIC_TO_UI_SENSOR.get(st.name)
                if ui_key is not None:
                    if ui_key in ('therm', 'depth') and st.name.endswith('image_raw'):
                        ui_sensors.setdefault(ui_key, st.message)
                        if ui_sensors[ui_key] == 'offline':
                            ui_sensors[ui_key] = st.message
                    else:
                        ui_sensors[ui_key] = st.message
        with self._lock:
            self._health = {'status': overall, 'sensors': sensors}
            self._ui_sensors = ui_sensors

    def _update_finding(self, msg: Finding) -> None:
        xyz = [
            round(float(msg.position_world.x), 4),
            round(float(msg.position_world.y), 4),
            round(float(msg.position_world.z), 4),
        ]
        sev_label = _SEVERITY_INT_TO_STR.get(int(msg.severity), 'MEDIUM')
        sensor_ui = (
            'THERMAL' if msg.kind == 'hotspot'
            else 'DEPTH' if msg.kind == 'dent'
            else 'RGB CAM'
        )
        ui_panel = _map_panel_id(msg.panel_id, msg.kind, xyz)
        item = {
            'id': msg.id,
            'panel_id': ui_panel,
            'raw_panel_id': msg.panel_id,
            'kind': msg.kind,
            'severity': sev_label,
            'severity_int': int(msg.severity),
            'severity_score': round(
                _SEVERITY_SCORE_DEFAULT.get(sev_label, 55.0) * max(0.5, float(msg.confidence)),
                1,
            ),
            'confidence': round(float(msg.confidence), 4),
            'yolo_conf': round(float(msg.confidence), 4),
            'sensor': sensor_ui,
            'box_xyxy': [round(float(v), 1) for v in msg.box_xyxy],
            'detected_xyz': xyz,
            'position_world': {'x': xyz[0], 'y': xyz[1], 'z': xyz[2]},
            'note': msg.note,
            'ts': float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9,
        }
        with self._lock:
            self._findings.append(item)
            self._cluster_finding(item)
        self._emit_sse('finding', item)

    def _cluster_finding(self, item: Dict[str, Any], radius_m: float = 0.45) -> None:
        """Maintain deduplicated 3D findings list for UI feed and manifest scoring."""
        xyz = item['detected_xyz']
        for existing in self._clustered_findings:
            if existing['kind'] != item['kind']:
                continue
            if math.dist(existing['detected_xyz'], xyz) <= radius_m:
                n = existing['count'] + 1
                existing['detected_xyz'] = [
                    round((existing['detected_xyz'][i] * existing['count'] + xyz[i]) / n, 4)
                    for i in range(3)
                ]
                existing['count'] = n
                existing['yolo_conf'] = max(existing['yolo_conf'], item['yolo_conf'])
                return
        clustered = dict(item)
        clustered['count'] = 1
        self._clustered_findings.append(clustered)

    def _update_mission_state(self, msg: MissionCmd) -> None:
        with self._lock:
            self._mission = {
                'state': msg.cmd,
                'waypoint_idx': int(msg.waypoint_idx),
                'reason': msg.reason,
            }
        self._emit_sse('mission', dict(self._mission))

    def _emit_sse(self, event: str, data: Dict[str, Any]) -> None:
        payload = {'event': event, 'data': data}
        with self._lock:
            for q in self._sse_subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(payload)
                    except queue.Empty:
                        pass

    def subscribe_sse(self) -> queue.Queue:
        """Register a thread-safe queue for non-blocking SSE delivery."""
        q: queue.Queue = queue.Queue(maxsize=self._sse_queue_size)
        with self._lock:
            self._sse_subscribers.append(q)
        return q

    def unsubscribe_sse(self, q: queue.Queue) -> None:
        """Remove an SSE subscriber queue."""
        with self._lock:
            if q in self._sse_subscribers:
                self._sse_subscribers.remove(q)

    def iter_sse_events(self, timeout_s: float = 0.5) -> Iterator[Dict[str, Any]]:
        """Yield thread-safe SSE events without blocking ROS 2 callbacks."""
        q = self.subscribe_sse()
        try:
            while not self._stop_event.is_set():
                try:
                    yield q.get(timeout=timeout_s)
                except queue.Empty:
                    yield {'event': 'heartbeat', 'data': self.get_snapshot()}
        finally:
            self.unsubscribe_sse(q)

    def get_frame_jpeg(self, channel: str) -> Optional[bytes]:
        """Return latest JPEG bytes for 'rgb', 'thermal', or 'depth'."""
        with self._lock:
            return self._frames.get(channel)

    def get_frame_b64(self, channel: str) -> Optional[str]:
        """Return base64-encoded JPEG frame for SSE JSON payloads."""
        raw = self.get_frame_jpeg(channel)
        return base64.b64encode(raw).decode('ascii') if raw is not None else None

    def get_physics_stats(self) -> Dict[str, Any]:
        """Return physics panel telemetry matching both Task 2 and UI schemas."""
        with self._lock:
            return {
                'velocity_mps': round(self._speed_mps, 3),
                'velocity_xyz': [round(v, 3) for v in self._vel_vec],
                'active_thrust_n': round(self._active_thrust_n, 3),
                'active_thrusters_n': round(self._active_thrust_n, 3),
                'thruster_wrench': [round(v, 3) for v in self._thruster_wrench],
                'delta_v_mps': round(self._delta_v_mps, 4),
                'cumulative_delta_v_mps': round(self._delta_v_mps, 4),
                'angular_momentum_nms': round(self._angular_momentum_nms, 4),
                'angular_velocity_rads': [round(v, 4) for v in self._omega_vec],
                'battery_pct': round(self._battery_pct, 1),
                'battery_voltage': round(self._battery_voltage, 2),
                'battery_voltage_v': round(self._battery_voltage, 2),
                'sim_time_s': round(self._sim_time_s, 2),
                'rtf': round(self._rtf, 2),
            }

    def get_findings(self) -> List[Dict[str, Any]]:
        """Return recent 3D inspection findings."""
        with self._lock:
            return list(self._findings)

    def get_manifest_verification(self, match_radius_m: float = 0.60) -> Dict[str, Any]:
        """Compute live ground-truth verification vs damage_manifest.yaml."""
        with self._lock:
            defects = list(self._manifest_defects)
            clustered = [dict(c) for c in self._clustered_findings]

        candidates = []
        for d_idx, d in enumerate(defects):
            for f_idx, f in enumerate(clustered):
                dist = math.dist(d['xyz'], f['detected_xyz'])
                if dist <= match_radius_m:
                    candidates.append((dist, d_idx, f_idx))
        candidates.sort(key=lambda item: item[0])

        matched = {}
        used_f = set()
        for dist, d_idx, f_idx in candidates:
            if d_idx in matched or f_idx in used_f:
                continue
            matched[d_idx] = (f_idx, dist)
            used_f.add(f_idx)

        entries = []
        errors = []
        for d_idx, d in enumerate(defects):
            if d_idx in matched:
                f_idx, dist = matched[d_idx]
                errors.append(dist)
                entries.append({
                    'id': d['id'],
                    'panel_id': d['panel_id'],
                    'kind': d['type'],
                    'severity': 'HIGH' if d['type'] == 'hotspot' else 'MEDIUM',
                    'true_world_xyz': d['xyz'],
                    'detected_xyz': clustered[f_idx]['detected_xyz'],
                    'error_3d_m': round(dist, 3),
                    'verified': True,
                })
            else:
                entries.append({
                    'id': d['id'],
                    'panel_id': d['panel_id'],
                    'kind': d['type'],
                    'severity': 'HIGH' if d['type'] == 'hotspot' else 'MEDIUM',
                    'true_world_xyz': d['xyz'],
                    'verified': False,
                })

        total = len(defects)
        matched_n = len(matched)
        recall_pct = round((matched_n / total) * 100) if total > 0 else 0
        mean_err = round(sum(errors) / len(errors), 3) if errors else 0.0
        return {
            'manifest_file': 'damage_manifest.yaml',
            'recall_matched': matched_n,
            'recall_total': total,
            'recall_pct': recall_pct,
            'false_alarms': max(0, len(clustered) - len(used_f)),
            'mean_3d_error_m': mean_err,
            'findings': entries,
            'source': 'live',
        }

    def build_ui_frame(self, include_cameras: bool = True) -> Dict[str, Any]:
        """Build a ReplayFrame-compatible JSON payload for the React SSE stream."""
        with self._lock:
            ts_now = self._sim_time_s if self._sim_time_s > 0.0 else time.time()
            raw_state = str(self._mission['state']).upper()
            ui_state = (
                raw_state
                if raw_state in {'IDLE', 'UNDOCK', 'INSPECT', 'RETURN', 'DOCKED'}
                else 'INSPECT'
            )
            wp_idx = int(self._mission['waypoint_idx'])
            wp_reason = str(self._mission.get('reason') or 'DOCK')
            ui_panel = (
                None if 'DOCK' in wp_reason.upper()
                else _map_panel_id(wp_reason, '', self._pose)
            )
            new_findings = []
            for item in self._clustered_findings:
                if item['id'] not in self._emitted_finding_ids:
                    self._emitted_finding_ids.add(item['id'])
                    new_findings.append({
                        'id': item['id'],
                        'panel_id': item['panel_id'],
                        'kind': item['kind'],
                        'severity_score': item['severity_score'],
                        'severity': item['severity'],
                        'yolo_conf': item['yolo_conf'],
                        'sensor': item['sensor'],
                        'detected_xyz': item['detected_xyz'],
                        'note': item['note'],
                    })

            streams: Dict[str, str] = {}
            if include_cameras:
                for ch in ('rgb', 'thermal', 'depth'):
                    raw = self._frames.get(ch)
                    if raw is not None:
                        streams[ch] = base64.b64encode(raw).decode('ascii')

            return {
                'ts': round(ts_now, 3),
                'state': ui_state,
                'source': self.source_name,
                'sim_time_s': round(self._sim_time_s, 2),
                'rtf': round(self._rtf, 2),
                'waypoint': {
                    'id': f'W{wp_idx}',
                    'name': wp_reason,
                    'x': round(self._pose[0], 3),
                    'y': round(self._pose[1], 3),
                    'z': round(self._pose[2], 3),
                    'panel_id': ui_panel,
                },
                'telemetry': {
                    'imu': {
                        'ts': round(ts_now, 3),
                        'roll': self._rpy[0],
                        'pitch': self._rpy[1],
                        'yaw': self._rpy[2],
                        'gyro': [round(v, 4) for v in self._omega_vec],
                        'accel': [round(v, 4) for v in self._accel_vec],
                    },
                    'battery': {
                        'ts': round(ts_now, 3),
                        'pct': round(self._battery_pct, 1),
                        'voltage': round(self._battery_voltage, 2),
                        'current_a': round(self._battery_current_a, 2),
                        'temp_c': round(self._battery_temp_c, 1),
                    },
                    'range': dict(self._range_state, ts=round(ts_now, 3)),
                    'rad': {
                        'ts': round(ts_now, 3),
                        'uSv_per_hr': self._radiation['usv_per_hr'],
                        'alert_level': _ALERT_INT_TO_STR.get(
                            int(self._radiation['alert_level']), 'OK'
                        ),
                    },
                    'comms': dict(self._comms, ts=round(ts_now, 3)),
                    'health': {
                        'ts': round(ts_now, 3),
                        'sensors': dict(self._ui_sensors),
                    },
                    'physics': self.get_physics_stats(),
                },
                'findings_so_far': len(self._clustered_findings),
                'new_findings': new_findings,
                'camera_streams': streams,
                'manifest_verification': self.get_manifest_verification(),
            }

    def get_snapshot(self) -> Dict[str, Any]:
        """Return complete telemetry snapshot for Task 1 bus and FastAPI UI."""
        with self._lock:
            return {
                'source': self.source_name,
                'badge': self.badge,
                'sim_time_s': round(self._sim_time_s, 2),
                'rtf': round(self._rtf, 2),
                'pose': {
                    'xyz': [round(v, 4) for v in self._pose],
                    'quat': [round(v, 5) for v in self._quat],
                },
                'physics': self.get_physics_stats(),
                'radiation': dict(self._radiation),
                'comms': dict(self._comms),
                'health': dict(self._health),
                'mission': dict(self._mission),
                'findings_count': len(self._findings),
            }

    def send_command(
        self,
        cmd: str,
        actor: str = 'admin',
        waypoint_idx: int = -1,
        reason: str = '',
    ) -> bool:
        """Publish Admin REST command onto /mission/command (and latched E-stop if E-stop)."""
        with self._lock:
            node = self._node
            if node is None:
                return False
            msg = MissionCmd()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = 'world'
            msg.cmd = str(cmd).strip().upper()
            msg.actor = str(actor)
            msg.waypoint_idx = int(waypoint_idx)
            msg.reason = str(reason)
            node.cmd_pub.publish(msg)

            if msg.cmd in {'E_STOP', 'EMERGENCY_STOP', 'ESTOP'}:
                node.estop_pub.publish(Bool(data=True))
            elif msg.cmd in {'RESET', 'RESUME'}:
                node.estop_pub.publish(Bool(data=False))
            return True
