#!/usr/bin/env python3
"""Convert a ros2 bag SQLite3 archive into Task 1 MissionReplayData JSON."""

import argparse
import base64
import json
import math
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def _encode_ros_image_b64(msg) -> str:
    enc = msg.encoding.lower()
    if enc == 'rgb8':
        arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
        bgr = cv2.cvtColor(arr.reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
    elif enc in {'bgr8', 'bgra8'}:
        ch = 3 if enc == 'bgr8' else 4
        arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * ch]
        bgr = arr.reshape(msg.height, msg.width, ch)[:, :, :3]
    elif enc in {'mono16', '16uc1'}:
        arr = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width).astype(np.float32) * 0.01
        norm = np.clip((arr - 240.0) / 180.0, 0.0, 1.0)
        bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    elif enc == '32fc1':
        arr = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
        valid = np.isfinite(arr) & (arr >= 0.2) & (arr <= 12.0)
        norm = np.clip((np.where(valid, arr, 0.2) - 0.2) / 11.8, 0.0, 1.0)
        bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        bgr[~valid] = 0
    else:
        return ''
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return base64.b64encode(buf.tobytes()).decode('ascii') if ok else ''


def convert_bag(bag_dir: Path, out_json: Path, sample_hz: float = 2.0) -> None:
    """Read SQLite3 .db3 rosbag2 and export MissionReplayData JSON."""
    db_files = sorted(bag_dir.glob('*.db3'))
    if not db_files:
        raise FileNotFoundError(f'No .db3 files found in {bag_dir}')

    conn = sqlite3.connect(str(db_files[0]))
    cur = conn.cursor()
    topics = {
        tid: (name, get_message(mtype))
        for tid, name, mtype in cur.execute('SELECT id, name, type FROM topics')
    }

    state = {
        'pose': [0.0, 0.0, 0.0],
        'rpy': [0.0, 0.0, 0.0],
        'gyro': [0.0, 0.0, 0.0],
        'accel': [0.0, 0.0, 0.0],
        'battery_pct': 100.0,
        'battery_v': 24.0,
        'thrust_n': 0.0,
        'delta_v': 0.0,
        'last_thrust_t': None,
        'streams': {},
        'findings': [],
    }
    frames = []
    min_dt = 1.0 / max(0.2, sample_hz)
    last_emit_t = None

    for tid, ts_ns, raw in cur.execute(
        'SELECT topic_id, timestamp, data FROM messages ORDER BY timestamp ASC'
    ):
        name, msg_cls = topics[tid]
        msg = deserialize_message(raw, msg_cls)
        ts_s = ts_ns * 1e-9

        if name == '/inspector/odom':
            p = msg.pose.pose.position
            state['pose'] = [round(float(p.x), 3), round(float(p.y), 3), round(float(p.z), 3)]
        elif name == '/inspector/imu':
            state['gyro'] = [
                round(float(msg.angular_velocity.x), 4),
                round(float(msg.angular_velocity.y), 4),
                round(float(msg.angular_velocity.z), 4),
            ]
            state['accel'] = [
                round(float(msg.linear_acceleration.x), 4),
                round(float(msg.linear_acceleration.y), 4),
                round(float(msg.linear_acceleration.z), 4),
            ]
        elif name == '/inspector/battery':
            pct = float(msg.percentage)
            state['battery_pct'] = round(pct * 100.0 if pct <= 1.0 else pct, 1)
            state['battery_v'] = round(float(msg.voltage), 2)
        elif name == '/inspector/thruster_cmd':
            fmag = math.sqrt(msg.force.x ** 2 + msg.force.y ** 2 + msg.force.z ** 2)
            state['thrust_n'] = round(fmag, 3)
            if state['last_thrust_t'] is not None:
                dt = ts_s - state['last_thrust_t']
                if 0.0 < dt < 0.5:
                    state['delta_v'] += fmag * dt / 12.0
            state['last_thrust_t'] = ts_s
        elif name == '/inspector/rgb/image_raw':
            state['streams']['rgb'] = _encode_ros_image_b64(msg)
        elif name == '/inspector/thermal/image_color':
            state['streams']['thermal'] = _encode_ros_image_b64(msg)
        elif name == '/inspector/depth/image_color':
            state['streams']['depth'] = _encode_ros_image_b64(msg)
        elif name == '/inspector/findings':
            state['findings'].append({
                'id': msg.id,
                'panel_id': 'CORE_BUS',
                'kind': msg.kind,
                'severity_score': 75.0,
                'severity': 'HIGH' if msg.severity >= 3 else 'MEDIUM',
                'yolo_conf': round(float(msg.confidence), 3),
                'detected_xyz': [
                    round(float(msg.position_world.x), 3),
                    round(float(msg.position_world.y), 3),
                    round(float(msg.position_world.z), 3),
                ],
                'note': msg.note,
            })

        if last_emit_t is None or (ts_s - last_emit_t) >= min_dt:
            last_emit_t = ts_s
            frames.append({
                'ts': round(ts_s, 3),
                'state': 'INSPECT',
                'source': 'replay',
                'waypoint': {
                    'id': f'W{len(frames) + 1}',
                    'name': 'REPLAY',
                    'x': state['pose'][0],
                    'y': state['pose'][1],
                    'z': state['pose'][2],
                    'panel_id': 'CORE_BUS',
                },
                'telemetry': {
                    'imu': {'ts': ts_s, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                            'gyro': state['gyro'], 'accel': state['accel']},
                    'battery': {'ts': ts_s, 'pct': state['battery_pct'],
                                'voltage': state['battery_v'], 'current_a': -0.8, 'temp_c': 24.0},
                    'range': {'ts': ts_s, 'min_m': 0.15, 'max_m': 10.0, 'distance_m': 2.0},
                    'rad': {'ts': ts_s, 'uSv_per_hr': 0.2, 'alert_level': 'OK'},
                    'comms': {'ts': ts_s, 'rssi_dbm': -58.0, 'packet_loss_pct': 0.1, 'link_ok': True},
                    'health': {'ts': ts_s, 'sensors': {
                        k: 'online' for k in ('rgb', 'therm', 'depth', 'imu', 'battery', 'range', 'rad', 'comms')
                    }},
                    'physics': {
                        'velocity_mps': 0.0,
                        'active_thrusters_n': state['thrust_n'],
                        'cumulative_delta_v_mps': round(state['delta_v'], 3),
                        'angular_momentum_nms': round(0.38 * math.sqrt(sum(g * g for g in state['gyro'])), 4),
                        'battery_pct': state['battery_pct'],
                        'battery_voltage_v': state['battery_v'],
                    },
                },
                'findings_so_far': len(state['findings']),
                'new_findings': [],
                'camera_streams': dict(state['streams']),
            })

    conn.close()
    replay = {
        'state': 'DOCKED',
        'source': 'replay',
        'waypoints_done': len(frames),
        'findings_count': len(state['findings']),
        'battery_end': state['battery_pct'],
        'audit': [],
        'findings': state['findings'],
        'frames': frames,
    }
    out_json.write_text(json.dumps(replay), encoding='utf-8')
    print(f'Wrote {len(frames)} replay frames to {out_json}')


def main() -> int:
    parser = argparse.ArgumentParser(description='Convert ros2 bag to Task 1 replay JSON')
    parser.add_argument('bag_dir', type=Path, help='Path to rosbag2 directory')
    parser.add_argument('--out', type=Path, default=Path('gazebo_replay.json'), help='Output JSON path')
    parser.add_argument('--hz', type=float, default=2.0, help='Replay sample rate (Hz)')
    args = parser.parse_args()
    convert_bag(args.bag_dir, args.out, sample_hz=args.hz)
    return 0


if __name__ == '__main__':
    sys.exit(main())
