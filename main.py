"""FastAPI entry point exposing the live Gazebo dashboard via Ros2Source.

Launch from ~/inspector_ws with:
    uvicorn main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
import secrets
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core.sources.base import SensorSource
from core.sources.ros2_source import Ros2Source

BASE_DIR = Path(__file__).resolve().parent


def _load_env_file(path: Path) -> None:
    """Load KEY=VALUE pairs from .env without requiring python-dotenv."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, _, value = line.partition('=')
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_load_env_file(BASE_DIR / '.env')

SOURCE_MODE = os.getenv('SOURCE', 'gazebo').strip().lower()
ALLOWED_ORIGINS = [
    'http://localhost:5173',
    'http://127.0.0.1:5173',
]


def _create_source() -> SensorSource:
    if SOURCE_MODE == 'gazebo':
        return Ros2Source()
    raise RuntimeError(
        f'Unsupported SOURCE={SOURCE_MODE!r} in this workspace; expected "gazebo".'
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    source: SensorSource = _app.state.source
    source.start()
    try:
        yield
    finally:
        source.stop()


app = FastAPI(title='Space Inspector Dashboard API', lifespan=lifespan)
app.state.source = _create_source()

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


class CmdIn(BaseModel):
    cmd: str
    waypoint_idx: int = -1
    reason: str = ''


def _quat_to_rpy_degrees(q: List[float]) -> tuple:
    """Convert [x, y, z, w] quaternion to (roll, pitch, yaw) in degrees."""
    qx, qy, qz, qw = (float(v) for v in q)
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.degrees(math.atan2(sinr, cosr))

    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.degrees(math.asin(sinp))

    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.degrees(math.atan2(siny, cosy))
    return roll, pitch, yaw


def _severity_label(value: Any) -> str:
    if isinstance(value, str):
        upper = value.upper()
        return upper if upper in {'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'} else 'MEDIUM'
    return {3: 'CRITICAL', 2: 'HIGH', 1: 'MEDIUM'}.get(int(value), 'LOW')


def _format_finding(item: Dict[str, Any]) -> Dict[str, Any]:
    pos = item.get('position_world') or {}
    xyz = [
        float(pos.get('x', 0.0)),
        float(pos.get('y', 0.0)),
        float(pos.get('z', 0.0)),
    ]
    sev_raw = item.get('severity', 1)
    sev_num = int(sev_raw) if isinstance(sev_raw, (int, float)) else 2
    conf = float(item.get('confidence', 0.0))
    return {
        'id': str(item.get('id', '')),
        'panel_id': item.get('panel_id') or 'CORE_BUS',
        'kind': str(item.get('kind', 'defect')),
        'severity': _severity_label(sev_raw),
        'severity_score': sev_num,
        'yolo_conf': round(conf, 4),
        'detected_xyz': xyz,
        'note': str(item.get('note', '')),
    }


def _build_frame_payload(
    source: SensorSource, seen_finding_ids: Set[str]
) -> Dict[str, Any]:
    """Build one non-blocking SSE JSON frame matching the Vite dashboard contract."""
    snap = source.get_snapshot()
    sim_time_s = float(snap.get('sim_time_s', 0.0))
    ts = sim_time_s if sim_time_s > 0.0 else time.time()

    pose = snap.get('pose', {})
    xyz = [float(v) for v in pose.get('xyz', [0.0, 0.0, 0.0])]
    roll, pitch, yaw = _quat_to_rpy_degrees(pose.get('quat', [0, 0, 0, 1]))

    physics = snap.get('physics', {})
    omega = [float(v) for v in physics.get('angular_velocity_rads', [0.0, 0.0, 0.0])]
    battery_pct = float(physics.get('battery_pct', 100.0))
    battery_v = float(physics.get('battery_voltage', 24.0))

    rad = snap.get('radiation', {})
    rad_level = {0: 'NORMAL', 1: 'WARN', 2: 'CRIT'}.get(
        int(rad.get('alert_level', 0)), 'NORMAL'
    )

    comms = snap.get('comms', {})
    link_ok = bool(comms.get('link_ok', True))
    sim_live = sim_time_s > 0.0

    def cam_status(channel: str) -> str:
        return 'online' if source.get_frame_jpeg(channel) is not None else 'offline'

    health_sensors = {
        'rgb': cam_status('rgb'),
        'therm': cam_status('thermal'),
        'depth': cam_status('depth'),
        'imu': 'online' if sim_live else 'offline',
        'battery': 'online' if sim_live else 'offline',
        'range': 'online' if sim_live else 'offline',
        'rad': 'online' if sim_live else 'offline',
        'comms': 'online' if link_ok else 'degraded',
    }

    all_findings = source.get_findings()
    new_findings = []
    for item in all_findings:
        fid = str(item.get('id', ''))
        if fid and fid not in seen_finding_ids:
            seen_finding_ids.add(fid)
            new_findings.append(_format_finding(item))

    camera_streams: Dict[str, str] = {}
    for channel in ('rgb', 'thermal', 'depth'):
        b64 = source.get_frame_b64(channel)
        if b64:
            camera_streams[channel] = b64

    mission = snap.get('mission', {})
    wp_idx = int(mission.get('waypoint_idx', 0))
    state = str(mission.get('state') or 'IDLE')
    source_name = str(snap.get('source') or 'gazebo')

    payload: Dict[str, Any] = {
        'ts': round(ts, 4),
        'state': state,
        'source': source_name,
        'badge': snap.get('badge', 'GAZEBO'),
        'sim_time_s': sim_time_s,
        'rtf': float(snap.get('rtf', 0.0)),
        'waypoint': {
            'id': f'W{wp_idx}',
            'name': str(mission.get('reason') or f'W{wp_idx}'),
            'x': round(xyz[0], 4),
            'y': round(xyz[1], 4),
            'z': round(xyz[2], 4),
            'panel_id': None,
        },
        'telemetry': {
            'imu': {
                'ts': ts,
                'roll': round(roll, 3),
                'pitch': round(pitch, 3),
                'yaw': round(yaw, 3),
                'gyro': omega,
                'accel': [0.0, 0.0, 0.0],
            },
            'battery': {
                'ts': ts,
                'pct': battery_pct,
                'voltage': battery_v,
                'current_a': 0.0,
                'temp_c': 25.0,
            },
            'range': {
                'ts': ts,
                'min_m': 0.0,
                'max_m': 12.0,
                'distance_m': 0.0,
            },
            'rad': {
                'ts': ts,
                'uSv_per_hr': float(rad.get('usv_per_hr', 0.0)),
                'alert_level': rad_level,
            },
            'comms': {
                'ts': ts,
                'rssi_dbm': float(comms.get('rssi_dbm', -60.0)),
                'packet_loss_pct': float(comms.get('packet_loss_pct', 0.0)),
                'link_ok': link_ok,
            },
            'health': {
                'ts': ts,
                'sensors': health_sensors,
            },
            'physics': {
                'velocity_mps': float(physics.get('velocity_mps', 0.0)),
                'active_thrusters_n': float(
                    physics.get('active_thrusters_n', physics.get('active_thrust_n', 0.0))
                ),
                'cumulative_delta_v_mps': float(
                    physics.get('cumulative_delta_v_mps', physics.get('delta_v_mps', 0.0))
                ),
                'angular_momentum_nms': float(
                    physics.get('angular_momentum_nms', 0.0)
                ),
                'battery_pct': battery_pct,
                'battery_voltage_v': battery_v,
            },
        },
        'pose': pose,
        'findings_so_far': int(snap.get('findings_count', len(all_findings))),
        'new_findings': new_findings,
    }
    if camera_streams:
        payload['camera_streams'] = camera_streams
    return payload


@app.get('/')
async def root() -> Dict[str, Any]:
    return {
        'service': 'space-inspector-api',
        'source': app.state.source.source_name,
        'stream': '/stream',
    }


@app.get('/health')
@app.get('/api/health')
async def health() -> Dict[str, Any]:
    snap = app.state.source.get_snapshot()
    return {
        'ok': True,
        'source': snap.get('source'),
        'sim_time_s': snap.get('sim_time_s'),
        'rtf': snap.get('rtf'),
    }


@app.get('/snapshot')
async def snapshot() -> Dict[str, Any]:
    return app.state.source.get_snapshot()


@app.get('/stream')
async def stream(request: Request) -> StreamingResponse:
    """Stream live SSE JSON events (default message events for EventSource.onmessage)."""
    source: SensorSource = app.state.source

    async def event_generator() -> AsyncIterator[str]:
        seen_finding_ids: Set[str] = set()
        try:
            while not await request.is_disconnected():
                payload = _build_frame_payload(source, seen_finding_ids)
                yield f'data: {json.dumps(payload)}\n\n'
                await asyncio.sleep(0.25)
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        event_generator(),
        media_type='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no',
        },
    )


@app.post('/api/admin/command')
@app.post('/admin/command')
async def admin_command(
    body: CmdIn,
    x_passcode: str = Header(default=''),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    expected = os.getenv('ADMIN_PASSCODE', '').strip()
    provided = x_passcode.strip()
    if not provided and authorization and authorization.lower().startswith('bearer '):
        provided = authorization[7:].strip()

    if not expected or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail='Invalid passcode')

    cmd = body.cmd.strip().upper()
    source: SensorSource = app.state.source

    if cmd == 'VERIFY':
        return {'ok': True, 'authenticated': True, 'source': source.source_name}

    waypoint_idx = int(body.waypoint_idx)
    mapped_cmd = cmd
    if cmd == 'RETURN_HOME':
        mapped_cmd = 'RETURN'
    elif cmd == 'SKIP_WAYPOINT':
        mapped_cmd = 'SET_WAYPOINT'
        if waypoint_idx < 0:
            current_wp = int(
                source.get_snapshot().get('mission', {}).get('waypoint_idx', 0)
            )
            waypoint_idx = current_wp + 1

    ok = source.send_command(
        mapped_cmd,
        actor='admin',
        waypoint_idx=waypoint_idx,
        reason=body.reason or 'dashboard_admin',
    )
    if not ok:
        raise HTTPException(status_code=503, detail='Command source unavailable')
    return {'ok': True, 'cmd': mapped_cmd, 'source': source.source_name}
