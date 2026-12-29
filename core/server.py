"""FastAPI SSE & Admin bridge server for Space Inspector (SOURCE=gazebo)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hmac
import json
import os
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core.sources.ros2_source import Ros2Source

SOURCE_MODE = os.environ.get('SOURCE', 'gazebo').strip().lower()
ADMIN_PASSCODE = os.environ.get('ADMIN_PASSCODE', '').strip() or 'space-admin'
SSE_RATE_HZ = float(os.environ.get('SSE_RATE_HZ', '5.0'))

source = Ros2Source(manifest_path=os.environ.get('DAMAGE_MANIFEST_PATH'))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start Ros2Source daemon thread on boot and stop cleanly on shutdown."""
    source.start()
    try:
        yield
    finally:
        source.stop()


app = FastAPI(title='Space Inspector Gateway', lifespan=lifespan)

cors_origins = [
    o.strip()
    for o in os.environ.get('CORS_ORIGINS', '*').split(',')
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ['*'],
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)


class AdminCommandRequest(BaseModel):
    """Payload accepted from space-inspector-control AdminDrawer."""

    cmd: str
    waypoint_idx: int = -1
    reason: str = ''


def _verify_passcode(x_passcode: Optional[str]) -> None:
    if not x_passcode or not hmac.compare_digest(x_passcode.strip(), ADMIN_PASSCODE):
        raise HTTPException(status_code=401, detail='Invalid admin passcode')


@app.get('/healthz')
async def healthz():
    """Return gateway status and active SensorSource metadata."""
    snap = source.get_snapshot()
    return {
        'ok': True,
        'source': SOURCE_MODE,
        'badge': snap['badge'],
        'sim_time_s': snap['sim_time_s'],
        'rtf': snap['rtf'],
    }


@app.get('/api/snapshot')
async def api_snapshot():
    """Return full JSON telemetry snapshot."""
    return source.get_snapshot()


@app.get('/api/frame/{channel}.jpg')
async def api_frame(channel: str):
    """Return latest JPEG frame for rgb, thermal, or depth."""
    if channel not in {'rgb', 'thermal', 'depth'}:
        raise HTTPException(status_code=404, detail='Unknown camera channel')
    jpeg = source.get_frame_jpeg(channel)
    if jpeg is None:
        raise HTTPException(status_code=503, detail=f'{channel} stream not ready')
    return Response(content=jpeg, media_type='image/jpeg')


@app.get('/stream')
async def sse_stream():
    """Stream ReplayFrame-compatible JSON events over SSE without blocking asyncio."""
    interval = 1.0 / max(1.0, min(15.0, SSE_RATE_HZ))

    async def event_generator() -> AsyncIterator[str]:
        while True:
            payload = source.build_ui_frame(include_cameras=True)
            yield f'data: {json.dumps(payload)}\n\n'
            await asyncio.sleep(interval)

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
async def admin_command(
    body: AdminCommandRequest,
    x_passcode: Optional[str] = Header(default=None),
):
    """Authenticate Admin passcode and relay commands onto /mission/command."""
    _verify_passcode(x_passcode)
    cmd = body.cmd.strip().upper()
    if cmd == 'VERIFY':
        return {'ok': True, 'cmd': 'VERIFY'}

    mapped = {
        'RETURN_HOME': 'RETURN',
    }.get(cmd, cmd)

    ok = source.send_command(
        mapped,
        actor='admin',
        waypoint_idx=body.waypoint_idx,
        reason=body.reason or f'ui:{cmd.lower()}',
    )
    if not ok:
        raise HTTPException(status_code=503, detail='ROS 2 source is not running')
    return {'ok': True, 'cmd': mapped}
