# Space Inspector — ROS 2 Humble & Gazebo Fortress Digital Twin (`inspector_ws`)

A multi-package ROS 2 Humble and Gazebo Fortress digital twin for an autonomous free-flyer spacecraft inspector. The system simulates zero-gravity 6-DOF orbital inspection around a satellite with planted structural/thermal defects, streams live telemetry and camera feeds over Server-Sent Events (SSE) via FastAPI, and integrates with the [Sat-ops-V2.0](https://github.com/fyszyn/Sat-ops-V2.0) mission control dashboard.

---

## Key Features

- **Zero-Gravity Gazebo Fortress Simulation (`space_world.sdf`):** Free-flyer inspector spawned at `DOCK` (`x = 4.0, y = 0.0, z = 0.0`, facing `-X`) with a satellite model featuring solar wings (`y ∈ [-3.4, +3.4]`), core bus, radiation source, comms relay, and planted defects (`DMG-01`, `DMG-02`, `DMG-04`, `DMG-05`, `dent_panel`).
- **Full Sensor Suite:** RGB, Depth (`PointCloud2`), Thermal, IMU, Range, Battery, Radiation, and Comms links bridged via `ros_gz_bridge` with tuned QoS profiles (**Best Effort** for camera/point clouds, **Transient Local** for E-STOP).
- **Autonomous Mission Control & Detection:** 18-waypoint serpentine inspection sweep, PID free-flyer thruster controller with safety gate, and OpenCV/YOLO-based defect detection (`crack`, `dent`, `hotspot`).
- **FastAPI Live Bridge (`main.py`):** Exposes SSE telemetry + JPEG camera streams (`GET /stream`), health/snapshot endpoints (`GET /health`, `GET /snapshot`), and passcode-gated admin overrides (`POST /api/admin/command`).
- **RViz

---
## Workspace Structure

~/inspector_ws/
├── .env.example            # Template for SOURCE and ADMIN_PASSCODE
├── main.py                 # FastAPI SSE bridge (port 8000)
├── core/
│   └── sources/
│       ├── base.py
│       └── ros2_source.py  # ROS 2 Humble subscriber / command publisher
├── scripts/                # Utility & scoring scripts
└── src/                    # 8 ROS 2 packages
    ├── inspector_bringup/
    ├── inspector_control/
    ├── inspector_description/
    ├── inspector_gazebo/
    ├── inspector_interfaces/
    └── ...

    
## Environment Setup

1. **Create `.env` from the template:**
   ```bash
   cp .env.example .env
   ```
   Configure:
   ```env
   SOURCE=gazebo
   ADMIN_PASSCODE=inspector2026
   ```

2. **Build the ROS 2 workspace:**
   ```bash
   source /opt/ros/humble/setup.bash
   cd ~/inspector_ws
   colcon build --symlink-install
   source ~/inspector_ws/install/setup.bash
   ```

3. **Python virtual environment (`~/ros2_venv`):**
   Keep `numpy` pinned below 2.0 to avoid `cv_bridge` ABI crashes:
   ```bash
   pip install "numpy==1.26.4" "opencv-python-headless<4.10" fastapi uvicorn python-dotenv
   ```

---

## Launching the Full Stack (4 Terminals)

### Terminal 1 — Gazebo Fortress + ROS 2 Digital Twin
```bash
source /opt/ros/humble/setup.bash
source ~/inspector_ws/install/setup.bash
ros2 launch inspector_bringup twin.launch.py
```
> **Hybrid GPU Tip:** If Real-Time Factor (RTF) drops below ~65% on an NVIDIA laptop, prefix the command with:
> `__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia`

### Terminal 2 — RViz2 & PlotJuggler
```bash
source /opt/ros/humble/setup.bash
source ~/inspector_ws/install/setup.bash
ros2 launch inspector_bringup viz.launch.py
```
> If `PointCloud2` displays a QoS warning or stays blank in RViz2, set its **Reliability** policy to **Best Effort**.

### Terminal 3 — FastAPI Bridge (`SOURCE=gazebo`)
```bash
source /opt/ros/humble/setup.bash
source ~/inspector_ws/install/setup.bash
source ~/ros2_venv/bin/activate
cd ~/inspector_ws
uvicorn main:app --host 127.0.0.1 --port 8000
```

### Terminal 4 — Vite Mission Control Dashboard
```bash
cd ~/Documents/Sat-ops-V2.0/space-inspector-control
VITE_BACKEND_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000) npx vite --port 5173
```
Open **`http://localhost:5173`** in your browser. The header should display the orange **`GAZEBO`** badge with live `SIM TIME`, `RTF`, and `8/8` online sensors.

---

## Starting the Inspection Mission

Once Gazebo, RViz2, FastAPI, and the dashboard are running, start the mission using any of these methods:

1. **Dashboard Admin Drawer:** Open `http://localhost:5173`, unlock **Admin** with `ADMIN_PASSCODE` (`inspector2026`), and click **Resume / Start**.
2. **FastAPI REST Endpoint:**
   ```bash
   curl -X POST [http://127.0.0.1:8000/api/admin/command](http://127.0.0.1:8000/api/admin/command) \
     -H "Content-Type: application/json" \
     -H "x-passcode: inspector2026" \
     -d '{"cmd": "START"}'
   ```
3. **ROS 2 CLI (direct):**
   ```bash
   ros2 topic pub --once /inspector/mission_cmd inspector_interfaces/msg/MissionCmd "{command: 'START'}"
   ```

---

## Useful Verification Commands

```bash
# Check live SSE telemetry stream
curl -N --max-time 3 [http://127.0.0.1:8000/stream](http://127.0.0.1:8000/stream)

# Verify E-STOP latch status
ros2 topic echo /inspector/estop --once

# Verify live odometry
ros2 topic echo /inspector/odom --once
```

---

## License

MIT License — developed by [Fayis Zain](https://github.com/fyszyn).
