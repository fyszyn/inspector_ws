# Space Inspector — ROS 2 Humble & Gazebo Fortress Digital Twin (`inspector_ws`)

A multi-package ROS 2 Humble and Gazebo Fortress digital twin for an autonomous free-flyer spacecraft inspector. The system simulates zero-gravity 6-DOF orbital inspection around a satellite with planted structural/thermal defects, streams live telemetry and camera feeds over Server-Sent Events (SSE) via FastAPI, and integrates with the [Sat-ops-V2.0](https://github.com/fyszyn/Sat-ops-V2.0) mission control dashboard.

---

## Key Features

- **Zero-Gravity Gazebo Fortress Simulation (`space_world.sdf`):** Free-flyer inspector spawned at `DOCK` (`x = 4.0, y = 0.0, z = 0.0`, facing `-X`) with a satellite model featuring solar wings (`y ∈ [-3.4, +3.4]`), core bus, radiation source, comms relay, and planted defects (`DMG-01`, `DMG-02`, `DMG-04`, `DMG-05`, `dent_panel`).
- **Full Sensor Suite:** RGB, Depth (`PointCloud2`), Thermal, IMU, Range, Battery, Radiation, and Comms links bridged via `ros_gz_bridge` with tuned QoS profiles (**Best Effort** for camera/point clouds, **Transient Local** for E-STOP).
- **Autonomous Mission Control & Detection:** 18-waypoint serpentine inspection sweep, PID free-flyer thruster controller with safety gate, and OpenCV/YOLO-based defect detection (`crack`, `dent`, `hotspot`).
- **FastAPI Live Bridge (`main.py`):** Exposes SSE telemetry + JPEG camera streams (`GET /stream`), health/snapshot endpoints (`GET /health`, `GET /snapshot`), and passcode-gated admin overrides (`POST /api/admin/command`).
- **RViz
