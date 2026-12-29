"""Gazebo Fortress + bridges + TF launch file."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node

SRC = Path(__file__).resolve().parents[2]
GZ = SRC / "inspector_gazebo"
DESC = SRC / "inspector_description"
SIM = {"use_sim_time": True}


def bridge(name, config, **params):
    return Node(package="ros_gz_bridge", executable="parameter_bridge", name=name,
                parameters=[{"config_file": str(GZ / "config" / config), **SIM, **params}],
                output="screen")


def static_tf(parent, child, rpy=("0", "0", "0")):
    return Node(package="tf2_ros", executable="static_transform_publisher",
                name=f"tf_{child}", parameters=[SIM],
                arguments=["--roll", rpy[0], "--pitch", rpy[1], "--yaw", rpy[2],
                           "--frame-id", parent, "--child-frame-id", child])


def generate_launch_description():
    optical = ("-1.5707963", "0", "-1.5707963")
    urdf = (DESC / "urdf" / "inspector.urdf").read_text()
    return LaunchDescription([
        SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH",
                               f"{GZ / 'models'}:{DESC / 'models'}"),
        ExecuteProcess(cmd=["ign", "gazebo", "-r", str(GZ / "worlds" / "space_world.sdf")],
                       output="screen"),
        bridge("bridge_core", "bridge.yaml"),
        bridge("bridge_rgb", "bridge_rgb.yaml"),
        bridge("bridge_thermal", "bridge_thermal.yaml"),
        bridge("bridge_depth", "bridge_depth.yaml"),
        bridge("bridge_depth_points", "bridge_depth_points.yaml",
               override_frame_id="depth_link"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf, **SIM}]),
        # OdometryPublisher reports the WORLD pose, so odom coincides with world.
        static_tf("world", "odom"),
        static_tf("rgb_link", "rgb_optical_frame", optical),
        static_tf("thermal_link", "thermal_optical_frame", optical),
        static_tf("depth_link", "depth_optical_frame", optical),
    ])
