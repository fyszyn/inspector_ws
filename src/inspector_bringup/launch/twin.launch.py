"""Launch the complete Gazebo Fortress Space Inspector digital twin."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _bridge_node(name: str, config_path: Path, **extra_params) -> Node:
    """Create a parameter_bridge node with use_sim_time=True."""
    params = {'config_file': str(config_path), 'use_sim_time': True}
    params.update(extra_params)
    return Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name=name,
        parameters=[params],
        output='screen',
    )


def _static_tf(parent: str, child: str, rpy=('0', '0', '0')) -> Node:
    """Create a static_transform_publisher node with use_sim_time=True."""
    return Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name=f'tf_{child}',
        parameters=[{'use_sim_time': True}],
        arguments=[
            '--roll', rpy[0],
            '--pitch', rpy[1],
            '--yaw', rpy[2],
            '--frame-id', parent,
            '--child-frame-id', child,
        ],
    )


def generate_launch_description():
    """Launch Gazebo Fortress, per-camera bridges, TF, sensors, control, mission, and vision."""
    description_share = Path(get_package_share_directory('inspector_description'))
    gazebo_share = Path(get_package_share_directory('inspector_gazebo'))

    world_path = gazebo_share / 'worlds' / 'space_world.sdf'
    config_dir = gazebo_share / 'config'
    urdf_path = description_share / 'urdf' / 'inspector.urdf'
    rviz_path = description_share / 'rviz' / 'inspector.rviz'

    use_wrench_fallback = LaunchConfiguration('use_wrench_fallback')
    launch_rviz = LaunchConfiguration('launch_rviz')
    headless = LaunchConfiguration('headless')

    resource_paths = [
        str(gazebo_share / 'models'),
        str(description_share / 'models'),
        os.environ.get('IGN_GAZEBO_RESOURCE_PATH', ''),
    ]
    resource_path = os.pathsep.join(p for p in resource_paths if p)

    gazebo_gui = ExecuteProcess(
        cmd=['ign', 'gazebo', '-r', str(world_path)],
        output='screen',
        condition=UnlessCondition(headless),
        additional_env={
            'IGN_GAZEBO_RESOURCE_PATH': resource_path,
            'GZ_SIM_RESOURCE_PATH': resource_path,
        },
    )
    gazebo_headless = ExecuteProcess(
        cmd=['ign', 'gazebo', '-r', '-s', str(world_path)],
        output='screen',
        condition=IfCondition(headless),
        additional_env={
            'IGN_GAZEBO_RESOURCE_PATH': resource_path,
            'GZ_SIM_RESOURCE_PATH': resource_path,
        },
    )

    robot_description = urdf_path.read_text(encoding='utf-8')
    optical_rpy = ('-1.5708', '0', '-1.5708')
    sim_param = {'use_sim_time': True}

    nodes = [
        # Core non-camera bridge (never set global override_frame_id here)
        _bridge_node('bridge_core', config_dir / 'bridge.yaml'),
        # Dedicated per-camera bridges with optical frame overrides
        _bridge_node(
            'bridge_rgb',
            config_dir / 'bridge_rgb.yaml',
            override_frame_id='rgb_optical_frame',
        ),
        _bridge_node(
            'bridge_thermal',
            config_dir / 'bridge_thermal.yaml',
            override_frame_id='thermal_optical_frame',
        ),
        _bridge_node(
            'bridge_depth',
            config_dir / 'bridge_depth.yaml',
            override_frame_id='depth_optical_frame',
        ),
        _bridge_node(
            'bridge_depth_points',
            config_dir / 'bridge_depth_points.yaml',
            override_frame_id='depth_link',
        ),
        # Robot state + static TF tree
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{'robot_description': robot_description}, sim_param],
            output='screen',
        ),
        _static_tf('world', 'odom'),
        _static_tf('rgb_link', 'rgb_optical_frame', optical_rpy),
        _static_tf('thermal_link', 'thermal_optical_frame', optical_rpy),
        _static_tf('depth_link', 'depth_optical_frame', optical_rpy),
        # Custom sensor nodes & colorizers
        Node(
            package='inspector_sensors',
            executable='thermal_colorizer',
            name='thermal_colorizer',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_sensors',
            executable='depth_colorizer',
            name='depth_colorizer',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_sensors',
            executable='range_node',
            name='range_node',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_sensors',
            executable='radiation_node',
            name='radiation_node',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_sensors',
            executable='comms_node',
            name='comms_node',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_sensors',
            executable='temp_probe_node',
            name='temp_probe_node',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_sensors',
            executable='health_monitor',
            name='health_monitor',
            parameters=[sim_param],
            output='screen',
        ),
        # Physics control, safety gate, and world-frame wrench bridge
        Node(
            package='inspector_control',
            executable='pid_controller',
            name='pid_controller',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_control',
            executable='safety_gate',
            name='safety_gate',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_control',
            executable='wrench_bridge_node',
            name='wrench_bridge_node',
            parameters=[sim_param],
            condition=UnlessCondition(use_wrench_fallback),
            output='screen',
        ),
        Node(
            package='inspector_control',
            executable='wrench_fallback',
            name='wrench_fallback',
            parameters=[sim_param],
            condition=IfCondition(use_wrench_fallback),
            output='screen',
        ),
        # Mission brain & time-synced 3D vision
        Node(
            package='inspector_mission',
            executable='mission_manager',
            name='mission_manager',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='inspector_vision',
            executable='detector_node',
            name='detector_node',
            parameters=[sim_param],
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', str(rviz_path)],
            parameters=[sim_param],
            condition=IfCondition(launch_rviz),
            output='screen',
        ),
    ]

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('launch_rviz', default_value='false'),
        DeclareLaunchArgument('use_wrench_fallback', default_value='false'),
        gazebo_gui,
        gazebo_headless,
        *nodes,
    ])
