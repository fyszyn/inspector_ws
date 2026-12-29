"""Launch RViz2 mission-control layout and PlotJuggler telemetry."""

from pathlib import Path
import shutil

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _static_tf(parent: str, child: str, rpy, condition) -> Node:
    """Create an optional static_transform_publisher with use_sim_time=True."""
    return Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name=f'viz_tf_{child}',
        parameters=[{'use_sim_time': True}],
        condition=condition,
        arguments=[
            '--roll', rpy[0],
            '--pitch', rpy[1],
            '--yaw', rpy[2],
            '--frame-id', parent,
            '--child-frame-id', child,
        ],
    )


def generate_launch_description():
    """Launch RViz2 (-d inspector.rviz) and PlotJuggler with use_sim_time=True."""
    description_share = Path(get_package_share_directory('inspector_description'))
    rviz_path = description_share / 'rviz' / 'inspector.rviz'
    urdf_path = description_share / 'urdf' / 'inspector.urdf'
    robot_description = urdf_path.read_text(encoding='utf-8')

    standalone = LaunchConfiguration('standalone')
    launch_plotjuggler = LaunchConfiguration('launch_plotjuggler')
    optical_rpy = ('-1.5708', '0', '-1.5708')
    sim_param = {'use_sim_time': True}

    actions = [
        DeclareLaunchArgument('standalone', default_value='false'),
        DeclareLaunchArgument('launch_plotjuggler', default_value='true'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='viz_robot_state_publisher',
            parameters=[{'robot_description': robot_description}, sim_param],
            condition=IfCondition(standalone),
            output='screen',
        ),
        _static_tf('world', 'odom', ('0', '0', '0'), IfCondition(standalone)),
        _static_tf('rgb_link', 'rgb_optical_frame', optical_rpy, IfCondition(standalone)),
        _static_tf(
            'thermal_link', 'thermal_optical_frame', optical_rpy, IfCondition(standalone)
        ),
        _static_tf('depth_link', 'depth_optical_frame', optical_rpy, IfCondition(standalone)),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', str(rviz_path)],
            parameters=[sim_param],
            output='screen',
        ),
    ]

    if shutil.which('plotjuggler') is not None:
        actions.append(
            Node(
                package='plotjuggler',
                executable='plotjuggler',
                name='plotjuggler',
                parameters=[sim_param],
                condition=IfCondition(launch_plotjuggler),
                output='screen',
            )
        )
    else:
        actions.append(
            LogInfo(
                msg=(
                    'PlotJuggler executable not found; install '
                    'ros-humble-plotjuggler-ros to auto-launch it.'
                ),
                condition=IfCondition(launch_plotjuggler),
            )
        )

    return LaunchDescription(actions)
