"""Unified launch file for STILL Gazebo Sim 8 + adapted TorQ-R1 + optional Nav2 MPPI.

Enforces use_sim_time:=True across every launched node and disables TorQ-R1's
three cameras by default for fast, low-VRAM LiDAR-only sweeps.
"""

from __future__ import annotations

import os
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    desc_share = get_package_share_directory("still_description")
    sim_share = get_package_share_directory("still_sim")
    ros_gz_share = get_package_share_directory("ros_gz_sim")

    env_key = LaunchConfiguration("env").perform(context).upper()
    repo_root = LaunchConfiguration("repo_root").perform(context)
    gui = LaunchConfiguration("gui").perform(context).lower() == "true"
    rviz = LaunchConfiguration("rviz").perform(context).lower() == "true"
    enable_cameras = LaunchConfiguration("enable_cameras").perform(context)
    enable_imu = LaunchConfiguration("enable_imu").perform(context)
    enable_nav = LaunchConfiguration("enable_nav").perform(context).lower() == "true"
    use_amcl = LaunchConfiguration("use_amcl").perform(context).lower() == "true"
    enable_bridge = LaunchConfiguration("enable_risk_bridge").perform(context).lower() == "true"
    sample_rate_hz = float(LaunchConfiguration("sample_rate_hz").perform(context))

    env_yaml = os.path.join(repo_root, "configs", "env", f"{env_key}.yaml")
    with open(env_yaml, "r", encoding="utf-8") as fh:
        ecfg = yaml.safe_load(fh)

    world_path = os.path.join(sim_share, "worlds", f"{ecfg['world_name']}.sdf")
    map_yaml = os.path.join(sim_share, "maps", f"{ecfg['world_name']}.yaml")
    sx, sy, sz, syaw = ecfg["spawn_pose"]
    gx, gy = ecfg["goals"][0]
    lidar_noise = float(ecfg.get("lidar_noise", {}).get("gaussian_stddev", 0.0))

    xacro_file = os.path.join(desc_share, "urdf", "still_robot.urdf.xacro")
    robot_desc = Command([
        "xacro ", xacro_file,
        " enable_cameras:=", enable_cameras,
        " enable_imu:=", enable_imu,
        " enable_contact:=true",
        f" lidar_noise_stddev:={lidar_noise:.4f}",
    ]).perform(context)

    install_share = os.path.dirname(desc_share)
    gz_resource = f"{desc_share}:{install_share}:{sim_share}"

    gz_args = f"-r {world_path}" if gui else f"-r -s --headless-rendering {world_path}"

    actions = [
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", gz_resource),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz_share, "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items(),
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_desc, "use_sim_time": True}],
        ),
        Node(
            package="ros_gz_sim",
            executable="create",
            output="screen",
            arguments=[
                "-name", "still_r1",
                "-topic", "robot_description",
                "-x", str(sx), "-y", str(sy), "-z", str(sz), "-Y", str(syaw),
            ],
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            output="screen",
            parameters=[
                {"config_file": os.path.join(sim_share, "config", "ros_gz_bridge.yaml")},
                {"use_sim_time": True},
            ],
        ),
        # Bridge Gazebo Sim 8's actual scoped contact sensor topic -> /bumper/contacts
        # (gz-sim-contact-system publishes under /world/<w>/model/<m>/link/<l>/sensor/<s>/contact)
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="bumper_contact_bridge",
            output="screen",
            arguments=[
                f"/world/{ecfg['world_name']}/model/still_r1/link/base_footprint/sensor/chassis_contact/contact"
                "@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts"
            ],
            remappings=[
                (
                    f"/world/{ecfg['world_name']}/model/still_r1/link/base_footprint/sensor/chassis_contact/contact",
                    "/bumper/contacts",
                )
            ],
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="still_sim",
            executable="obstacle_controller",
            output="screen",
            parameters=[{"env_config": env_yaml, "use_sim_time": True}],
        ),
        Node(
            package="still_perception",
            executable="feature_node",
            output="screen",
            parameters=[{
                "env_config": env_yaml,
                "goal_x": float(gx),
                "goal_y": float(gy),
                "sample_rate_hz": sample_rate_hz,
                "apply_gaussian_noise": False,  # Gazebo gpu_lidar already applies Gaussian noise once
                "use_sim_time": True,
            }],
        ),
    ]

    if enable_bridge:
        actions.append(
            Node(
                package="still_predictor_bridge",
                executable="risk_bridge",
                output="screen",
                parameters=[{"use_sim_time": True}],
            )
        )

    if enable_nav:
        nav2_params = os.path.join(repo_root, "configs", "nav2", "nav2_mppi_params.yaml")
        nav2_share = get_package_share_directory("nav2_bringup")
        loc_nodes = ["map_server"]
        actions.append(
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                parameters=[{"use_sim_time": True, "yaml_filename": map_yaml}],
            )
        )
        if use_amcl:
            loc_nodes.append("amcl")
            actions.append(
                Node(
                    package="nav2_amcl",
                    executable="amcl",
                    name="amcl",
                    output="screen",
                    parameters=[
                        nav2_params,
                        {
                            "use_sim_time": True,
                            "set_initial_pose": True,
                            "initial_pose": {"x": float(sx), "y": float(sy), "z": 0.0, "yaw": float(syaw)},
                        },
                    ],
                )
            )
        else:
            actions.append(
                Node(
                    package="tf2_ros",
                    executable="static_transform_publisher",
                    name="map_to_odom_tf",
                    arguments=["0", "0", "0", "0", "0", "0", "map", "odom"],
                    parameters=[{"use_sim_time": True}],
                )
            )
        actions.append(
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_localization",
                output="screen",
                parameters=[{"use_sim_time": True, "autostart": True, "node_names": loc_nodes}],
            )
        )
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(nav2_share, "launch", "navigation_launch.py")),
                launch_arguments={
                    "use_sim_time": "true",
                    "params_file": nav2_params,
                }.items(),
            )
        )

    if rviz:
        bringup_share = get_package_share_directory("still_bringup")
        rviz_cfg = os.path.join(bringup_share, "rviz", "still_nav.rviz")
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_cfg],
                parameters=[{"use_sim_time": True}],
            )
        )

    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("env", default_value="A", description="Environment key: A, B, C, or U"),
        DeclareLaunchArgument("repo_root", default_value="/home/akszayan/STILL_ws"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("enable_cameras", default_value="false"),
        DeclareLaunchArgument("enable_imu", default_value="true"),
        DeclareLaunchArgument("enable_nav", default_value="false"),
        DeclareLaunchArgument("use_amcl", default_value="true"),
        DeclareLaunchArgument("enable_risk_bridge", default_value="true"),
        DeclareLaunchArgument("sample_rate_hz", default_value="10.0"),
        OpaqueFunction(function=_launch_setup),
    ])
