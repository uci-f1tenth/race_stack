"""Fresh per-layer Cartographers plus one WarpTracer replay, as a single repeatable run.

Cartographer cannot delete trajectories, so every replay needs new mapper nodes.
This starts them, waits for them to come up, then starts the replay:
    ros2 launch warptracer_bridge layered_replay.launch.py recording:=/data/bridge.npz
Odometry noise (see replay): odom_scale_error:=0.02 gyro_bias:=0.001 gyro_noise:=0.02
Localize instead of mapping: mode:=localization map:=/maps/bridge

The maps stay up after the replay ends; save them with export_maps, then press
Ctrl+C and run it again.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

REPLAY = {"recording": "/data/bridge.npz", "rate": "1.0",
          "odom_scale_error": "0.0", "gyro_bias": "0.0", "gyro_noise": "0.0", "pitch_noise": "0.0", "seed": "0",
          "start": "0.0", "duration": "0.0"}
MAPPING = {"mode": "mapping", "map": "", "layers": "2", "initial_layer": "0", "max_beam_tilt": "2.0"}


def generate_launch_description():
    mappers = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("warptracer_bridge"), "launch", "layered_mapping.launch.py"])),
        launch_arguments={**{name: LaunchConfiguration(name) for name in MAPPING}, "use_sim_time": "true"}.items())
    replay = Node(
        package="warptracer_bridge", executable="replay", output="screen",
        parameters=[{name: LaunchConfiguration(name) for name in REPLAY}])
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=default) for name, default in {**REPLAY, **MAPPING}.items()],
        DeclareLaunchArgument("startup_delay", default_value="3.0",
                              description="Seconds to let the mappers come up before the replay starts"),
        mappers,
        TimerAction(period=LaunchConfiguration("startup_delay"), actions=[replay]),
    ])
