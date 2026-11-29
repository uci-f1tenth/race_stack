"""One Cartographer per layer of a layered track, fed by layer_mapper and layer_detector.

On the car (bringup running; drive slowly over every layer, then save with export_maps):
    ros2 launch warptracer_bridge layered_mapping.launch.py
    ros2 run warptracer_bridge export_maps --ros-args -p output:=/home/f1t/track
Localize on the saved map (initial_layer: the layer the car is put down on):
    ros2 launch warptracer_bridge layered_mapping.launch.py mode:=localization map:=/home/f1t/track

Humble Cartographer cannot delete trajectories, so restart this before mapping
again. layered_replay.launch.py runs it with a WarpTracer replay.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def nodes(context):
    value = lambda name: LaunchConfiguration(name).perform(context)
    layers, mode, saved = int(value("layers")), value("mode"), value("map")
    sim_time = {"use_sim_time": value("use_sim_time").lower() == "true"}
    config_dir = FindPackageShare("roboracer_slam").perform(context) + "/config"
    suffix = "_localization" if mode == "localization" else ""
    result = []
    for layer in range(layers):
        namespace = f"layer_{layer}"
        arguments = ["-configuration_directory", config_dir,
                     "-configuration_basename", f"roboracer_cartographer_{namespace}{suffix}.lua",
                     # layer_mapper starts every trajectory itself.
                     "-start_trajectory_with_default_topics=false"]
        if mode == "localization":
            arguments += ["-load_state_filename", f"{saved}_{namespace}.pbstream"]
        result.append(Node(
            package="cartographer_ros", executable="cartographer_node", namespace=namespace,
            name="cartographer_node", output="screen", parameters=[sim_time], arguments=arguments))
        result.append(Node(
            package="cartographer_ros", executable="cartographer_occupancy_grid_node", namespace=namespace,
            name="cartographer_occupancy_grid_node", output="screen", parameters=[sim_time],
            arguments=["-resolution", "0.05"]))
    result.append(Node(package="warptracer_bridge", executable="layer_detector", output="screen",
                       parameters=[sim_time, {"layers": layers, "initial_layer": int(value("initial_layer"))}]))
    result.append(Node(package="warptracer_bridge", executable="layer_mapper", output="screen",
                       parameters=[sim_time, {"layers": layers, "mode": mode, "map": saved,
                                                 "max_beam_tilt": float(value("max_beam_tilt"))}]))
    return result


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("layers", default_value="2"),
        DeclareLaunchArgument("mode", default_value="mapping", description="mapping or localization"),
        DeclareLaunchArgument("map", default_value="", description="Saved map prefix, for localization"),
        DeclareLaunchArgument("initial_layer", default_value="0", description="Layer the car starts on"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("max_beam_tilt", default_value="2.0"),
        OpaqueFunction(function=nodes),
    ])
