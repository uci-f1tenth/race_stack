"""One Cartographer map per track layer, built or localized in from one scan stream.

Run with launch/layered_mapping.launch.py, which starts one cartographer_node and
one occupancy grid node per layer in namespace layer_N (map frame layer_N_map),
plus layer_detector, which publishes the layer the car is on to /layer.

This node forwards /scan and /odom to the car's layer. A
Cartographer trajectory cannot be paused (odometry across the gap smears the map),
so the layer's trajectory is finished when the car leaves and a new one starts
when it returns, at the car's current pose carried over from the layer it left.

On slopes, beams the IMU says are tilted more than max_beam_tilt (2 deg) from level
are dropped: they shoot over the walls or into the road.

Frames: map is shared by all layers and each layer_N_map is fixed in it. When
mapping, map is odom at the first scan and layer_N_map is where the car stood on
first reaching layer N; when localizing, both come from the saved map.
map -> odom follows the active layer's tracked pose.

mode:=mapping (default): call ~/write_state (cartographer_ros_msgs/WriteState,
filename = a path prefix) to finish and save <prefix>_layer_N.pbstream for each
layer plus <prefix>_layers.json, holding the layer frames and the driven path
(map pose, IMU pitch and layer per scan) that WarpTracer builds a track from.
export_maps calls it, then saves the grids.

mode:=localization map:=<prefix> loads those files. Cartographer finds the car on
the map of the layer it starts on (layer_detector's initial_layer); every later
layer starts from the carried-over pose.
"""
import json
import math
import os
import signal
import time
from bisect import bisect_left
from collections import deque

import rclpy
from ament_index_python.packages import get_package_share_directory
import numpy as np
from cartographer_ros_msgs.srv import FinishTrajectory, StartTrajectory, WriteState
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Int32
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from warptracer_bridge.layer_detector import pitch_degrees

# Without scans for this long in wall time (sim time stops with the replay), the run
# is over: finish the active trajectory.
IDLE_SECONDS = 3.0
ODOM_HISTORY_SECONDS = 2.0


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def compose(a, b):
    """Planar pose b, given in a's frame, expressed in a's parent frame."""
    x, y, yaw = a
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * b[0] - s * b[1], y + s * b[0] + c * b[1], yaw + b[2]


def inverse(a):
    x, y, yaw = a
    c, s = math.cos(yaw), math.sin(yaw)
    return -c * x - s * y, s * x - c * y, -yaw


def stamp_seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


def transform(stamp, parent, child, pose):
    message = TransformStamped()
    message.header.stamp = stamp
    message.header.frame_id = parent
    message.child_frame_id = child
    message.transform.translation.x, message.transform.translation.y = pose[0], pose[1]
    message.transform.rotation.z = math.sin(pose[2] / 2.0)
    message.transform.rotation.w = math.cos(pose[2] / 2.0)
    return message


class LayerMapper(Node):
    def __init__(self):
        super().__init__("layer_mapper")
        self.declare_parameter("layers", 2)
        self.declare_parameter("mode", "mapping")
        self.declare_parameter("map", "")
        self.declare_parameter("imu_topic", "/sensors/imu/raw")
        self.declare_parameter("configuration_directory",
                               os.path.join(get_package_share_directory("roboracer_slam"), "config"))
        value = lambda name: self.get_parameter(name).value
        self.mode = value("mode")
        if self.mode not in ("mapping", "localization"):
            raise ValueError(f"mode must be mapping or localization, not {self.mode}")
        self.mapping = self.mode == "mapping"
        self.names = [f"layer_{n}" for n in range(int(value("layers")))]
        self.directory = value("configuration_directory")
        suffix = "" if self.mapping else "_localization"
        self.configurations = [f"roboracer_cartographer_{name}{suffix}.lua" for name in self.names]

        # Each layer_N_map in map, as (x, y, yaw); None until mapping first reaches it.
        self.frames = [None] * len(self.names)
        if not self.mapping:
            if not value("map"):
                raise ValueError("Localization needs map:=<prefix> of a saved layered map")
            with open(f"{value('map')}_layers.json") as f:
                saved = json.load(f)
            if len(saved["frames"]) != len(self.names) or None in saved["frames"]:
                raise ValueError(f"The saved map has frames {saved['frames']} for {len(self.names)} layers")
            self.frames = [tuple(frame) for frame in saved["frames"]]

        self.scan_out = [self.create_publisher(LaserScan, f"/{n}/scan", 100) for n in self.names]
        self.odom_out = [self.create_publisher(Odometry, f"/{n}/odom", 100) for n in self.names]
        self.finish_clients = [self.create_client(FinishTrajectory, f"/{n}/finish_trajectory") for n in self.names]
        self.start_clients = [self.create_client(StartTrajectory, f"/{n}/start_trajectory") for n in self.names]
        self.write_clients = [self.create_client(WriteState, f"/{n}/write_state") for n in self.names]
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self.tf_broadcaster = TransformBroadcaster(self)
        for layer, name in enumerate(self.names):
            self.create_subscription(PoseStamped, f"/{name}/tracked_pose",
                                     lambda message, layer=layer: self.on_tracked_pose(layer, message), 100)

        self.trajectory = [None] * len(self.names)
        self.odom = deque()  # (time, pose) in odom, for matching tracked poses by stamp
        # Map starts as odom when mapping; a localizing car is nowhere until Cartographer finds it.
        self.map_to_odom = (0.0, 0.0, 0.0) if self.mapping else None
        self.declare_parameter("max_beam_tilt", 2.0)
        self.max_rise = math.sin(math.radians(float(value("max_beam_tilt"))))
        self.pitch = 0.0
        self.tilt = (0.0, 0.0)  # Upward (z) component of the body's X and Y axes
        self.layer = 0
        self.active = None
        self.starting = False
        self.finished = False
        self.last_scan = None
        self.path = {key: [] for key in ("time", "x", "y", "yaw", "pitch", "layer")}
        if not self.mapping:
            self.publish_frames()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Int32, "/layer", self.on_layer, latched)
        self.create_subscription(Odometry, "/odom", self.on_odom, 100)
        self.create_subscription(Imu, value("imu_topic"), self.on_imu, 100)
        self.create_subscription(LaserScan, "/scan", self.on_scan, 100)
        # Its own group, so its awaits on Cartographer's services can complete meanwhile.
        self.create_service(WriteState, "~/write_state", self.on_write_state,
                            callback_group=MutuallyExclusiveCallbackGroup())
        if self.mapping:
            self.create_timer(0.5, self.check_idle, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"{self.mode.capitalize()} {len(self.names)} layers with "
                               f"{self.directory}/{self.configurations[0]} and the rest")

    def on_layer(self, message):
        if not 0 <= message.data < len(self.names):
            self.get_logger().error(f"Layer {message.data} is out of range; ignoring it")
            return
        self.layer = message.data

    def on_imu(self, message):
        q = message.orientation
        self.pitch = math.radians(pitch_degrees(q.x, q.y, q.z, q.w))
        self.tilt = (2.0 * (q.x * q.z - q.w * q.y), 2.0 * (q.y * q.z + q.w * q.x))

    def level_beams(self, message):
        """The scan with beams tilted more than max_beam_tilt from level dropped (as inf).

        On a slope the level LiDAR's forward and rear beams shoot over the walls or into the
        road, but its side beams stay level and still see the walls. Assumes the laser is
        mounted level, facing forward.
        """
        if self.max_rise <= 0.0 or math.hypot(*self.tilt) <= self.max_rise:
            return message
        angles = message.angle_min + message.angle_increment * np.arange(len(message.ranges))
        rise = self.tilt[0] * np.cos(angles) + self.tilt[1] * np.sin(angles)
        ranges = np.asarray(message.ranges, dtype=np.float32)
        ranges[np.abs(rise) > self.max_rise] = np.inf
        level = LaserScan(header=message.header, angle_min=message.angle_min, angle_max=message.angle_max,
                          angle_increment=message.angle_increment, time_increment=message.time_increment,
                          scan_time=message.scan_time, range_min=message.range_min,
                          range_max=message.range_max, intensities=message.intensities)
        level.ranges = ranges.tolist()
        return level

    def on_odom(self, message):
        p = message.pose.pose.position
        t = stamp_seconds(message.header.stamp)
        if self.odom and t < self.odom[-1][0]:
            self.odom.clear()  # Time went backwards: a new replay.
        self.odom.append((t, (p.x, p.y, yaw_of(message.pose.pose.orientation))))
        while self.odom[0][0] < t - ODOM_HISTORY_SECONDS:
            self.odom.popleft()
        # Only the active layer has a trajectory to take it.
        if self.active is not None:
            self.odom_out[self.active].publish(message)

    def odom_at(self, t):
        times = [sample[0] for sample in self.odom]
        index = min(bisect_left(times, t), len(times) - 1)
        if index > 0 and t - times[index - 1] < times[index] - t:
            index -= 1
        return self.odom[index][1]

    def on_tracked_pose(self, layer, message):
        # While a layer is inactive or restarting, its pose is only an extrapolated guess.
        if layer != self.active or self.starting or self.trajectory[layer] is None or not self.odom:
            return
        p = message.pose.position
        car = compose(self.frames[layer], (p.x, p.y, yaw_of(message.pose.orientation)))
        self.map_to_odom = compose(car, inverse(self.odom_at(stamp_seconds(message.header.stamp))))
        self.tf_broadcaster.sendTransform(transform(message.header.stamp, "map", "odom", self.map_to_odom))

    def car_in_map(self, t):
        """The car in map at time t: the latest map -> odom moved on by odometry; None before localization."""
        if self.map_to_odom is None:
            return None
        return compose(self.map_to_odom, self.odom_at(t))

    def on_scan(self, message):
        if not self.odom or self.finished:
            return
        self.last_scan = time.monotonic()
        stamp = stamp_seconds(message.header.stamp)
        car = self.car_in_map(stamp)
        if self.layer != self.active:
            self.switch_to(self.layer, car, message.header.stamp)
        if self.starting:
            return
        self.scan_out[self.active].publish(self.level_beams(message))
        if self.mapping and car is not None:
            yaw = math.atan2(math.sin(car[2]), math.cos(car[2]))
            for key, value in zip(self.path, (stamp, car[0], car[1], yaw, self.pitch, self.active)):
                self.path[key].append(value)

    def switch_to(self, layer, car, stamp):
        """Start the layer's next trajectory where the car is (in map), from the layer it left.

        The car's pose comes from the layer it is leaving, scan-matched up to the switch,
        rather than from odometry over the whole time away from this layer.
        """
        old, self.active = self.active, layer
        if old is not None:
            self.finish(old)
        if self.frames[layer] is None:
            # Mapping reaches the layer for the first time: its map starts where the car is.
            self.frames[layer] = car
            self.publish_frames(stamp)
            self.start(layer, None)
        elif car is None:
            self.get_logger().info(f"{self.names[layer]}: no pose yet; Cartographer will search the map")
            self.start(layer, None)
        else:
            self.start(layer, compose(inverse(self.frames[layer]), car))

    def finish(self, layer):
        if self.trajectory[layer] is None:
            future = Future()
            future.set_result(None)
            return future  # Still starting; Cartographer never made the trajectory.
        self.get_logger().info(f"{self.names[layer]}: finishing trajectory {self.trajectory[layer]}")
        request = FinishTrajectory.Request(trajectory_id=self.trajectory[layer])
        return self.finish_clients[layer].call_async(request)

    def start(self, layer, pose):
        request = StartTrajectory.Request()
        request.configuration_directory = self.directory
        request.configuration_basename = self.configurations[layer]
        if pose is not None:
            # Cartographer places the initial pose relative to the referenced trajectory's
            # first node, not its last. Trajectory 0's first node is the layer map's origin.
            request.use_initial_pose = True
            request.relative_to_trajectory_id = 0
            x, y, yaw = pose
            request.initial_pose.position.x, request.initial_pose.position.y = x, y
            request.initial_pose.orientation.z = math.sin(yaw / 2.0)
            request.initial_pose.orientation.w = math.cos(yaw / 2.0)
        self.starting = True
        future = self.start_clients[layer].call_async(request)
        future.add_done_callback(lambda done, layer=layer: self.on_started(layer, done))

    def on_started(self, layer, future):
        response = future.result()
        self.starting = False
        if response.status.code != 0:
            self.get_logger().error(f"{self.names[layer]}: start_trajectory failed: {response.status.message}")
            return
        self.trajectory[layer] = response.trajectory_id
        self.get_logger().info(f"{self.names[layer]}: trajectory {response.trajectory_id}")

    def publish_frames(self, stamp=None):
        stamp = stamp or self.get_clock().now().to_msg()
        self.static_broadcaster.sendTransform([transform(stamp, "map", f"{name}_map", frame)
                                               for name, frame in zip(self.names, self.frames) if frame])

    def check_idle(self):
        if self.finished or self.last_scan is None or self.starting:
            return
        if time.monotonic() - self.last_scan > IDLE_SECONDS:
            self.finished = True
            self.finish(self.active)
            self.get_logger().info("No scans for a while; finished the active trajectory. "
                                   "Save with export_maps, or Ctrl+C and relaunch to map another replay.")

    async def on_write_state(self, request, response):
        def fail(message):
            self.get_logger().error(message)
            response.status.code, response.status.message = 2, message
            return response

        if not self.mapping:
            return fail("Only mapping saves a map")
        if self.active is None:
            return fail("Nothing mapped yet")
        prefix = request.filename
        if not self.finished:
            self.finished = True
            await self.finish(self.active)
        for layer, name in enumerate(self.names):
            if self.trajectory[layer] is None:
                return fail(f"{name} was never mapped")
            result = await self.write_clients[layer].call_async(WriteState.Request(
                filename=f"{prefix}_{name}.pbstream", include_unfinished_submaps=True))
            if result.status.code != 0:
                return fail(f"{name}: write_state failed: {result.status.message}")
        path = {key: [round(value, 5) for value in values] for key, values in self.path.items()}
        with open(f"{prefix}_layers.json", "w") as f:
            json.dump({"layers": len(self.names), "frames": self.frames,
                       "maps": [f"{os.path.basename(prefix)}_{name}.yaml" for name in self.names],
                       "path": path}, f)
        message = f"Saved {prefix}_layer_N.pbstream and {prefix}_layers.json ({len(path['time'])} path samples)"
        self.get_logger().info(message)
        response.status.code, response.status.message = 0, message
        return response


def main():
    rclpy.init()
    node = LayerMapper()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl+C reaches this process twice under ros2 launch (terminal and launch), and the
        # first can shut the context down; ignore the second, and let the node end with the process.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if rclpy.ok():
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
