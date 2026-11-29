"""Publish a WarpTracer .npz recording as ROS 2 topics, as the car would.

Run: ros2 run warptracer_bridge replay --ros-args -p recording:=/data/bridge.npz

base_link is the rear-axle center, as on the real car, so base_link -> laser
matches race_stack's mount (REAL_CAR_MOUNT) for current WarpTracer recordings.
Like the car it publishes /scan, /odom (plus odom -> base_link) and the VESC IMU
on /sensors/imu/raw (orientation, gyro in deg/s, gravity in g), from which
layer_detector judges the layer.

Odometry is exact unless the noise parameters are set: odom_scale_error (wheel
speed reads this fraction long), gyro_bias (rad/s) and gyro_noise (rad/s, per
scan) dead-reckon it from the true start pose, as the car's imu_odom would.
pitch_noise (degrees, per scan) disturbs the IMU's pitch.
"""
import json
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

# ROS treats time zero as "latest available", so the first scan cannot use it.
STAMP_OFFSET = 1.0
MOUNT_TOLERANCE = 1e-3  # meters
# The real car's base_link -> laser offset, as roboracer_slam's launch files publish it.
REAL_CAR_MOUNT = np.array([0.2733, 0.0, 0.096])


def quat_conjugate(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def quat_multiply(a, b):
    """Hamilton product of XYZW quaternions."""
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv),
                           aw * bw - np.sum(av * bv, axis=-1, keepdims=True)], axis=-1)


def quat_rotate(q, v):
    t = 2.0 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * t + np.cross(q[..., :3], t)


def quat_about(axis, angle):
    """XYZW rotations by each angle about one axis."""
    half = 0.5 * np.asarray(angle, dtype=np.float64)
    return np.concatenate([np.sin(half)[..., None] * np.asarray(axis, dtype=np.float64),
                           np.cos(half)[..., None]], axis=-1)


def heading(q):
    """Yaw of the body X axis projected onto the ground."""
    forward = quat_rotate(q, np.array([1.0, 0.0, 0.0]))
    return np.arctan2(forward[..., 1], forward[..., 0])


class Recording:
    """Scans with the rear axle's pose and body-frame velocity at each scan time."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        self.metadata = json.loads(str(arrays["metadata_json"]))
        self.times = arrays["lidar_times"].astype(np.float64)
        self.ranges = arrays["lidar_ranges"].astype(np.float64)
        self.valid = arrays["lidar_valid"].astype(bool)
        self._load_angles(arrays["lidar_directions"].astype(np.float64))
        self._load_motion(arrays)

    def _load_angles(self, directions):
        if np.abs(directions[:, 2]).max() > 1e-6:
            raise ValueError("LaserScan needs a planar LiDAR; rays leave the sensor XY plane")
        angles = np.arctan2(directions[:, 1], directions[:, 0])
        steps = np.diff(angles)
        if len(steps) == 0 or np.ptp(steps) > 1e-5:
            raise ValueError("LaserScan needs evenly spaced beams")
        self.angle_min, self.angle_max = float(angles[0]), float(angles[-1])
        self.angle_increment = float(steps.mean())

    def _load_motion(self, arrays):
        pose_times = arrays["times"].astype(np.float64)
        poses = arrays["poses"].astype(np.float64)
        sensors = arrays["lidar_poses"].astype(np.float64)
        if pose_times[0] != self.times[0]:
            raise ValueError("Car poses and scans must start at the same time")

        # Recorded poses are the chassis center; base_link is half a wheelbase behind it.
        self.rear_axle = np.array([-0.5 * float(self.metadata["drive"]["wheelbase"]), 0.0, 0.0])

        # The first car pose and first scan share a time, which gives the mount.
        inverse = quat_conjugate(poses[0, 3:])
        self.mount_position = quat_rotate(inverse, sensors[0, :3] - poses[0, :3]) - self.rear_axle
        self.mount_rotation = quat_multiply(inverse, sensors[0, 3:])

        self.base_rotations = quat_multiply(sensors[:, 3:], quat_conjugate(self.mount_rotation))
        self.base_positions = sensors[:, :3] - quat_rotate(self.base_rotations, self.mount_position)
        self._check_mount(pose_times, poses)

        # Recorded velocities are world-frame [linear, angular] at the chassis center;
        # odometry twist is body-frame, at base_link.
        world = np.stack([np.interp(self.times, pose_times, arrays["velocities"][:, axis])
                          for axis in range(6)], axis=1)
        lever = quat_rotate(self.base_rotations, self.rear_axle)
        inverse = quat_conjugate(self.base_rotations)
        self.linear = quat_rotate(inverse, world[:, :3] + np.cross(world[:, 3:], lever))
        self.angular = quat_rotate(inverse, world[:, 3:])

    def odometry(self, scale_error=0.0, gyro_bias=0.0, gyro_noise=0.0, seed=0):
        """Planar odometry (x, y, yaw; z = 0) and its body twist at each scan, as the car's imu_odom.

        Each step's true ground-plane displacement is scaled by 1 + scale_error and its
        heading change gets the gyro errors; with no errors it is the true ground-plane pose.
        """
        rng = np.random.default_rng(seed)
        dt = np.diff(self.times)
        yaw = np.unwrap(heading(self.base_rotations))
        true_turn = np.diff(yaw)
        turn = true_turn + (gyro_bias + gyro_noise * rng.standard_normal(len(dt))) * dt
        odom_yaw = np.r_[yaw[0], yaw[0] + np.cumsum(turn)]
        # Each true step in the frame of its true mid-step heading, replayed along the noisy one.
        mid, odom_mid = yaw[:-1] + 0.5 * true_turn, odom_yaw[:-1] + 0.5 * turn
        step = np.diff(self.base_positions[:, :2], axis=0)
        forward = np.cos(mid) * step[:, 0] + np.sin(mid) * step[:, 1]
        left = -np.sin(mid) * step[:, 0] + np.cos(mid) * step[:, 1]
        c, s = np.cos(odom_mid), np.sin(odom_mid)
        moved = (1.0 + scale_error) * np.stack([c * forward - s * left, s * forward + c * left], axis=1)
        positions = np.zeros((len(self.times), 3))
        positions[:, :2] = self.base_positions[0, :2] + np.r_[np.zeros((1, 2)), np.cumsum(moved, axis=0)]
        rotations = quat_about([0.0, 0.0, 1.0], odom_yaw)
        linear = np.zeros((len(self.times), 3))
        linear[1:, :2] = np.stack([c * moved[:, 0] + s * moved[:, 1], -s * moved[:, 0] + c * moved[:, 1]], axis=1) / dt[:, None]
        angular = np.zeros((len(self.times), 3))
        angular[1:, 2] = turn / dt
        return positions, rotations, linear, angular

    def imu_rotations(self, pitch_noise=0.0, seed=0):
        """Body rotations with white noise of pitch_noise degrees about the body Y axis."""
        if pitch_noise == 0.0:
            return self.base_rotations
        noise = np.radians(pitch_noise) * np.random.default_rng(seed + 1).standard_normal(len(self.times))
        return quat_multiply(self.base_rotations, quat_about([0.0, 1.0, 0.0], noise))

    def matches_real_car(self):
        return np.abs(self.mount_position - REAL_CAR_MOUNT).max() < MOUNT_TOLERANCE

    def _check_mount(self, pose_times, poses):
        indices = np.searchsorted(self.times, pose_times)
        indices = np.minimum(indices, len(self.times) - 1)
        shared = np.abs(self.times[indices] - pose_times) < 1e-9
        centers = self.base_positions + quat_rotate(self.base_rotations, -self.rear_axle)
        error = np.linalg.norm(centers[indices[shared]] - poses[shared, :3], axis=1).max()
        if error > MOUNT_TOLERANCE:
            raise ValueError(f"Car pose from scans is {error:.4f} m from the recorded pose")


class ReplayNode(Node):
    def __init__(self):
        super().__init__("warptracer_replay")
        self.declare_parameter("recording", "")
        self.declare_parameter("rate", 1.0)
        self.declare_parameter("odom_scale_error", 0.0)
        self.declare_parameter("gyro_bias", 0.0)
        self.declare_parameter("gyro_noise", 0.0)
        self.declare_parameter("pitch_noise", 0.0)
        self.declare_parameter("seed", 0)
        self.declare_parameter("start", 0.0)  # seconds into the recording to start at
        self.declare_parameter("duration", 0.0)  # seconds of the recording to replay; 0 for the rest
        value = lambda name: self.get_parameter(name).value
        path = value("recording")
        self.rate = float(value("rate"))
        if not path:
            raise ValueError("Set the recording parameter to a WarpTracer .npz file")
        if self.rate <= 0.0:
            raise ValueError("rate must be positive")
        self.recording = Recording(path)
        seed = int(value("seed"))
        self.odom = self.recording.odometry(float(value("odom_scale_error")), float(value("gyro_bias")),
                                            float(value("gyro_noise")), seed)
        self.imu_rotations = self.recording.imu_rotations(float(value("pitch_noise")), seed)

        self.clock_publisher = self.create_publisher(Clock, "/clock", 10)
        self.scan_publisher = self.create_publisher(LaserScan, "/scan", 10)
        self.odom_publisher = self.create_publisher(Odometry, "/odom", 10)
        self.imu_publisher = self.create_publisher(Imu, "/sensors/imu/raw", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)

    def _transform(self, stamp, parent, child, position, rotation):
        message = TransformStamped()
        message.header.stamp = stamp
        message.header.frame_id = parent
        message.child_frame_id = child
        t, r = message.transform.translation, message.transform.rotation
        t.x, t.y, t.z = (float(value) for value in position)
        r.x, r.y, r.z, r.w = (float(value) for value in rotation)
        return message

    def _scan(self, stamp, index, period):
        recording = self.recording
        lidar = recording.metadata["lidar"]
        message = LaserScan()
        message.header.stamp = stamp
        message.header.frame_id = "laser"
        message.angle_min = recording.angle_min
        message.angle_max = recording.angle_max
        message.angle_increment = recording.angle_increment
        message.time_increment = 0.0  # WarpTracer scans are instantaneous.
        message.scan_time = period
        message.range_min = float(lidar["near"])
        message.range_max = float(lidar["far"])
        # A beam with no return is reported at range_max, not inf: Cartographer drops inf, but
        # clears free space along a beam past its max_range (missing_data_ray_length). On the
        # bridge slope the forward beams pass over the walls, and without them the car's own
        # path on the deck stayed low-confidence free (unknown in a trinary map).
        message.ranges = np.where(recording.valid[index], recording.ranges[index],
                                  message.range_max).astype(float).tolist()
        return message

    def _odometry(self, stamp, index):
        positions, rotations, linear, angular = self.odom
        message = Odometry()
        message.header.stamp = stamp
        message.header.frame_id = "odom"
        message.child_frame_id = "base_link"
        p, q = message.pose.pose.position, message.pose.pose.orientation
        p.x, p.y, p.z = (float(value) for value in positions[index])
        q.x, q.y, q.z, q.w = (float(value) for value in rotations[index])
        v, w = message.twist.twist.linear, message.twist.twist.angular
        v.x, v.y, v.z = (float(value) for value in linear[index])
        w.x, w.y, w.z = (float(value) for value in angular[index])
        return message

    def _imu(self, stamp, index):
        """The VESC's units: gyro in deg/s, acceleration in g (gravity only; no dynamics)."""
        rotation = self.imu_rotations[index]
        message = Imu()
        message.header.stamp = stamp
        message.header.frame_id = "imu"
        q = message.orientation
        q.x, q.y, q.z, q.w = (float(value) for value in rotation)
        w = np.degrees(self.recording.angular[index])
        message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z = (float(v) for v in w)
        g = quat_rotate(quat_conjugate(rotation), np.array([0.0, 0.0, 1.0]))
        a = message.linear_acceleration
        a.x, a.y, a.z = (float(value) for value in g)
        return message

    def run(self):
        recording = self.recording
        skip, duration = (float(self.get_parameter(name).value) for name in ("start", "duration"))
        begin = recording.times[0] + skip
        end = begin + duration if duration > 0.0 else recording.times[-1]
        indices = np.flatnonzero((recording.times >= begin) & (recording.times <= end))
        times = recording.times[indices]
        period = float(np.median(np.diff(times)))
        scans_per_second = max(1, round(1.0 / period))
        self.get_logger().info(
            f"Replaying {len(times)} scans over {times[-1] - times[0]:.1f} s at {self.rate:g}x; "
            f"mount {np.round(recording.mount_position, 4).tolist()}")
        if not recording.matches_real_car():
            self.get_logger().warn(
                f"base_link -> laser differs from the real car's {REAL_CAR_MOUNT.tolist()}; "
                "re-record with current WarpTracer")

        positions, rotations = self.odom[:2]
        start = time.monotonic()
        for index, scan_time in zip(indices, times):
            if not rclpy.ok():
                return
            delay = start + (scan_time - times[0]) / self.rate - time.monotonic()
            if delay > 0.0:
                time.sleep(delay)
            stamp = Time(seconds=float(scan_time) + STAMP_OFFSET).to_msg()
            clock = Clock()
            clock.clock = stamp
            self.clock_publisher.publish(clock)
            # A new replay moves the clock backwards, which can clear a viewer's
            # transforms, so this follows the clock and repeats instead of latching once.
            if index % scans_per_second == 0:
                self.static_broadcaster.sendTransform(self._transform(
                    stamp, "base_link", "laser", recording.mount_position, recording.mount_rotation))
            # IMU before the scan, so layer_detector can switch layers in time for it.
            self.imu_publisher.publish(self._imu(stamp, index))
            # Transform first, so a scan's pose is available when the scan arrives.
            self.tf_broadcaster.sendTransform(self._transform(
                stamp, "odom", "base_link", positions[index], rotations[index]))
            self.odom_publisher.publish(self._odometry(stamp, index))
            self.scan_publisher.publish(self._scan(stamp, index, period))
        self.get_logger().info("Replay finished")


def main():
    rclpy.init()
    node = ReplayNode()
    try:
        node.run()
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
