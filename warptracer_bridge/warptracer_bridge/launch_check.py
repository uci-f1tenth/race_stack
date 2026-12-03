"""Check that a hard launch and stop on flat ground don't look like a ramp to layer_detector.

The VESC's orientation may lean on its accelerometer, which reads speeding up as nose up.
On flat ground with ~4 m clear ahead (hold the deadman page in AUTO), this stands still
for ~1 s, drives to `speed`, stops after `distance` m by odometry and waits until the car
is at rest, then prints the highest and lowest pitch layer_detector would have averaged.
Above its threshold, mapping would switch to the upper layer on flat ground; below minus
the threshold, a car on the deck would drop to the lower layer.
Run with bringup up: ros2 run warptracer_bridge launch_check
"""

import math
from collections import deque

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu

from warptracer_bridge.layer_detector import PITCH_THRESHOLD, SMOOTHING_SECONDS, pitch_degrees

speed: float = 2.0  # m/s commanded; also try the speeds you will map at
distance: float = 2.0  # m by odometry before commanding a stop
rest_msgs: int = 50  # consecutive zero-speed odom messages (~1 s) = at rest


class LaunchCheck(Node):
    def __init__(self):
        super().__init__("launch_check")
        self.pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Imu, "/sensors/imu/raw", self.on_imu, 100)
        self.phase = "rest"  # rest -> drive -> stop
        self.window = deque()  # (time, pitch) over layer_detector's smoothing window
        self.means = {"rest": [], "drive": [], "stop": []}
        self.last = None
        self.traveled = 0.0
        self.still = 0
        self.done = False

    def on_imu(self, msg):
        q = msg.orientation
        if q.x == q.y == q.z == q.w == 0.0:
            return
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.window.append((t, pitch_degrees(q.x, q.y, q.z, q.w)))
        while self.window[0][0] < t - SMOOTHING_SECONDS:
            self.window.popleft()
        self.means[self.phase].append(sum(p for _, p in self.window) / len(self.window))

    def on_odom(self, msg):
        p = msg.pose.pose.position
        if self.last is not None:
            self.traveled += math.hypot(p.x - self.last[0], p.y - self.last[1])
        self.last = (p.x, p.y)
        self.still = self.still + 1 if msg.twist.twist.linear.x == 0.0 else 0
        if self.phase == "rest" and self.still >= rest_msgs:
            self.phase, self.traveled = "drive", 0.0
        elif self.phase == "drive" and self.traveled >= distance:
            self.phase, self.still = "stop", 0
        elif self.phase == "stop" and self.still >= rest_msgs:
            self.done = True
        cmd = AckermannDriveStamped()
        cmd.drive.speed = speed if self.phase == "drive" else 0.0
        self.pub.publish(cmd)

    def report(self):
        if not self.means["rest"]:
            print("no IMU orientation on /sensors/imu/raw")
            return
        rest = sum(self.means["rest"]) / len(self.means["rest"])
        moving = self.means["drive"] + self.means["stop"]
        high, low = max(moving), min(moving)
        print(f"at rest: pitch {rest:+.2f} deg")
        print(f"driving to {speed:g} m/s and stopping: pitch ({SMOOTHING_SECONDS:g} s means) "
              f"from {low:+.2f} to {high:+.2f} deg; layer_detector switches at +-{PITCH_THRESHOLD:g}")
        if high > PITCH_THRESHOLD:
            print("FALSE CLIMB: mapping on flat ground would switch to the upper layer")
        if low < -PITCH_THRESHOLD:
            print("FALSE DESCENT: a car on the deck would drop to the lower layer")
        if low >= -PITCH_THRESHOLD and high <= PITCH_THRESHOLD:
            print(f"OK: {PITCH_THRESHOLD - max(high, -low):.2f} deg to spare")


def main():
    rclpy.init()
    node = LaunchCheck()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node)
        node.report()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
