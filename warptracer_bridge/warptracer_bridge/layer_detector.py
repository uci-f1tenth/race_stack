"""Publish the track layer the car is on, judged live from IMU pitch.

A climb selects the layer above as soon as it starts. The layer below returns only
once a descent has finished, because the car is still up top when its nose first
tips down. Every ramp is assumed to join adjacent layers, so the layer is the
number of climbs minus finished descents. Height is not used: estimating it from
pitch and speed drifts.

Run: ros2 run warptracer_bridge layer_detector --ros-args -p initial_layer:=0
It reads orientation from sensor_msgs/Imu (the VESC's /sensors/imu/raw on the car,
which the replay imitates) and publishes the layer, latched, on /layer.
"""
import math
from collections import deque

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu
from std_msgs.msg import Int32

PITCH_THRESHOLD = 2.0  # degrees
SMOOTHING_SECONDS = 0.5


def pitch_degrees(x, y, z, w):
    """Nose-up pitch of an XYZW body rotation whose body X axis points forward."""
    return math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (x * z - w * y)))))


class LayerDetector:
    """Layer from a stream of (time, pitch) samples, averaged over a trailing window."""

    def __init__(self, layers=2, layer=0, threshold=PITCH_THRESHOLD, smoothing=SMOOTHING_SECONDS):
        if not 0 <= layer < layers:
            raise ValueError(f"Initial layer {layer} is not one of {layers} layers")
        self.layers, self.layer = layers, layer
        self.threshold, self.smoothing = threshold, smoothing
        self.window = deque()
        self.total = 0.0
        self.climbing = self.descending = False

    def update(self, time, pitch):
        self.window.append((time, pitch))
        self.total += pitch
        while self.window[0][0] < time - self.smoothing:
            self.total -= self.window.popleft()[1]
        mean = self.total / len(self.window)
        if mean > self.threshold:
            if not self.climbing:
                self.layer = min(self.layer + 1, self.layers - 1)
            self.climbing, self.descending = True, False
        elif mean < -self.threshold:
            self.climbing, self.descending = False, True
        else:
            if self.descending:
                self.layer = max(self.layer - 1, 0)
            self.climbing = self.descending = False
        return self.layer


class LayerDetectorNode(Node):
    def __init__(self):
        super().__init__("layer_detector")
        self.declare_parameter("imu_topic", "/sensors/imu/raw")
        self.declare_parameter("layers", 2)
        self.declare_parameter("initial_layer", 0)
        self.declare_parameter("threshold", PITCH_THRESHOLD)
        self.declare_parameter("smoothing", SMOOTHING_SECONDS)
        value = lambda name: self.get_parameter(name).value
        self.detector = LayerDetector(int(value("layers")), int(value("initial_layer")),
                                      float(value("threshold")), float(value("smoothing")))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(Int32, "/layer", latched)
        self.publisher.publish(Int32(data=self.detector.layer))
        self.create_subscription(Imu, value("imu_topic"), self.on_imu, 100)
        self.warned = False

    def on_imu(self, message):
        q = message.orientation
        if q.x == q.y == q.z == q.w == 0.0:
            if not self.warned:
                self.get_logger().error("IMU messages carry no orientation; cannot judge pitch")
                self.warned = True
            return
        stamp = message.header.stamp.sec + 1e-9 * message.header.stamp.nanosec
        old = self.detector.layer
        if self.detector.update(stamp, pitch_degrees(q.x, q.y, q.z, q.w)) != old:
            self.publisher.publish(Int32(data=self.detector.layer))
            self.get_logger().info(f"t={stamp:.2f} s: car is on layer {self.detector.layer}")


def main():
    rclpy.init()
    node = LayerDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
