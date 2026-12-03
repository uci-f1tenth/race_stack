"""Print the VESC IMU's pitch and roll twice a second, as layer_detector reads them.

On a level floor the numbers are the mount offset (turn the car around and average the
two readings to cancel a sloping floor). With both front wheels on a block, pitch must
rise to about asin(block height / 0.32 m wheelbase), +9 deg for 5 cm, while roll stays;
with both left wheels on it, roll must go positive. If the other number moves, or the
sign is wrong, the VESC's axes are not X forward, Y left.
Run with bringup up: ros2 run warptracer_bridge tilt_check
"""

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

from warptracer_bridge.layer_detector import pitch_degrees


class TiltCheck(Node):
    def __init__(self):
        super().__init__("tilt_check")
        self.pitch, self.roll = [], []
        self.create_subscription(Imu, "/sensors/imu/raw", self.on_imu, 50)
        self.create_timer(0.5, self.show)

    def on_imu(self, msg):
        q = msg.orientation
        if q.x == q.y == q.z == q.w == 0.0:
            return
        self.pitch.append(pitch_degrees(q.x, q.y, q.z, q.w))
        # Left side up: the upward component of the body's Y axis.
        self.roll.append(math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (q.y * q.z + q.w * q.x))))))

    def show(self):
        if not self.pitch:
            print("no IMU orientation on /sensors/imu/raw")
            return
        pitch, roll = sum(self.pitch) / len(self.pitch), sum(self.roll) / len(self.roll)
        print(f"pitch {pitch:+6.2f} deg (nose up +)   roll {roll:+6.2f} deg (left up +)")
        self.pitch, self.roll = [], []


def main():
    rclpy.init()
    node = TiltCheck()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
