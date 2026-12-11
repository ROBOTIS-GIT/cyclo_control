# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Dayeon Woo

"""
Retarget hand joints to ROBOTIS hand joint commands, live or from a ros2 bag.

Live: subscribe to /<side>_hand/hand_joint_pos and publish joint commands at 30 Hz.
Offline (-p bag:=<dir> -p out:=<npz>): retarget the recorded hand joints of one side
sampled at 30 Hz, calibrated on the most open frame, and save them as 'q' (T, 20).
"""

import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from refined_retargeting.retargeter import HandRetargeter, PinchConfig
from robotis_interfaces.msg import HandJoints
from std_msgs.msg import Empty
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                 history=HistoryPolicy.KEEP_LAST, depth=1)


def topic(side):
    """Return the hand joint input topic of a side."""
    return f'/{side}_hand/hand_joint_pos'


def points(msg):
    """Return the (21, 3) points of a HandJoints message."""
    return np.array([[p.x, p.y, p.z] for p in msg.joints], dtype=float)


def read_bag(path, side, rate):
    """Return the latest hand points (T, 21, 3) of a ros2 bag at each tick of rate Hz."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path), rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic(side)]))
    stamps, frames = [], []
    while reader.has_next():
        _, data, t = reader.read_next()
        stamps.append(t * 1e-9)
        frames.append(points(deserialize_message(data, HandJoints)))
    if not frames:
        raise ValueError(f'no {topic(side)} messages in {path}')
    ticks = np.arange(stamps[0], stamps[-1], 1.0 / rate)
    return np.array(frames)[np.searchsorted(stamps, ticks, side='right') - 1]


class HandRetargetNode(Node):
    """Retarget the hand joints of each side to ROBOTIS hand commands."""

    def __init__(self):
        """Read the parameters and build one retargeter per side."""
        super().__init__('hand_retarget')

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.sides = list(param('sides', ['left', 'right']))
        self.rate = float(param('rate', 30.0))
        revision = param('hand_revision', 'rev3')
        description = param('description', '') or os.path.join(
            get_package_share_directory('robotis_hand_description'),
            'urdf', f'hx5_d20_{revision}', 'hx5_d20_left.xacro')
        if not os.path.isfile(description):
            raise FileNotFoundError(f'{description} not found; set hand_revision or description')
        d, mm = PinchConfig(), 1000.0
        pinch = PinchConfig(
            pinch_near=param('pinch_near', d.pinch_near),
            pinch_far=param('pinch_far', d.pinch_far),
            press=param('press_mm', d.press * mm) / mm,
            thumb_smoothing=param('thumb_smoothing', d.thumb_smoothing),
            grasp=tuple(np.deg2rad([param('grasp_gate_on_deg', 60.0),
                                    param('grasp_gate_full_deg', 85.0)]))
            if param('grasp_gate', False) else None,
            grasp_bias=float(np.deg2rad(param('grasp_bias_deg', 8.0))))
        gain = param('finger_gain', [1.0, 1.0, 1.0])
        self.retargeters = {s: HandRetargeter(description, s, gain, pinch) for s in self.sides}
        self.bag, self.out = param('bag', ''), param('out', 'qref.npz')
        self.get_logger().info(f'{pinch}, finger gain {gain}')
        if self.bag:
            return
        self.latest = {}
        self.pubs = {s: self.create_publisher(
            JointTrajectory,
            f'/leader/joint_trajectory_command_broadcaster_{s}_hand/joint_trajectory', QOS)
            for s in self.sides}
        for s in self.sides:
            self.create_subscription(HandJoints, topic(s),
                                     lambda msg, s=s: self.latest.update({s: points(msg)}), QOS)
        self.create_subscription(Empty, '~/recalibrate', self.recalibrate, 1)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f'Retargeting {self.sides} at {self.rate:g} Hz. '
                               'The first frame of each hand must be an open hand.')

    def recalibrate(self, _=None):
        """Calibrate every side again on its next frame."""
        for r in self.retargeters.values():
            r.reset()
        self.latest = {}
        self.get_logger().info('Recalibrating on the next frame of each hand.')

    def tick(self):
        """Retarget the latest frame of each side and publish the command."""
        for side, P in self.latest.items():
            r = self.retargeters[side]
            try:
                if not r.calibrated:
                    r.calibrate(P)
                    self.get_logger().info(f'{side} hand calibrated.')
                q = r.retarget(P)
            except ValueError as e:
                self.get_logger().warn(f'{side}: {e}; frame skipped.', throttle_duration_sec=2.0)
                continue
            msg = JointTrajectory(joint_names=[f'finger_{side[0]}_joint{i}' for i in range(1, 21)])
            msg.points.append(JointTrajectoryPoint(positions=q.tolist()))
            self.pubs[side].publish(msg)

    def retarget_bag(self):
        """Retarget the bag of the single side and save the joint angles."""
        if len(self.sides) != 1:
            raise ValueError("offline retargeting needs one side, e.g. -p \"sides:=['right']\"")
        side = self.sides[0]
        P, r = read_bag(self.bag, side, self.rate), self.retargeters[side]
        r.calibrate(P[np.argmax(np.linalg.norm(P[:, 12] - P[:, 0], axis=1))])
        q = np.array([r.retarget(p) for p in P])
        np.savez(self.out, q=q, hand21=P, fps=self.rate, side=side)
        self.get_logger().info(f'{self.out}: {len(q)} frames')


def main():
    """Run the node live, or retarget a bag and exit."""
    rclpy.init()
    node = HandRetargetNode()
    try:
        if node.bag:
            node.retarget_bag()
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
