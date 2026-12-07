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

"""ROS node that retargets streamed hand joints to ROBOTIS hand joint commands."""

import json
import os
import time

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from retargeting.hand_kinematics import finger_points
from retargeting.retargeter import (FingerTuning, HandRetargeter, set_grasp_gate,
                                    set_pinch_window, set_spread_limit, set_thumb_speed,
                                    set_twist_window)
from robotis_interfaces.msg import HandJoints
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float32MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

STREAM_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE,
                        history=HistoryPolicy.KEEP_LAST, depth=1)
LATCHED_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
SIDES = ('left', 'right')
LOG_PERIOD = 5.0
GUARD_PERIOD = 1.0
STALE_JS = 0.2
FINGER_POINTS = np.array([finger_points(f) for f in range(5)])


def default_description():
    """Return the default left ROBOTIS hand description path."""
    return os.path.join(get_package_share_directory('robotis_hand_description'),
                        'urdf', 'hx5_d20_rev2', 'hx5_d20_left.xacro')


def trajectory(names, q):
    """Return a one-point joint trajectory to execute immediately."""
    msg = JointTrajectory(joint_names=names)
    msg.points.append(JointTrajectoryPoint(positions=q.tolist()))
    return msg


class StallGuard:
    """Hold the command of a blocked joint near its measured position."""

    def __init__(self, effort, velocity, margin):
        """Initialize the guard with the stall thresholds."""
        self.effort, self.velocity, self.margin = effort, velocity, margin
        self.held = None

    def apply(self, target, pos, vel, eff):
        """Return the guarded command and the mask of held joints."""
        if self.held is None:
            self.held = np.zeros(len(target), bool)
        ahead = target - pos
        far = np.abs(ahead) > self.margin
        stalled = (np.abs(eff) >= self.effort) & (np.abs(vel) < self.velocity) & far
        self.held = (self.held | stalled) & far
        cmd = np.where(self.held, pos + np.clip(ahead, -self.margin, self.margin), target)
        return cmd, self.held.copy()

    def reset(self):
        """Release every held joint."""
        self.held = None


class HandSide:
    """Retargeting state and topics of one hand side."""

    def __init__(self, node, side, description, tuning, guard):
        """Create the retargeter, stall guard, publishers and subscription of one side."""
        self.node, self.side = node, side
        self.retargeter = HandRetargeter(description, side, finger_tuning=tuning)
        self.names = [f'finger_{side[0]}_joint{i}' for i in range(1, 21)]
        self.guard = StallGuard(*guard) if guard is not None else None
        self.in_topic = f'/{side}_hand/hand_joint_pos'
        self.cmd_topic = (f'/leader/joint_trajectory_command_broadcaster_{side}_hand/'
                          'joint_trajectory')
        self.pub = node.create_publisher(JointTrajectory, self.cmd_topic, STREAM_QOS)
        self.target_pub = node.create_publisher(JointTrajectory, f'~/{side}/target', STREAM_QOS)
        self.dbg = node.create_publisher(Float32MultiArray, f'~/{side}/debug', 10)
        node.create_subscription(HandJoints, self.in_topic, self.on_hand, STREAM_QOS)
        self.measured = None
        self.js_index = (None, None)
        self.n_held = 0
        self.latest = None
        self.blocked, self.last_guard = False, -np.inf
        self.lat, self.comp, self.last_log, self.n_in = [], [], time.monotonic(), 0

    def log(self):
        """Return the logger of this side."""
        return self.node.get_logger()

    def on_joint_states(self, msg):
        """Store the measured state of this side's joints."""
        if self.js_index[0] != msg.name:
            idx = {n: i for i, n in enumerate(msg.name)}
            k = [idx[n] for n in self.names] if all(n in idx for n in self.names) else None
            self.js_index = (list(msg.name), k)
        k = self.js_index[1]
        if k is None:
            return
        self.measured = (time.monotonic(), np.array([msg.position[i] for i in k]),
                         np.array([msg.velocity[i] for i in k]),
                         np.array([msg.effort[i] for i in k]))

    def guarded(self, q, now):
        """Apply the stall guard to a command."""
        if self.guard is None:
            return q
        fresh = self.measured is not None and now - self.measured[0] <= STALE_JS
        if fresh:
            cmd, held = self.guard.apply(q, *self.measured[1:])
        else:
            self.guard.reset()
            cmd, held = q, np.zeros(20, dtype=bool)
        self.n_held = int(held.sum())
        if held[:4].any():
            self.retargeter.hold_thumb(cmd, held[:4])
        return cmd

    def recalibrate(self):
        """Drop the calibration so the next message becomes the new reference."""
        self.retargeter.reset()
        if self.guard is not None:
            self.guard.reset()
        self.latest = None

    def on_hand(self, msg):
        """Store the latest valid hand points."""
        points = np.array([[p.x, p.y, p.z] for p in msg.joints], dtype=float)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            self.log().warn(f'Bad {self.side} HandJoints message (need 21 finite points); '
                            'skipped.', throttle_duration_sec=2.)
            return
        bones = np.diff(points[FINGER_POINTS], axis=1)
        if np.any(np.linalg.norm(bones, axis=2) < 1e-7):
            self.log().warn(f'Bad {self.side} HandJoints message (zero-length finger bone); '
                            'skipped.', throttle_duration_sec=2.)
            return
        self.latest = (points, msg.header.stamp)
        self.n_in += 1

    def other_publisher(self, now):
        """Return whether another node publishes on the command topic."""
        if now - self.last_guard >= GUARD_PERIOD:
            self.last_guard = now
            self.blocked = self.node.count_publishers(self.cmd_topic) > 1
            if self.blocked:
                self.log().error(f'Another publisher is on {self.cmd_topic} '
                                 '(teleop / playback?). Not publishing.',
                                 throttle_duration_sec=5.)
        return self.blocked

    def tick(self):
        """Retarget the latest hand points and publish the command."""
        if self.latest is None:
            return
        t0 = time.monotonic()
        points, stamp = self.latest
        if not self.retargeter.calibrated:
            self.retargeter.calibrate(points)
            scale = ', '.join(f'{v:.3f}' for v in self.retargeter.scale)
            self.log().info(f'{self.side} hand calibrated on this frame. '
                            f'finger scaling (robot/human) = [{scale}]')
        q = self.retargeter.retarget(points)
        if self.other_publisher(t0):
            return
        self.target_pub.publish(trajectory(self.names, q))
        self.pub.publish(trajectory(self.names, self.guarded(q, t0)))
        self.log_timing(stamp, t0)

    def log_timing(self, stamp, t0):
        """Publish debug values and log the timing periodically."""
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        lat = (self.node.get_clock().now().nanoseconds - stamp_ns) / 1e6
        comp = (time.monotonic() - t0) * 1e3
        self.dbg.publish(Float32MultiArray(
            data=[float(lat), float(comp), float(self.retargeter.contact_weight),
                  float(self.n_held), float(self.retargeter.grasp_weight)]))
        self.lat.append(lat)
        self.comp.append(comp)
        if time.monotonic() - self.last_log > LOG_PERIOD:
            self.log().info(
                f'{self.side}: {len(self.comp)} published, {self.n_in} inputs '
                f'/{LOG_PERIOD:.0f}s, compute {np.mean(self.comp):.1f} ms '
                f'(max {np.max(self.comp):.1f}), input->publish {np.median(self.lat):.1f} ms')
            self.lat, self.comp, self.last_log, self.n_in = [], [], time.monotonic(), 0


class HandRetargetNode(Node):
    """Retarget streamed left and right HandJoints to ROBOTIS hand commands."""

    def __init__(self):
        """Initialize parameters and both hand sides."""
        super().__init__('hand_retarget')
        self.params = {}

        def param(name, default):
            self.params[name] = self.declare_parameter(name, default).value
            return self.params[name]

        sides = list(param('sides', list(SIDES)))
        if not sides or any(s not in SIDES for s in sides):
            raise ValueError(f'sides must be a subset of {list(SIDES)}, got {sides}')
        description = param('description', '') or default_description()
        rate = float(param('rate', 30.0))
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f'rate must be positive, got {rate}')
        near, far = float(param('pinch_near_mm', 20.0)), float(param('pinch_far_mm', 50.0))
        set_pinch_window(near / 1000., far / 1000.)
        twist_near = float(param('twist_near_mm', 30.0))
        twist_far = float(param('twist_far_mm', 75.0))
        set_twist_window(twist_near / 1000., twist_far / 1000.)
        spread = [float(v) for v in param('spread_limit_deg', [10.0, 10.0, 90.0, 90.0])]
        set_spread_limit(np.deg2rad(spread))
        gate_on = bool(param('grasp_gate', False))
        gate_lo = float(param('grasp_gate_on_deg', 60.0))
        gate_hi = float(param('grasp_gate_full_deg', 85.0))
        gate_bias = float(param('grasp_bias_deg', 8.0))
        if gate_on:
            set_grasp_gate(gate_lo, gate_hi, gate_bias)
        thumb_speed = float(param('thumb_speed', 4.0))
        set_thumb_speed(thumb_speed)

        gain = [float(v) for v in param('finger_gain', [1.0, 1.0, 1.0])]
        smooth = float(param('finger_smooth_hz', 0.0))
        beta = float(param('finger_smooth_beta', 5.0))
        guard = None
        if bool(param('stall_guard', False)):
            guard = (float(param('stall_effort', 250.0)),
                     np.deg2rad(float(param('stall_velocity_deg', 20.0))),
                     np.deg2rad(float(param('stall_margin_deg', 15.0))))

        self.sides = [HandSide(self, s, description, FingerTuning(gain, smooth, beta, rate),
                               guard) for s in sides]
        self.create_subscription(Empty, '~/recalibrate', self.on_recalibrate, 1)
        if guard is not None:
            self.create_subscription(JointState, '/joint_states', self.on_joint_states, 10)
        self.create_timer(1. / rate, self.tick)

        for s in self.sides:
            self.get_logger().info(f'{s.side}: {s.in_topic} -> {s.cmd_topic}')
        self.get_logger().info(f'Retargeting at {rate:g} Hz. Open each hand for its first '
                               'message (calibration).')
        smoothing = f'{smooth:g} Hz, beta {beta:g}' if smooth > 0 else 'off'
        gate = f'{gate_lo:g}-{gate_hi:g} deg, bias {gate_bias:g} deg' if gate_on else 'off'
        self.get_logger().info(
            f'Pinch window {near:g}-{far:g} mm, twist window {twist_near:g}-{twist_far:g} mm, '
            f'spread limit (index..pinky) {spread} deg, finger gain (mcp, pip, dip) {gain}, '
            f'smoothing {smoothing}, grasp gate {gate}, thumb speed x{thumb_speed:g}.')
        if guard is not None:
            self.get_logger().info(
                f'Stall guard on: effort >= {guard[0]:g}, |vel| < {np.rad2deg(guard[1]):g} '
                f'deg/s, margin {np.rad2deg(guard[2]):g} deg.')
        self.config_pub = self.create_publisher(String, '~/config', LATCHED_QOS)
        self.config_pub.publish(String(data=json.dumps(self.params)))

    def on_joint_states(self, msg):
        """Pass the measured joint states to each side."""
        if len(msg.velocity) != len(msg.name) or len(msg.effort) != len(msg.name):
            return
        for s in self.sides:
            s.on_joint_states(msg)

    def on_recalibrate(self, _):
        """Recalibrate every side on its next message."""
        for s in self.sides:
            s.recalibrate()
        self.get_logger().info(
            'Recalibration requested: next message of each hand is its new open-hand reference.')

    def tick(self):
        """Retarget and publish every side that has received hand points."""
        for s in self.sides:
            s.tick()


def main():
    """Run the ROBOTIS hand retargeting node."""
    rclpy.init()
    node = HandRetargetNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
