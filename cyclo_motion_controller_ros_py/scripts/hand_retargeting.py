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
Calibrate and retarget hand joints to ROBOTIS hand joint commands, live or from a ros2 bag.

hand_calibration: record each hand held open and save it as
calibrated/hand_<side>_<UTC time>[_<operator>].json in refined_retargeting (or calibration_dir);
from a ros2 bag (-p bag:=<dir>), take its most open frame instead.
hand_retargeting: load the calibration of every side (the latest one, the latest of operator, or
the given time or file), or stop if one is missing; with -p calibrate:=true, record it first as
hand_calibration does. Live, subscribe
to /<side>_hand/hand_joint_pos and publish a joint command for each new frame, at most 30 Hz,
while teleoperation is on (std_msgs/Bool on reactivate_topic). Offline (-p bag:=<dir>
-p out:=<npz>), retarget the recorded hand joints of one side sampled at 30 Hz and save them as
'q' (T, 20).
"""

from datetime import datetime, timezone
import glob
import json
import os
import re
import sys

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from refined_retargeting.retargeter import HandRetargeter, PinchConfig
from robotis_interfaces.msg import HandJoints
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                 history=HistoryPolicy.KEEP_LAST, depth=1)
# written at build time: the refined_retargeting source folder's calibrated/ directory
CALIBRATION_DIR_FILE = 'refined_retargeting_calibration_dir'
# hand_<side>_<YYYYMMDD-HHMMSS>Z[_<operator>].json, the time in UTC
STAMP_FORMAT = '%Y%m%d-%H%M%SZ'
CALIBRATION_NAME = re.compile(
    r'hand_(?P<side>left|right)_(?P<stamp>\d{8}-\d{6}Z)(?:_(?P<operator>[A-Za-z0-9_-]+))?\.json')
OPERATOR = re.compile(r'[A-Za-z0-9_-]*')


class CalibrationMissing(RuntimeError):
    """A hand has no calibration file."""


def topic(side):
    """Return the hand joint input topic of a side."""
    return f'/{side}_hand/hand_joint_pos'


def points(msg):
    """Return the (21, 3) points of a HandJoints message."""
    return np.array([[p.x, p.y, p.z] for p in msg.joints], dtype=float)


def tracked(P):
    """
    Return whether hand points are a tracked hand: finite, with every finger bone nonzero.

    A VR headset that loses a hand keeps publishing it with every point at the wrist (all zero).
    """
    bones = np.diff(P[1:].reshape(5, 4, 3), axis=1)
    return bool(np.isfinite(P).all() and (np.linalg.norm(bones, axis=2) > 1e-7).all())


def calibration_dir(directory=''):
    """Return directory, or the default calibrated/ folder of the refined_retargeting source."""
    if directory:
        return directory
    marker = os.path.join(get_package_share_directory('cyclo_motion_controller_core'),
                          CALIBRATION_DIR_FILE)
    if not os.path.isfile(marker):
        raise CalibrationMissing(f'{marker} not found: rebuild cyclo_motion_controller_core '
                                 'or set calibration_dir')
    with open(marker) as f:
        return f.read().strip()


def check_operator(operator):
    """Return the operator name if it is fit for a file name."""
    if not OPERATOR.fullmatch(operator):
        raise CalibrationMissing(f'operator {operator!r}: use letters, digits, _ and - only')
    return operator


def calibration_name(side, stamp, operator=''):
    """Return the calibration file name of a side."""
    return f'hand_{side}_{stamp}' + (f'_{operator}' if operator else '') + '.json'


def find_calibration(directory, side, calibration='', operator=''):
    """
    Return the calibration file of a side.

    calibration is a file path, or a time (YYYYMMDD-HHMMSSZ) to take that session's file;
    otherwise the latest file is taken, of operator when given.
    """
    if calibration.endswith('.json') or os.sep in calibration:
        if not os.path.isfile(calibration):
            raise CalibrationMissing(f'{calibration} not found')
        return calibration
    found = []
    for path in glob.glob(os.path.join(glob.escape(directory), f'hand_{side}_*.json')):
        m = CALIBRATION_NAME.fullmatch(os.path.basename(path))
        if (m and (not calibration or m['stamp'] == calibration)
                and (not operator or m['operator'] == operator)):
            found.append((m['stamp'], path))
    if not found:
        which = ' and '.join(filter(None, [calibration and f'time {calibration}',
                                           operator and f'operator {operator}']))
        raise CalibrationMissing(
            f'No calibration for the {side} hand{" with " + which if which else ""} in '
            f'{directory}. Calibrate first:\n'
            f'  ros2 run cyclo_motion_controller_ros_py hand_calibration --ros-args '
            f'-p "sides:=[\'{side}\']"' + (f' -p operator:={operator}' if operator else ''))
    return max(found)[1]


def save_calibration(path, side, open_points, frames, source, operator=''):
    """Save the open-hand points of a side, making the folder when missing."""
    P = np.asarray(open_points, dtype=float)
    if P.shape != (21, 3) or not np.isfinite(P).all():
        raise ValueError(f'{side}: open-hand points must be finite (21, 3), got {P.shape}')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({'side': side, 'operator': operator,
                   'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                   'source': source, 'frames': int(frames), 'points': P.tolist()}, f, indent=1)


def load_calibration(path, side):
    """Return the open-hand points of a side saved by hand_calibration, and the file data."""
    with open(path) as f:
        data = json.load(f)
    if data.get('side') != side:
        raise CalibrationMissing(f'{path} is a {data.get("side")} hand calibration, not {side}')
    return np.array(data['points'], dtype=float), data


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

    def __init__(self, calibration=None):
        """Read the parameters and build one retargeter per side; calibration overrides it."""
        super().__init__('hand_retarget')

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.sides = list(param('sides', ['left', 'right']))
        self.rate = float(param('rate', 30.0))
        revision = param('hand_revision', 'rev2')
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
        directory = param('calibration_dir', '')
        calibration = calibration or param('calibration', '')
        operator = param('operator', '')
        for s in self.sides:
            path = '?'
            try:
                path = find_calibration(calibration_dir(directory), s, calibration,
                                        check_operator(operator))
                P, data = load_calibration(path, s)
                self.retargeters[s].calibrate(P)
            except CalibrationMissing as e:
                self.get_logger().error(str(e))
                raise
            except (ValueError, KeyError) as e:
                self.get_logger().error(f'{path}: bad calibration ({e}); run hand_calibration')
                raise CalibrationMissing(str(e)) from e
            self.get_logger().info(
                f'{s} hand calibration loaded: {path} '
                f'(operator {data.get("operator") or "-"}, {data.get("frames")} frames)')
        self.bag, self.out = param('bag', ''), param('out', 'qref.npz')
        self.get_logger().info(f'{pinch}, finger gain {gain}')
        if self.bag:
            return
        self.latest = {}
        # teleoperation state from reactivate_topic, off until it turns on (like the VR arm
        # controller); wait_reactivate:=false ignores it, for inputs that never send it (gloves)
        self.wait_reactivate = bool(param('wait_reactivate', True))
        self.active = False
        self.pubs = {s: self.create_publisher(
            JointTrajectory,
            f'/leader/joint_trajectory_command_broadcaster_{s}_hand/joint_trajectory', QOS)
            for s in self.sides}
        for s in self.sides:
            self.create_subscription(HandJoints, topic(s),
                                     lambda msg, s=s: self.latest.update({s: points(msg)}), QOS)
        reactivate_topic = param('reactivate_topic', '/reactivate')
        self.create_subscription(Bool, reactivate_topic, self.reactivate, 10)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f'Retargeting {self.sides} at up to {self.rate:g} Hz.')
        if self.wait_reactivate:
            self.get_logger().info(
                f'Waiting for true on {reactivate_topic} to publish hand commands; if '
                'teleoperation is already on, turn it off and on again.')

    def reactivate(self, msg):
        """Start or stop publishing with teleoperation."""
        if msg.data != self.active:
            self.get_logger().info(f"Teleoperation {'on' if msg.data else 'off'}: "
                                   f"{'publishing' if msg.data else 'stopped'} hand commands.")
        self.active = msg.data
        self.latest = {}

    def tick(self):
        """Retarget the frames that arrived since the last tick and publish the commands."""
        frames, self.latest = self.latest, {}
        if self.wait_reactivate and not self.active:
            return
        for side, P in frames.items():
            r = self.retargeters[side]
            try:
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
        q = np.array([r.retarget(p) for p in P])
        np.savez(self.out, q=q, hand21=P, fps=self.rate, side=side)
        self.get_logger().info(f'{self.out}: {len(q)} frames')


class HandCalibrationNode(Node):
    """Record each hand held open and save it as that hand's calibration."""

    def __init__(self):
        """Read the parameters and start recording, or calibrate from a bag."""
        super().__init__('hand_calibration')

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.sides = list(param('sides', ['left', 'right']))
        self.rate = float(param('rate', 30.0))
        self.wait, self.duration = float(param('wait', 3.0)), float(param('duration', 2.0))
        # least share of the received frames of each hand that must be tracked to save
        self.min_tracked = float(param('min_tracked', 0.8))
        self.directory = calibration_dir(param('calibration_dir', ''))
        self.operator = check_operator(param('operator', ''))
        self.stamp = None   # one time for every side of this run
        self.bag = param('bag', '')
        self.done = self.failed = False
        if self.bag:
            return
        self.latest, self.seen, self.start = {}, set(), None
        self.frames = {s: [] for s in self.sides}
        self.lost = {s: 0 for s in self.sides}
        for s in self.sides:
            self.create_subscription(HandJoints, topic(s),
                                     lambda msg, s=s: self.latest.update({s: points(msg)}), QOS)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f'Waiting for tracked hands on {[topic(s) for s in self.sides]}; '
                               'keep the hands tracked...')

    def tick(self):
        """Count down once every hand is seen, then record the open hands and save them."""
        now = self.get_clock().now().nanoseconds * 1e-9
        frames, self.latest = self.latest, {}
        recording = self.start is not None and now >= self.start
        for s in [s for s, P in frames.items() if not tracked(P)]:
            del frames[s]
            self.lost[s] += recording
        if self.start is None:
            self.seen |= set(frames)
            if self.seen >= set(self.sides):
                self.start = now + self.wait
                hands = 'both hands' if len(self.sides) > 1 else f'the {self.sides[0]} hand'
                self.get_logger().info(
                    f'Open {hands} flat: fingers straight and together, thumb relaxed to the '
                    f'side. Recording {self.duration:g} s in {self.wait:g} s; hold still.')
            return
        if now < self.start:
            return
        for s, P in frames.items():
            self.frames[s].append(P)
        if now < self.start + self.duration:
            return
        self.done = True
        # the headset sends fewer frames than rate, so judge the received frames, and ask for
        # at least half a second of them
        least = int(np.ceil(0.5 * self.rate))
        short = [s for s in self.sides
                 if len(self.frames[s]) < max(least, self.min_tracked
                                              * (len(self.frames[s]) + self.lost[s]))]
        if short:
            for s in short:
                n = len(self.frames[s])
                self.get_logger().error(
                    f'{s}: {n} of {n + self.lost[s]} received frames tracked; need '
                    f'{self.min_tracked:.0%} and at least {least}.')
            self.get_logger().error('Nothing saved. Keep the hands tracked and calibrate again.')
            self.failed = True
            return
        for s in self.sides:
            self.save(s, np.median(self.frames[s], axis=0), len(self.frames[s]), 'live')

    def calibrate_bag(self):
        """Save the most open frame of each side of the bag as its calibration."""
        for s in self.sides:
            P = read_bag(self.bag, s, self.rate)
            P = P[[tracked(p) for p in P]]
            if not len(P):
                raise CalibrationMissing(f'{self.bag}: no tracked {s} hand frames')
            self.save(s, P[np.argmax(np.linalg.norm(P[:, 12] - P[:, 0], axis=1))], 1,
                      os.path.abspath(self.bag))

    def save(self, side, open_points, frames, source):
        """Save one side and report it."""
        self.stamp = self.stamp or datetime.now(timezone.utc).strftime(STAMP_FORMAT)
        path = os.path.join(self.directory, calibration_name(side, self.stamp, self.operator))
        save_calibration(path, side, open_points, frames, source, self.operator)
        self.get_logger().info(f'{side} hand calibration saved: {path} ({frames} frames)')


def record_calibration():
    """Run hand_calibration in this process; return the time of the saved files, or None."""
    node = HandCalibrationNode()
    try:
        if node.bag:
            node.calibrate_bag()
        while rclpy.ok() and not node.done and not node.bag:
            rclpy.spin_once(node, timeout_sec=0.1)
        return None if node.failed else node.stamp
    finally:
        node.destroy_node()


def calibrate_main():
    """Record and save the open-hand calibration of each hand, then exit."""
    rclpy.init()
    try:
        if record_calibration() is None:
            sys.exit(1)
    except CalibrationMissing as e:
        print(f'[hand_calibration] {e}', file=sys.stderr)
        sys.exit(1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def main():
    """Run the node live, or retarget a bag and exit; stop if a hand is not calibrated."""
    rclpy.init()
    node = None
    try:
        # calibrate:=true records the calibration first and retargets with exactly that one
        setup = Node('hand_retarget_setup')
        calibrate = bool(setup.declare_parameter('calibrate', False).value)
        setup.destroy_node()
        calibration = None
        if calibrate:
            try:
                calibration = record_calibration()
            except CalibrationMissing as e:
                print(f'[hand_calibration] {e}', file=sys.stderr)
                sys.exit(1)
            if calibration is None:
                sys.exit(1)
        node = HandRetargetNode(calibration)
        if node.bag:
            node.retarget_bag()
        else:
            rclpy.spin(node)
    except CalibrationMissing:   # already logged by the node
        sys.exit(1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
