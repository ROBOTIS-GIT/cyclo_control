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

"""ROS adapter for the AI Worker wrist-first retargeter."""

from functools import partial
from time import monotonic

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from retargeting.arm_retargeter import Arm, ArmRetargeter, CaptureError, MappingConfig, Pose
from retargeting.robot_wrapper import RobotWrapper
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener


QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=1)
SIDES = ('r', 'l')
REQUIRED = {(side, joint) for side in SIDES for joint in ('shoulder', 'wrist')}


def _arm_lengths(follower, links):
    # Sample neutral FK once. The current link4-to-link7 distance varies
    # with wrist pitch, so the parked wrist must not calibrate arm length.
    model = RobotWrapper(follower)
    model.compute_forward_kinematics(model.q0)
    lengths = []
    for side in SIDES:
        shoulder, elbow, wrist = (
            model.get_link_pose(model.get_link_index(links[side, joint]))[:3, 3]
            for joint in ('shoulder', 'elbow', 'wrist'))
        lengths.append((np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)))
    return tuple(lengths)


def _xyz(point):
    p = np.array([point.x, point.y, point.z])
    if not np.isfinite(p).all():
        raise ValueError('Non-finite position')
    return p


def _pose(point, orientation):
    q = np.array([orientation.x, orientation.y, orientation.z, orientation.w])
    length = np.linalg.norm(q)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError('Invalid wrist quaternion')
    return Pose(_xyz(point), Rotation.from_quat(q / length))


def _message(stamp, frame, pose):
    msg = PoseStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    p, q = msg.pose.position, msg.pose.orientation
    p.x, p.y, p.z = pose.position.tolist()
    q.x, q.y, q.z, q.w = pose.rotation.as_quat().tolist()
    return msg


class BimanualArmRetargeting(Node):
    """Synchronize VR frames and anchor them to measured arm transforms."""

    def __init__(self):
        """Subscribe to the AI Worker arm, clutch and grasp topics."""
        super().__init__('arm_retargeting_teleop')

        def param(name, default):
            return self.declare_parameter(name, default).value

        def angle(name, default):
            return np.deg2rad(param(name, float(np.rad2deg(default))))

        self.base = param('base_frame', 'base_link')
        defaults = MappingConfig()
        self.config = MappingConfig(
            translation_gain=param('translation_gain', defaults.translation_gain),
            smoothing_time=param('smoothing_time', defaults.smoothing_time),
            timeout=param('vr_goal_timeout', defaults.timeout),
            max_position_step=param('max_position_step', defaults.max_position_step),
            max_rotation_step=angle('max_rotation_step_deg', defaults.max_rotation_step),
            capture_position_tolerance=param('capture_position_tolerance',
                                             defaults.capture_position_tolerance),
            capture_rotation_tolerance=angle('capture_rotation_tolerance_deg',
                                             defaults.capture_rotation_tolerance),
            palm_clearance=param('palm_clearance', defaults.palm_clearance),
        )
        # The live VR publisher and VR controller share system time. Only
        # robot feedback follows the node's ROS clock (Gazebo or hardware).
        self.vr_clock = Clock(clock_type=ClockType.SYSTEM_TIME)
        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.enabled = False
        self.activated_ns = 0
        self.feedback_start_ns = 0
        self.last_tf_ns = 0
        self.last_tf_update = 0.0
        self.capture = False
        self.frames = {}
        self.links = {}
        self.outputs = {}
        for side, name in zip(SIDES, ('right', 'left')):
            for joint, number in (('shoulder', 2), ('elbow', 4), ('wrist', 7)):
                key = (side, joint)
                self.links[key] = param(f'{name}_{joint}_link', f'arm_{side}_link{number}')
                topic = f'{side}_{joint}_pose'
                self.create_subscription(
                    PoseStamped, param(topic + '_topic', '/' + topic),
                    partial(self._track, key), QOS,
                )
            for goal in ('goal', 'subgoal'):
                topic = f'{side}_{goal}_pose'
                self.outputs[side, goal] = self.create_publisher(
                    PoseStamped, param(topic + '_topic', '/' + topic), QOS,
                )
        follower = param('urdf_path', '')
        self.arm_lengths = _arm_lengths(follower, self.links) if follower else None
        self.mapper = ArmRetargeter(self.config, arm_lengths=self.arm_lengths)
        self.hands = {}
        self.fingers = {}
        if param('palm_contact', False):
            from retargeting.hx5_palm import HX5Palm
            description = get_package_share_directory('robotis_hand_description')
            revision = param('hand_revision', 'rev2')
            for side, name in zip(SIDES, ('right', 'left')):
                self.hands[side] = HX5Palm(
                    follower, self.links[side, 'wrist'], name, description, revision)
            self.create_subscription(
                JointState, param('joint_states_topic', '/joint_states'), self._joints,
                QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=10),
            )
            self.get_logger().info(f'HX5 {revision} palm approach enabled. Awaiting finger states')
        self.grasp = self.create_publisher(
            PoseStamped, param('grasp_pose_topic', '/vr/grasp_pose'), QOS,
        )
        self.create_subscription(Bool, param('reactivate_topic', '/reactivate'), self._enable, 10)
        self.create_subscription(
            Bool, param('grasp_capture_topic', '/capture_grasp'), self._capture, 10,
        )
        # Allow a partial batch through when only the optional elbows are lost.
        self.create_timer(0.01, self._flush, clock=self.vr_clock)

    def _enable(self, msg):
        if self.enabled == msg.data:
            return
        self.enabled = msg.data
        self.activated_ns = self.vr_clock.now().nanoseconds
        self.feedback_start_ns = self.get_clock().now().nanoseconds
        self.last_tf_ns = 0
        self.capture = False
        self.frames.clear()
        self.fingers.clear()
        self.mapper = ArmRetargeter(self.config, arm_lengths=self.arm_lengths)

    def _joints(self, msg):
        if not self.enabled or len(msg.name) != len(msg.position):
            return
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if stamp <= self.feedback_start_ns or not self._fresh(stamp, self.get_clock()):
            return
        values = dict(zip(msg.name, msg.position))
        if len(values) != len(msg.name):
            return
        # Arms and each hand may arrive in separate JointState messages. Never
        # construct a hand by combining individual joints from different times.
        for side, hand in self.hands.items():
            if side in self.fingers and stamp <= self.fingers[side][0]:
                continue
            if all(name in values for name in hand.names):
                self.fingers[side] = stamp, [values[name] for name in hand.names]

    def _palms(self):
        if not self.hands:
            return None
        clock = self.get_clock()
        if any(s not in self.fingers or not self._fresh(self.fingers[s][0], clock) for s in SIDES):
            raise ValueError('Missing or stale HX5 finger states')
        return tuple(self.hands[s].at(self.fingers[s][1]) for s in SIDES)

    def _capture(self, msg):
        if self.enabled and self.mapper.stamp_ns is not None:
            self.capture = msg.data

    def _fresh(self, stamp, clock):
        now = clock.now().nanoseconds
        age = (now - stamp) * 1e-9
        return now > 0 and stamp > 0 and -0.02 <= age <= self.config.timeout

    def _track(self, key, msg):
        if not self.enabled or msg.header.frame_id != self.base:
            return
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        previous = self.mapper.stamp_ns or self.activated_ns
        if stamp <= previous or not self._fresh(stamp, self.vr_clock):
            return
        frame = self.frames.setdefault(stamp, {})
        frame[key] = msg.pose
        if len(self.frames) > 4:
            del self.frames[min(self.frames)]
        if len(frame) == len(self.links):
            self._flush()

    def _human(self, frame, side):
        w = frame[side, 'wrist']
        e = frame.get((side, 'elbow'))
        elbow = None
        if e is not None:
            try:
                elbow = _xyz(e.position)
            except ValueError:
                pass  # An invalid posture hint must not invalidate the wrists.
        return Arm(_xyz(frame[side, 'shoulder'].position), _pose(w.position, w.orientation), elbow)

    def _feedback(self):
        # Read all six transforms at the latest common wrist time. Mixing lift
        # samples between sides would introduce artificial relative motion.
        lookup = self.tf_buffer.lookup_transform
        stamps = [
            Time.from_msg(lookup(self.base, self.links[side, 'wrist'], Time()).header.stamp)
            for side in SIDES
        ]
        when = min(stamps)
        clock = self.get_clock()
        stamp = when.nanoseconds
        if not self._fresh(stamp, clock):
            age = (clock.now().nanoseconds - stamp) * 1e-9
            sim = self.get_parameter('use_sim_time').value
            raise ValueError(f'Stale robot arm TF (age {age:.3f} s, use_sim_time={sim})')
        # Pausing Gazebo also freezes /clock. Require the common wrist time
        # to advance within the existing timeout in real time as well.
        if stamp > self.last_tf_ns:
            self.last_tf_ns = stamp
            self.last_tf_update = monotonic()
        elif stamp < self.last_tf_ns or monotonic() - self.last_tf_update > self.config.timeout:
            raise ValueError('Robot arm TF stopped advancing or went backwards')
        arms = []
        for side in SIDES:
            s, e, w = (lookup(self.base, self.links[side, joint], when).transform
                       for joint in ('shoulder', 'elbow', 'wrist'))
            arms.append(Arm(_xyz(s.translation), _pose(w.translation, w.rotation),
                            _xyz(e.translation)))
        return tuple(arms)

    def _flush(self):
        # The timer can run between wrist and elbow callbacks. Registration
        # needs both complete arms. After that, elbows are optional hints.
        aligning = self.arm_lengths is not None and self.mapper.stamp_ns is None
        required = self.links.keys() if aligning else REQUIRED
        stamps = [t for t, frame in self.frames.items() if required <= frame.keys()]
        if not stamps:
            return
        stamp = max(stamps)
        frame = self.frames[stamp]
        self.frames = {t: f for t, f in self.frames.items() if t > stamp}
        if not self._fresh(stamp, self.vr_clock):
            return
        try:
            human = tuple(self._human(frame, side) for side in SIDES)
            robot = self._feedback()
            palms = self._palms()
            locked = self.mapper.locked
            try:
                goals = self.mapper.update(stamp, human, robot, self.capture, palms=palms)
            except CaptureError as error:
                self.capture = False
                self.get_logger().warning(str(error), throttle_duration_sec=1.0)
                goals = self.mapper.update(stamp, human, robot, palms=palms)
        except (TransformException, ValueError, TimeoutError) as error:
            self.get_logger().warning(f'VR frame rejected. {error}', throttle_duration_sec=1.0)
            return
        if self.mapper.locked != locked:
            self.get_logger().info('Grasp captured' if self.mapper.locked else 'Grasp released')
        self._publish(Time(nanoseconds=stamp).to_msg(), goals)

    def _publish(self, stamp, goals):
        # During approach this is a new relative target every frame. Only
        # explicit capture holds the measured relationship rigidly.
        if self.mapper.locked or self.mapper.palm_active:
            relative = goals[1].wrist.relative_to(goals[0].wrist)
            self.grasp.publish(_message(stamp, self.links['r', 'wrist'], relative))
        for side, arm in zip(SIDES, goals):
            if arm.elbow is not None:
                hint = Pose(arm.elbow, Rotation.identity())
                self.outputs[side, 'subgoal'].publish(_message(stamp, self.base, hint))
        for side, arm in zip(SIDES, goals):
            self.outputs[side, 'goal'].publish(_message(stamp, self.base, arm.wrist))


def main(args=None):
    """Run the bimanual VR mapper."""
    rclpy.init(args=args)
    node = BimanualArmRetargeting()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
