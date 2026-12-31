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

"""Numerical VR regressions without ROS, TF, or a running robot."""

from dataclasses import replace
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from numpy.testing import assert_allclose
from retargeting.arm_retargeter import Arm, ArmRetargeter, CaptureError, MappingConfig, Palm, Pose
from scipy.spatial.transform import Rotation


STEP = 33_333_333
DIRECT = MappingConfig(smoothing_time=0.0)


def _pair(span=0.44, forearm=0.26, sweep=0.0, scale=1.0):
    arms = []
    for sign, yaw in ((-1, sweep), (1, 0.0)):
        shoulder = np.array([0, sign * span / 2, 0.])
        elbow = shoulder + [0, 0, -0.3]
        rot = Rotation.from_euler('z', yaw)
        wrist = elbow + rot.apply([forearm, 0, 0])
        arms.append(Arm(shoulder * scale, Pose(wrist * scale + [0, 0, -0.1], rot), elbow * scale))
    return tuple(arms)


def _move(arm, shift):
    return replace(arm, wrist=Pose(arm.wrist.position + shift, arm.wrist.rotation))


def _palms(extension=0.012):
    result = []
    for sign in (1, -1):
        normal = np.array([0., sign, 0.])
        center = np.array([0.12, 0., 0.]) + normal * 0.018
        points = np.array([center, center + extension * normal])
        result.append(Palm(center, normal, points))
    return tuple(result)


def _approach(span, rotation=Rotation.identity()):
    # Keep shoulders stationary as the wrists move together.
    return tuple(Arm(rotation.apply(s.shoulder),
                     Pose(rotation.apply(a.wrist.position), rotation))
                 for s, a in zip(_pair(), _pair(span)))


def _assert_pose(actual, expected, tol=1e-10):
    assert_allclose(actual.position, expected.position, atol=tol)
    assert_allclose(actual.rotation.as_matrix(), expected.rotation.as_matrix(), atol=tol)


def _robot_arm(model, pitch):
    # Use actual AI Worker joint origins and axes. No fixed link4-to-link7 radius.
    folder = Path(__file__).resolve().parents[2] / 'cyclo_motion_controller_models'
    if not folder.is_dir():
        from ament_index_python.packages import get_package_share_directory
        folder = Path(get_package_share_directory('cyclo_motion_controller_models'))
    urdf = ET.parse(folder / 'models' / 'ai_worker' / (model + '_follower.urdf'))
    frames = []
    xyz, rot = np.zeros(3), Rotation.identity()
    for i, q in enumerate([0, -0.2, 0, -1.57, 0, pitch, 0], start=1):
        joint = urdf.find(f"joint[@name='arm_r_joint{i}']")
        origin = joint.find('origin')
        xyz = xyz + rot.apply(np.fromstring(origin.get('xyz'), sep=' '))
        rot = rot * Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' '))
        rot = rot * Rotation.from_rotvec(q * np.fromstring(joint.find('axis').get('xyz'), sep=' '))
        frames.append(Pose(xyz, rot))
    return Arm(frames[1].position, frames[6], frames[3].position)


class TestArmRetargeter(unittest.TestCase):
    """Exercise operator variation, rigid motion and rejection paths."""

    def test_register_arm_directions_and_absolute_wrist_orientation(self):
        """Changing the parked wrists or operator size must not change the initial goals."""
        lengths = ((0.30, 0.35), (0.29, 0.33))
        for scale in (0.8, 1., 1.4):
            human = _pair(0.37, 0.23, 0.45, scale)
            for parked in (_pair(), _pair(forearm=0.2, sweep=-0.9)):
                mapper = ArmRetargeter(DIRECT, arm_lengths=lengths)
                first = mapper.update(STEP, human, parked)
                for h, r, g, (upper, lower) in zip(human, parked, first, lengths):
                    elbow = r.shoulder + [0., 0., -upper]
                    direction = h.wrist.position - h.elbow
                    wrist = elbow + lower * direction / np.linalg.norm(direction)
                    assert_allclose(g.elbow, elbow, atol=1e-10)
                    _assert_pose(g.wrist, Pose(wrist, h.wrist.rotation))
                # Wrist motion stays independent of subsequent elbow motion and tracking loss.
                for k, delta in enumerate(np.eye(3) * 0.025, start=2):
                    right = replace(_move(human[0], delta), elbow=None)
                    left = replace(human[1], elbow=human[1].elbow + [0., 0.04, 0.])
                    moved = mapper.update(k * STEP, (right, left), parked)
                    _assert_pose(moved[0].wrist, _move(first[0], delta).wrist)
                    _assert_pose(moved[1].wrist, first[1].wrist)

    def test_reject_incomplete_or_overlapping_registration(self):
        """Wait for one valid pair before committing either initial pose."""
        mapper = ArmRetargeter(DIRECT, arm_lengths=((0.3, 0.28),) * 2)
        arms = _pair()
        for elbow in (None, arms[0].shoulder, arms[0].wrist.position):
            with self.assertRaises(ValueError):
                mapper.update(STEP, (replace(arms[0], elbow=elbow), arms[1]), arms)
            self.assertIsNone(mapper.stamp_ns)
        with self.assertRaisesRegex(ValueError, 'Separate'):
            mapper.update(STEP, arms, _pair(span=0.04), palms=_palms())
        self.assertIsNone(mapper.stamp_ns)
        mapper.update(STEP, arms, arms, palms=_palms())
        self.assertEqual(mapper.stamp_ns, STEP)

    def test_fitted_grasp_release(self):
        """Release a captured pair without refitting the operator's squeezed pose."""
        mapper = ArmRetargeter(DIRECT, arm_lengths=((0.3, 0.28),) * 2)
        human = _pair()
        first = mapper.update(STEP, human, _pair(forearm=0.21))
        mapper.update(2 * STEP, human, first, True)
        squeezed = (_move(human[0], [0., 0.04, 0.]), _move(human[1], [0., -0.04, 0.]))
        held = mapper.update(3 * STEP, squeezed, first, True)
        for i in (4, 5):
            free = mapper.update(i * STEP, squeezed, first)
            for actual, expected in zip(free, held):
                _assert_pose(actual.wrist, expected.wrist)

    def test_stationary_hand_and_moving_hand_across_operators(self):
        """Move one hand through 30 degrees for 204 body proportions."""
        robot = _pair()
        for span in np.linspace(0.32, 0.48, 17):
            for forearm in np.linspace(0.21, 0.32, 12):
                mapper = ArmRetargeter(replace(DIRECT, translation_gain=1 / 1.1))
                start = _pair(span, forearm, scale=1.1)
                mapper.update(STEP, start, robot)
                for i in (1, 2, 3):
                    human = _pair(span, forearm, np.deg2rad(10 * i), 1.1)
                    right, left = mapper.update((i + 1) * STEP, human, robot)
                    _assert_pose(left.wrist, robot[1].wrist)
                    delta = (human[0].reach - start[0].reach) / 1.1
                    assert_allclose(right.wrist.position, robot[0].wrist.position + delta)
                    assert_allclose(right.wrist.rotation.as_matrix(),
                                    human[0].wrist.rotation.as_matrix(), atol=1e-12)

    def test_wrist_fk_round_trip(self):
        """Reconstruct wrist pitch on each supported model at unit gain."""
        left = _pair()[1]
        for model in ('ffw_sg2', 'ffw_bg2', 'ffw_sh5', 'ffw_bh5', 'w1', 'w2'):
            mapper = ArmRetargeter(DIRECT)
            for i, pitch in enumerate(np.linspace(0, -1, 11), start=1):
                arm = _robot_arm(model, pitch)
                goal = mapper.update(i * STEP, (arm, left), (arm, left))
                _assert_pose(goal[0].wrist, arm.wrist)

    def test_rigid_rotation_and_release(self):
        """Keep the measured relative transform even with asymmetric offsets and squeeze."""
        human = _pair()
        robot = (_robot_arm('ffw_sg2', -0.2), _pair(span=0.37)[1])
        mapper = ArmRetargeter()
        mapper.update(STEP, human, robot)
        mapper.update(2 * STEP, human, robot, capture=True)
        relative = robot[1].wrist.relative_to(robot[0].wrist)
        midpoint = sum(a.wrist.position for a in human) / 2
        center = sum(a.wrist.position for a in robot) / 2
        for i in range(1, 61):
            t = min(i / 40, 1)
            rot = Rotation.from_rotvec(np.array([0.3, 0.25, -0.4]) * t)
            shift = np.array([0.08, -0.05, 0.1]) * t
            moved = tuple(replace(a, wrist=Pose(
                midpoint + shift + rot.apply((a.wrist.position - midpoint) * (1 - 0.2 * t)),
                rot * a.wrist.rotation,
            )) for a in human)
            goals = mapper.update((2 + i) * STEP, moved, robot, capture=True)
            _assert_pose(goals[1].wrist.relative_to(goals[0].wrist), relative)
        for g, a in zip(goals, robot):
            _assert_pose(g.wrist, Pose(center + shift + rot.apply(a.wrist.position - center),
                                       rot * a.wrist.rotation))
        free = mapper.update(63 * STEP, moved, robot)
        for g, f in zip(goals, free):
            _assert_pose(g.wrist, f.wrist)
        delta = np.array([0.01, 0, 0])
        right, left = mapper.update(64 * STEP, (_move(moved[0], delta), moved[1]), robot)
        _assert_pose(left.wrist, free[1].wrist)
        alpha = 1 - np.exp(-STEP * 1e-9 / mapper.config.smoothing_time)
        assert_allclose(right.wrist.position, free[0].wrist.position + alpha * delta)

    def test_swivel_and_missing_elbow(self):
        """Ignore extension, elbow loss and posture noise in wrist mapping."""
        mapper = ArmRetargeter(DIRECT)
        arms = _pair()
        mapper.update(STEP, arms, arms)
        tilted = replace(arms[0], elbow=arms[0].elbow + [0.0, 0.04, 0.0])
        right, left = mapper.update(2 * STEP, (tilted, replace(arms[1], elbow=None)), arms)
        self.assertIsNone(left.elbow)
        self.assertGreater(right.elbow[1], arms[0].elbow[1])
        _assert_pose(right.wrist, arms[0].wrist)
        straight = replace(arms[0], elbow=arms[0].shoulder + 0.5 * arms[0].reach)
        right, _ = mapper.update(3 * STEP, (straight, arms[1]), arms)
        self.assertIsNone(right.elbow)
        _assert_pose(right.wrist, arms[0].wrist)

    def test_clutch_offsets_and_lift(self):
        """Cancel common human translation and follow lift feedback once."""
        mapper = ArmRetargeter(DIRECT)
        robot, human = _pair(), _pair(0.32, 0.21, 0.65)
        first = mapper.update(STEP, human, robot)
        for a, b in zip(first, robot):
            _assert_pose(a.wrist, b.wrist)
        lift = np.array([0, 0, 0.04])
        shifted = tuple(replace(_move(a, -lift), shoulder=a.shoulder - lift) for a in human)
        lifted = tuple(replace(_move(a, lift), shoulder=a.shoulder + lift) for a in robot)
        for a, b in zip(mapper.update(2 * STEP, shifted, lifted), lifted):
            _assert_pose(a.wrist, b.wrist)

    def test_late_elbows_and_quaternion_signs(self):
        """Recover elbow guidance without changing wrist orientation or position."""
        mapper = ArmRetargeter()
        arms = _pair()
        incomplete = tuple(replace(a, elbow=None) for a in arms)
        first = mapper.update(STEP, incomplete, arms)
        self.assertIsNone(first[0].elbow)
        flipped = tuple(replace(a, wrist=Pose(
            a.wrist.position, Rotation.from_quat(-a.wrist.rotation.as_quat()),
        )) for a in arms)
        for actual, expected in zip(mapper.update(2 * STEP, flipped, arms), arms):
            assert_allclose(actual.elbow, expected.elbow)
            _assert_pose(actual.wrist, expected.wrist)

    def test_reject_stale_jumps_and_unsafe_capture(self):
        """Leave the last valid pair intact on rejected samples."""
        mapper = ArmRetargeter()
        arms = _pair()
        mapper.update(STEP, arms, arms)
        for stamp in (0, STEP, STEP - 1):
            with self.assertRaises(ValueError):
                mapper.update(stamp, arms, arms)
        for v in (np.nan, np.inf, 0.3):
            with self.assertRaises(ValueError):
                mapper.update(2 * STEP, (_move(arms[0], [v, 0, 0]), arms[1]), arms)
        with self.assertRaises(CaptureError):
            mapper.update(2 * STEP, arms, (_move(arms[0], [0.05, 0, 0]), arms[1]), True)
        self.assertFalse(mapper.locked)
        self.assertEqual(mapper.stamp_ns, STEP)
        mapper.update(2 * STEP, arms, arms, True)
        with self.assertRaises(TimeoutError):
            mapper.update(10 * STEP, arms, arms, True)

    def test_palm_closure_across_clutch_widths_and_orientations(self):
        """Close and reopen along arbitrary axes without reversing or crossing."""
        palms = _palms()
        for human_span in (0.25, 0.45, 0.65):
            for robot_span in (0.20, 0.32, 0.58):
                for rot in (Rotation.identity(), Rotation.from_rotvec([1.1, 0.6, -0.9])):
                    mapper = ArmRetargeter(DIRECT)
                    robot = _approach(robot_span, rot)
                    axis = rot.apply([0., 1., 0.])
                    closing = np.linspace(human_span, 0.04, 21)
                    spans = []
                    for i, width in enumerate(np.r_[closing, closing[-2::-1]], start=1):
                        human = _approach(width, rot)
                        goals = mapper.update(i * STEP, human, robot, palms=palms)
                        right, left = (g.wrist.position for g in goals)
                        spans.append((left - right) @ axis)
                        assert_allclose(right + left, sum(a.wrist.position for a in robot),
                                        atol=1e-10)
                    self.assertLessEqual(max(np.diff(spans[:21])), 1e-10)
                    assert_allclose(min(spans), 2 * 0.030 + DIRECT.palm_clearance)
                    assert_allclose(spans, spans[::-1])
                    self.assertFalse(mapper.palm_active)
                    for g, a in zip(goals, robot):
                        _assert_pose(g.wrist, a.wrist)

    def test_palm_travel_is_calibrated_once(self):
        """Use the same fraction of opening for any starting span and input scale."""
        for gain, start, opening in ((1.0, 0.45, 0.32), (1.4, 0.23, 0.50)):
            mapper = ArmRetargeter(replace(DIRECT, translation_gain=gain))
            robot = _approach(opening)
            limit = 2 * 0.030 + DIRECT.palm_clearance
            for i, f in enumerate(np.linspace(0., 1., 11), start=1):
                human = _approach((1 - f) * start + f * limit / gain)
                # Finger motion in free space must not change the arm mapping.
                palms = _palms(0.045) if i == 6 else _palms()
                right, left = mapper.update(i * STEP, human, robot, palms=palms)
                actual = left.wrist.position[1] - right.wrist.position[1]
                self.assertAlmostEqual(actual, (1 - f) * opening + f * limit)

    def test_closed_start_and_coincident_wrists(self):
        """Avoid instant attraction when there is no available closing travel."""
        mapper = ArmRetargeter(DIRECT)
        robot = _approach(0.20)
        mapper.update(STEP, _approach(0.06), robot, palms=_palms())
        goals = mapper.update(2 * STEP, _approach(0.059), robot, palms=_palms())
        self.assertFalse(mapper.palm_active)
        self.assertAlmostEqual(goals[1].wrist.position[1] - goals[0].wrist.position[1], 0.199)
        with self.assertRaises(ValueError):
            mapper.update(3 * STEP, _approach(0.), robot, palms=_palms())
        self.assertEqual(mapper.stamp_ns, 2 * STEP)

    def test_turn_sideways_in_free_space(self):
        """Turn both wrists away without a lateral push from the separation guard."""
        mapper = ArmRetargeter(DIRECT)
        robot = _approach(0.41)
        mapper.update(STEP, _approach(0.44), robot, palms=_palms())
        previous = None
        for i, angle in enumerate(range(0, 181), start=2):
            rot = Rotation.from_euler('z', angle, degrees=True)
            human = tuple(replace(a, wrist=Pose(a.wrist.position, rot)) for a in _approach(0.28))
            right, left = mapper.update(i * STEP, human, robot, palms=_palms())
            if previous is not None:
                self.assertLess(np.linalg.norm(right.wrist.position - previous), 0.001)
            previous = right.wrist.position
        self.assertFalse(mapper.palm_active)
        assert_allclose(left.wrist.position - right.wrist.position, [0., 0.25, 0.])

    def test_turn_cannot_release_overlapping_hands(self):
        """Reject a turn into the other hand, then accept it with enough room."""
        mapper = ArmRetargeter(DIRECT)
        robot = _approach(0.36)
        palms = tuple(replace(p, points=np.vstack((p.points, p.center + [0.1, 0., 0.],
                                                   p.center - [0.1, 0., 0.]))) for p in _palms())

        def turn(step, angle, width):
            rot = Rotation.from_euler('z', angle, degrees=True)
            human = tuple(replace(a, wrist=Pose(a.wrist.position, rot)) for a in _approach(width))
            mapper.update(step * STEP, human, robot, palms=palms)

        turn(1, 0, 0.36)
        for step, angle in enumerate(np.linspace(10, 89, 9), start=2):
            turn(step, angle, 0.18)
        with self.assertRaisesRegex(ValueError, 'Separate'):
            turn(11, 91, 0.18)
        self.assertTrue(mapper.palm_active)
        self.assertEqual(mapper.stamp_ns, 10 * STEP)
        turn(12, 91, 0.28)
        self.assertFalse(mapper.palm_active)

    def test_fingers_and_staggered_grasp(self):
        """Keep intentional depth differences and update a single moving finger."""
        mapper = ArmRetargeter(replace(DIRECT, smoothing_time=0.035))
        robot = _approach(0.36)
        for i, span in enumerate(np.linspace(0.36, 0.045, 16), start=1):
            human = _approach(span)
            human = (_move(human[0], [0.012 * (i - 1) / 15, 0., 0.]), human[1])
            goals = mapper.update(i * STEP, human, robot, palms=_palms())
        self.assertTrue(mapper.palm_active)
        fingers = (_palms(0.045)[0], _palms()[1])
        for i in range(17, 36):
            goals = mapper.update(i * STEP, human, robot, palms=fingers)
            delta = goals[1].wrist.position - goals[0].wrist.position
            self.assertGreaterEqual(delta[1], 0.063 + 0.030 + DIRECT.palm_clearance - 1e-10)
        assert_allclose(delta, [-0.012, 0.103, 0.], atol=2e-6)
        self.assertRaises(ValueError, replace, fingers[0], points=np.full((1, 3), np.nan))
        self.assertRaises(ValueError, replace, DIRECT, palm_clearance=-0.001)

    def test_opposition_and_capture_precedence(self):
        """Back-facing hands stay independent. Capture and release never attract."""
        robot = _approach(0.36)
        for opposed in (False, True):
            mapper = ArmRetargeter(DIRECT)
            palms = _palms() if opposed else _palms()[::-1]
            for i, span in enumerate(np.linspace(0.32, 0.04, 12), start=1):
                human = _approach(span)
                goals = mapper.update(i * STEP, human, robot, palms=palms)
            self.assertEqual(mapper.palm_active, opposed)
            if not opposed:
                assert_allclose(goals[1].wrist.position[1] - goals[0].wrist.position[1], 0.08)
            captured = mapper.update(13 * STEP, human, goals, True, palms=palms)
            self.assertFalse(mapper.palm_active)
            self.assertTrue(mapper.locked)
            for i, locked in ((14, True), (15, False), (16, False)):
                pair = mapper.update(i * STEP, _approach(0.025), goals, locked, palms=_palms(0.04))
                self.assertFalse(mapper.palm_active)
                for g, a in zip(pair, captured):
                    _assert_pose(g.wrist, a.wrist)

    def test_palm_orientation_and_clutch_bias(self):
        """Correct a tilted robot wrist without binding the result to a base axis."""
        arms = _approach(0.40)
        tilt = Rotation.from_rotvec([0.12, 0., 0.])
        right = replace(arms[0], wrist=Pose(arms[0].wrist.position + [0., 0., 0.04], tilt))
        mapper = ArmRetargeter(DIRECT)
        for i, span in enumerate(np.linspace(0.40, 0.05, 15), start=1):
            goals = mapper.update(i * STEP, _approach(span), (right, arms[1]), palms=_palms())
        right, left = (g.wrist for g in goals)
        self.assertLess(right.rotation.magnitude(), 1e-4)
        self.assertLess(abs(right.position[2] - left.position[2]), 1e-5)
