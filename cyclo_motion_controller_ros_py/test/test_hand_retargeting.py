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

"""Round-trip synthetic HX5-D20 motions through both hand retargeters without ROS."""

from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from numpy.testing import assert_allclose
from refined_retargeting.hand_kinematics import HandKinematics, MIRROR, PAD_NORMAL_AXIS
from refined_retargeting.retargeter import HandRetargeter, PinchConfig
from retargeting.seq_retarget import ROBOTISHandRetargeter


def _model(side):
    package = Path(__file__).resolve().parents[2] / 'cyclo_motion_controller_models'
    if not package.is_dir():
        from ament_index_python.packages import get_package_share_directory
        package = Path(get_package_share_directory('cyclo_motion_controller_models'))
    return package / 'models' / 'hx5_d20' / f'hx5_d20_{side}.urdf'


def _offsets(depth):
    # Synthetic pad thickness allows testing landmark and contact semantics
    # independently, without external mesh packages or operator calibration.
    return depth * np.eye(3)[PAD_NORMAL_AXIS]


def _wide_pose():
    q = np.zeros(20)
    q[:8] = np.deg2rad([0, 85, -15, 0, 0, 50, 20, 5])
    return q


class HandRetargetingTest(unittest.TestCase):
    """Exercise the actual joint axes, limits and fingertip frames of both hands."""

    @classmethod
    def setUpClass(cls):
        """Give the bundled URDF the numeric joint names of robotis_hand_description."""
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.description = str(Path(work.name) / 'left.urdf')
        tree = ET.parse(_model('left'))
        for joint in tree.findall("joint[@type='revolute']"):
            joint.set('name', joint.find('child').get('link').replace('link', 'joint'))
        tree.write(cls.description)
        cls.kin = HandKinematics(cls.description, pad_offsets=_offsets(0.012))
        cls.links = [cls.kin.model.getFrameId(f'finger_l_link{i}') for i in range(1, 21)]

    def _points(self, q):
        """Use joint origins and the five end frames as 21 input landmarks."""
        k = self.kin
        k.fk(q)
        points = np.zeros((21, 3))
        for f in range(5):
            for j in range(1, 4):
                points[4 * f + j] = k.pose(self.links[4 * f + j]).translation
            points[4 * f + 4] = k.pose(k.tips[f]).translation
        return points

    def _pads(self, q, partner=1):
        self.kin.fk(q)
        return np.array([self.kin.pad(f, np.arange(20))[0] for f in (0, partner)])

    def _dexpilot(self, side='left'):
        return ROBOTISHandRetargeter(str(_model(side)), side, pad_offsets=self.kin.pads)

    def _check_limits(self, q):
        self.assertEqual(q.shape, (20,))
        self.assertTrue(np.isfinite(q).all())
        lo, hi = self.kin.limits.T
        self.assertTrue(np.all((q >= lo - 1e-8) & (q <= hi + 1e-8)))

    def test_dexpilot_slide(self):
        """Opposite thumb bends should translate a tip even at fixed distal direction."""
        start, end = np.zeros(20), np.zeros(20)
        start[:4] = np.deg2rad([0, 75, -10, -70])
        end[:4] = np.deg2rad([0, 75, -70, -10])
        distance = np.linalg.norm(self._pads(end)[0] - self._pads(start)[0])
        for side, mirror, sign in [('left', 1, 1), ('right', MIRROR, self.kin.mirror_sign)]:
            with self.subTest(side=side):
                solver = self._dexpilot(side)
                solver.retarget(self._points(np.zeros(20)) * mirror)
                solver.last_qpos = start * sign
                solver.filter.reset()
                for ref in np.linspace(start, end, 31):
                    q = solver.retarget(self._points(ref) * mirror).robot_qpos * sign
                    self._check_limits(q)
                error = np.linalg.norm(self._pads(q)[0] - self._pads(end)[0])
                self.assertLess(error, distance * 0.2)

    def test_bimanual_opening(self):
        """Recover a held aperture with unequal hand sizes and finger proportions."""
        proportions = np.ones((21, 1))
        proportions[1:, 0] = np.repeat([1.08, 0.92, 1.04, 0.95, 1.0], 4)
        for refined in (False, True):
            with self.subTest(refined=refined, mirrored=True):
                left, right = self._check_opening(refined, 1.15 * MIRROR)
                assert_allclose(left, right, atol=0.005)
            with self.subTest(refined=refined, mirrored=False):
                # Different proportions change the human pinch distance and
                # can start thumb rotation earlier, even for the same opening.
                self._check_opening(refined, 1.15 * proportions * MIRROR)

    def _check_opening(self, refined, right_scale):
        goal = _wide_pose()
        targets = np.linspace(np.zeros(20), goal, 31)
        points = [self._points(q) for q in targets]
        expected = np.linalg.norm(np.diff(self._pads(goal), axis=0))
        hands = []
        for side, scale in [('left', 0.8), ('right', right_scale)]:
            if refined:
                r = HandRetargeter(self.description, side, pad_offsets=self.kin.pads)
                r.calibrate(points[0] * scale)
            else:
                r = self._dexpilot(side)
            hands.append((r, scale))
        for p in points + [points[-1]] * 60:
            q = [r.retarget(p * scale) for r, scale in hands]
            if not refined:
                q = [result.robot_qpos for result in q]
            q[1] *= self.kin.mirror_sign
            for pose in q:
                self._check_limits(pose)
        for pose in q:
            gap = np.linalg.norm(np.diff(self._pads(pose), axis=0))
            self.assertAlmostEqual(gap, expected, delta=0.002)
            self.assertLess(np.linalg.norm(self._points(pose)[4] - points[-1][4]), 0.002)
        return q

    def test_refined_tip_and_contact(self):
        """Pad thickness affects pinch contact but leaves free-space tracking unchanged."""
        points = [self._points(q) for q in np.linspace(np.zeros(20), _wide_pose(), 31)]
        pinch = points[-1].copy()
        pinch[4] = pinch[8] + 0.1 * (pinch[4] - pinch[8])
        free, closed = [], []
        for thickness in (0.006, 0.018):
            r = HandRetargeter(self.description, 'left', pad_offsets=_offsets(thickness))
            r.calibrate(points[0])
            for p in points:
                q = r.retarget(p)
            free.append(q)
            for _ in range(15):
                q = r.retarget(pinch)
                self._check_limits(q)
            closed.append(q)
        assert_allclose(free[0], free[1], atol=1e-8)
        self.assertGreater(np.linalg.norm(closed[0] - closed[1]), 1e-3)

    def test_refined_moving_grasp(self):
        """Transporting a closed hand must leave its grasp command unchanged."""
        pinch = PinchConfig(grasp=tuple(np.deg2rad([60, 85])))
        r = HandRetargeter(self.description, 'left', pinch=pinch, pad_offsets=self.kin.pads)
        r.calibrate(self._points(np.zeros(20)))
        goal = _wide_pose()
        goal[8:] = np.tile(np.deg2rad([0, 55, 35, 10]), 3)
        for ref in np.linspace(np.zeros(20), goal, 31):
            q = r.retarget(self._points(ref))
        self.assertGreater(r.thumb.grasp, 0)
        held = self._points(goal)
        for dx in np.linspace(0.005, 0.075, 15):
            moved = r.retarget(held + [dx, 0, 0])
            self._check_limits(moved)
            assert_allclose(moved[:4], q[:4], atol=1e-7)

    def test_dexpilot_gradient(self):
        """Check derivatives in free motion and with two simultaneous pinch partners."""
        opt = self._dexpilot().optimizer
        p = self._points(_wide_pose())
        self._check_gradient(opt, p)
        p[8] = p[4] + [0.005, 0, 0]
        p[12] = p[4] + [0.0, 0.005, 0]
        self._check_gradient(opt, p)
        self.assertTrue(opt.projected[:2].all())

    def _check_gradient(self, opt, p):
        origins, tasks = opt.target_link_human_indices
        directions = p[4::4] - p[3::4]
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        objective = opt.get_objective_function(p[tasks] - p[origins], np.zeros(20), directions)
        q = self.kin.limits.mean(axis=1) * 0.5
        grad = np.empty_like(q)
        objective(q, grad)
        eps = 1e-6
        empty = np.empty(0)
        numerical = [(objective(q + d, empty) - objective(q - d, empty)) / (2 * eps)
                     for d in eps * np.eye(20)]
        assert_allclose(grad, numerical, atol=1e-8)

    def test_dexpilot_pinch(self):
        """Latch and release at the same calibrated gap for two sizes and hand sides."""
        p = self._points(_wide_pose())
        mid = (p[4] + p[8]) / 2
        direction = (p[4] - p[8]) / np.linalg.norm(p[4] - p[8])
        hands = [('left', 0.7, 1), ('right', 1.25 * MIRROR, self.kin.mirror_sign)]
        for side, scale, sign in hands:
            with self.subTest(side=side):
                r = self._dexpilot(side)
                r.retarget(self._points(np.zeros(20)) * scale)
                near, far = r.optimizer.project_dist, r.optimizer.escape_dist
                between = (near + far) / 2
                for width, active in [(between, False), (near * 0.9, True),
                                      (between, True), (far * 1.1, False)]:
                    p[4] = mid + direction * width / 2
                    p[8] = mid - direction * width / 2
                    for _ in range(15):
                        q = r.retarget(p * scale).robot_qpos * sign
                        self._check_limits(q)
                    self.assertEqual(r.optimizer.projected[0], active)
                    if active:
                        # The surfaces should meet while the end frames remain apart.
                        self.assertLess(np.linalg.norm(np.diff(self._pads(q), axis=0)), 0.005)
                        tips = self._points(q)
                        self.assertGreater(np.linalg.norm(tips[4] - tips[8]), 0.015)

    def test_dexpilot_pinch_spread(self):
        """Moving only the thumb must not roll a curled finger or lock its spread."""
        hands = [('left', 0.8, 1), ('right', 1.15 * MIRROR, self.kin.mirror_sign)]
        for partner, thumb_base in [(1, 0), (2, -25)]:
            # Forward kinematics of a stationary finger and an approaching thumb.
            spread = 4 * partner
            held = np.zeros(20)
            held[spread + 1:spread + 4] = np.deg2rad([60, 60, 30])
            closed = held.copy()
            closed[:4] = np.deg2rad([thumb_base, 86, -40, -45])
            for side, scale, sign in hands:
                with self.subTest(side=side, partner=partner):
                    r = self._dexpilot(side)
                    max_step = r.robot.model.velocityLimit / 30  # synthetic 30 Hz trajectory
                    for ref in np.linspace(np.zeros(20), held, 31):
                        q = r.retarget(self._points(ref) * scale).robot_qpos * sign
                    self.assertFalse(r.optimizer.projected.any())
                    for ref in list(np.linspace(held, closed, 31)) + [closed] * 30:
                        previous = q
                        q = r.retarget(self._points(ref) * scale).robot_qpos * sign
                        self._check_limits(q)
                        self.assertLess(abs(q[spread]), np.deg2rad(1))
                        self.assertTrue(np.all(abs(q - previous) < max_step))
                    self.assertTrue(r.optimizer.projected[partner - 1])
                    pads = self._pads(q, partner)
                    self.assertLess(np.linalg.norm(pads[0] - pads[1]), 0.005)
                    self.assertLess(self.kin.pad_normal(0) @ self.kin.pad_normal(partner), 0)

                    # A deliberate change in spread must still reach the robot
                    # while the same pair remains in contact.
                    tilted = closed.copy()
                    tilted[spread] = np.deg2rad(10)
                    for ref in np.linspace(closed, tilted, 31):
                        q = r.retarget(self._points(ref) * scale).robot_qpos * sign
                        self.assertTrue(r.optimizer.projected[partner - 1])
                    self.assertAlmostEqual(q[spread], tilted[spread], delta=np.deg2rad(2))
                    pads = self._pads(q, partner)
                    self.assertLess(np.linalg.norm(pads[0] - pads[1]), 0.005)
                    for ref in np.linspace(tilted, held, 31):
                        q = r.retarget(self._points(ref) * scale).robot_qpos * sign
                        self.assertAlmostEqual(q[spread], ref[spread], delta=np.deg2rad(2))
                    self.assertFalse(r.optimizer.projected.any())

    def test_dexpilot_two_partners(self):
        """Concurrent contacts must preserve the same spread as free tracking."""
        r, free = self._dexpilot(), self._dexpilot()
        free.optimizer.project_dist = 0.0
        closed = np.zeros(20)
        closed[:4] = np.deg2rad([-13, 86, -40, -45])
        closed[5:8] = closed[9:12] = np.deg2rad([60, 60, 30])
        tilted = closed.copy()
        tilted[4::4] = np.deg2rad([-5, 5, -5, 5])
        for ref in np.vstack([np.linspace(np.zeros(20), closed, 31),
                              np.linspace(closed, tilted, 31)]):
            points = self._points(ref)
            actual = r.retarget(points).robot_qpos
            expected = free.retarget(points).robot_qpos
            assert_allclose(actual[4::4], expected[4::4], atol=1e-8)
            assert_allclose(actual[12:], expected[12:], atol=1e-8)
        self.assertTrue(r.optimizer.projected[:2].all())

    def test_dexpilot_missing_hand(self):
        """Reject tracking loss before calibration and preserve an existing warm start."""
        r = self._dexpilot()
        with self.assertRaises(ValueError):
            r.retarget(np.zeros((21, 3)))
        self.assertFalse(r.is_calibrated)
        r.retarget(self._points(np.zeros(20)))
        p = self._points(_wide_pose())
        r.retarget(p)
        last, filtered = r.last_qpos.copy(), r.filter.y.copy()
        p[4] = np.nan
        with self.assertRaises(ValueError):
            r.retarget(p)
        assert_allclose(r.last_qpos, last)
        assert_allclose(r.filter.y, filtered)

    def test_dexpilot_without_meshes(self):
        """Preserve frame-based retargeting with a kinematics-only URDF."""
        tree = ET.parse(_model('left'))
        for link in tree.findall('link'):
            for collision in link.findall('collision'):
                link.remove(collision)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'no_mesh.urdf'
            tree.write(path)
            with self.assertWarnsRegex(RuntimeWarning, 'project fingertip frames'):
                r = ROBOTISHandRetargeter(str(path), 'left')
            self.assertIsNone(r.optimizer.pad_offsets)
            self._check_limits(r.retarget(self._points(np.zeros(20))).robot_qpos)
