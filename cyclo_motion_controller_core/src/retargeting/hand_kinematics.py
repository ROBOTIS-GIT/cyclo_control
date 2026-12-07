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

"""Kinematics of the ROBOTIS hand for retargeting."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import xacro


JOINT_NAMES = [f'finger_l_joint{i}' for i in range(1, 21)]
WRIST_LINK = 'hx5_d20_left_base'
TIP_LINKS = [f'finger_end_l_link{f}' for f in range(1, 6)]
THUMB_IP_LINK = 'finger_l_link4'
THUMB_MCP_LINK = 'finger_l_link3'

TIP_POINTS = [4, 8, 12, 16, 20]
THUMB = np.arange(4)

PAD = np.array([
    [0.0, -0.00375, 0.0125],
    [0.0125, 0.0, 0.00375],
    [0.0125, 0.0, 0.00375],
    [0.0125, 0.0, 0.00375],
    [0.0125, 0.0, 0.00375],
])
PAD_NORMAL_AXIS = [2, 0, 0, 0, 0]
FLEX_AXIS = [0, 1, 1, 1, 1]
MIRROR = np.array([1.0, -1.0, 1.0])


def finger_joints(finger: int) -> np.ndarray:
    """Return the spread, mcp, pip and dip joint indices of finger 1..4."""
    return np.arange(4 * finger, 4 * finger + 4)


def finger_points(finger: int) -> np.ndarray:
    """Return the MediaPipe point indices of finger 0..4, base to tip."""
    return np.arange(1 + 4 * finger, 5 + 4 * finger)


FINGER_FLEX = np.concatenate([finger_joints(f)[1:] for f in range(1, 5)])


class HandKinematics:
    """Forward kinematics, frame Jacobians and pad points of the left ROBOTIS hand."""

    def __init__(self, description: str) -> None:
        """Load the left-hand xacro or URDF."""
        self.model = pin.buildModelFromXML(xacro.process_file(str(description)).toxml())
        self.data = self.model.createData()
        self.idx = [self.model.joints[self.model.getJointId(n)].idx_q for n in JOINT_NAMES]
        if self.model.nq != 20 or sorted(self.idx) != list(range(20)):
            raise ValueError(f'{description}: expected 20 revolute joints {JOINT_NAMES}')
        self.limits = np.stack([self.model.lowerPositionLimit[self.idx],
                                self.model.upperPositionLimit[self.idx]], axis=1)
        frame = self.model.getFrameId
        self.wrist = frame(WRIST_LINK, pin.BODY)
        self.tips = [frame(n, pin.BODY) for n in TIP_LINKS]
        self.thumb_ip = frame(THUMB_IP_LINK, pin.BODY)
        self.thumb_mcp = frame(THUMB_MCP_LINK, pin.BODY)
        self.q = np.zeros(20)
        self._frames = {}
        self.mirror_sign = self._mirror_sign()

    def _mirror_sign(self) -> np.ndarray:
        """Return the joint signs that mirror the left hand into the right hand."""
        self.fk(np.zeros(20))
        sign = []
        for n in JOINT_NAMES:
            j = self.model.getJointId(n)
            axis = np.eye(3)['XYZ'.index(self.model.joints[j].shortname()[-1])]
            w = self.data.oMi[j].rotation @ axis
            sign.append(-np.sign(w @ (MIRROR * w)))
        return np.array(sign)

    def fk(self, q: np.ndarray) -> None:
        """Compute forward kinematics for joint angles in joint1..20 order."""
        self.q = np.zeros(20)
        self.q[self.idx] = q
        pin.forwardKinematics(self.model, self.data, self.q)
        self._frames = {}

    def pose(self, frame_id: int):
        """Return the world placement of a frame."""
        return pin.updateFramePlacement(self.model, self.data, frame_id)

    def _frame(self, frame_id):
        """Return the cached placement and local Jacobian of a frame."""
        if frame_id not in self._frames:
            T = self.pose(frame_id)
            Jl = pin.computeFrameJacobian(self.model, self.data, self.q, frame_id)[:, self.idx]
            self._frames[frame_id] = T, Jl
        return self._frames[frame_id]

    def point(self, frame_id, cols, offset=None):
        """Return the world position of a point in a frame and its Jacobian columns."""
        T, Jl = self._frame(frame_id)
        if offset is None:
            return T.translation.copy(), (T.rotation @ Jl[:3])[:, cols]
        J = T.rotation @ (Jl[:3] - pin.skew(offset) @ Jl[3:])
        return T.translation + T.rotation @ offset, J[:, cols]

    def pad(self, finger, cols):
        """Return the pad contact point of a finger and its Jacobian columns."""
        return self.point(self.tips[finger], cols, PAD[finger])

    def tip_axis(self, finger, axis, cols=None):
        """Return an axis of a fingertip frame and, with cols, its Jacobian columns."""
        if cols is None:
            return self.pose(self.tips[finger]).rotation[:, axis]
        T, Jl = self._frame(self.tips[finger])
        a = T.rotation[:, axis]
        return a, -pin.skew(a) @ (T.rotation @ Jl[3:])[:, cols]

    def pad_normal(self, finger, cols=None):
        """Return the pad normal of a finger."""
        return self.tip_axis(finger, PAD_NORMAL_AXIS[finger], cols)

    def flex_axis(self, finger, cols=None):
        """Return the last flexion joint axis of a finger at its tip."""
        return self.tip_axis(finger, FLEX_AXIS[finger], cols)

    def finger_lengths(self) -> np.ndarray:
        """Return the wrist-to-fingertip distances at the zero pose."""
        self.fk(np.clip(np.zeros(20), *self.limits.T))
        w = self.pose(self.wrist).translation
        return np.array([np.linalg.norm(self.pose(t).translation - w) for t in self.tips])


__all__ = [
    'FINGER_FLEX',
    'HandKinematics',
    'MIRROR',
    'THUMB',
    'TIP_POINTS',
    'finger_joints',
    'finger_points',
]
