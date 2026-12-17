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

"""ROBOTIS hand retargeting from 21 hand points to 20 joint angles."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from refined_retargeting.hand_kinematics import (
    finger_joints, finger_points, HandKinematics, MIRROR, TIP_POINTS)
from refined_retargeting.thumb_pinch import PinchConfig, ThumbPinch
from scipy.spatial.transform import Rotation


WARMUP = 60


def _unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError('finger directions must define nondegenerate joint frames')
    return v / length


def _perp(v, n):
    """Return the unit component of v orthogonal to n."""
    return _unit(v - (v @ n) * n)


def _twist(rotvec, axis):
    """Return the twist angle of a rotation about an axis."""
    angle = np.linalg.norm(rotvec)
    if angle < 1e-9:
        return 0.0
    v = np.sin(angle / 2) * rotvec / angle
    return 2 * np.arctan2(v @ axis, np.cos(angle / 2))


def _frame(axis, bone):
    """Return the segment frame built from a flexion axis and a bone."""
    axis = _perp(axis, bone)
    return np.stack([axis, bone, np.cross(axis, bone)], 1)


def _bones(points, finger):
    """Return the unit bone directions of a finger, base to tip."""
    return [_unit(v) for v in np.diff(points[finger_points(finger)], axis=0)]


class FingerTheta:
    """Measure finger joint angles relative to an open-hand reference."""

    def __init__(self, open_hand_points: np.ndarray) -> None:
        """Store the bones and joint axes of the open hand."""
        ref = np.asarray(open_hand_points, dtype=float)
        # out of the palm of the left-hand points: index and little knuckles seen from the wrist
        normal = _unit(np.cross(ref[17] - ref[0], ref[5] - ref[0]))
        self.ref = {}
        for f in range(1, 5):
            nb = _bones(ref, f)
            flex = [_unit(np.cross(b, normal)) for b in nb]
            self.ref[f] = (nb[0], flex, _perp(normal, nb[0]),
                           [_frame(flex[0], b) for b in nb])

    def angles(self, points: np.ndarray) -> dict:
        """Return the spread and flexion angles of each finger."""
        points = np.asarray(points, dtype=float)
        out = {}
        for f, (b0, flex_axes, spread_axis, frames0) in self.ref.items():
            cb = _bones(points, f)
            axis = np.cross(b0, cb[0])
            s, c = np.linalg.norm(axis), b0 @ cb[0]
            swing = (Rotation.from_rotvec(axis / s * np.arctan2(s, c)) if s > 1e-9
                     else Rotation.identity())
            a = swing.apply(flex_axes[0])
            world = [_frame(a, b) @ F0.T for b, F0 in zip(cb, frames0)]
            local = np.stack([world[0], world[0].T @ world[1], world[1].T @ world[2]])
            rv = Rotation.from_matrix(local).as_rotvec()
            out[f] = (_twist(rv[0], spread_axis),
                      [_twist(r, ax) for r, ax in zip(rv, flex_axes)])
        return out


class HandRetargeter:
    """Retarget 21 human hand points to the ROBOTIS hand."""

    def __init__(self, description: str, side: str = 'right',
                 finger_gain: Sequence[float] = (1.0, 1.0, 1.0),
                 pinch: PinchConfig = PinchConfig(),
                 pad_offsets: Optional[np.ndarray] = None) -> None:
        """
        Initialize the retargeter from the left-hand description for either side.

        finger_gain scales the copied mcp, pip and dip flexion of the index to pinky fingers.
        pad_offsets (5, 3) overrides the fingertip pad points found on the fingertip meshes.
        """
        if side not in ('left', 'right'):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.side = side
        self.finger_gain = np.asarray(finger_gain, dtype=float)
        if (self.finger_gain.shape != (3,) or not np.isfinite(self.finger_gain).all()
                or (self.finger_gain < 0).any()):
            raise ValueError('finger_gain must be 3 values >= 0 (mcp, pip, dip), '
                             f'got {finger_gain}')
        self.pinch = pinch
        self.kin = HandKinematics(description, pad_offsets)
        self.robot_lengths = self.kin.finger_lengths()
        self.reset()

    @property
    def calibrated(self) -> bool:
        """Return whether an open-hand reference is set."""
        return self.thumb is not None

    def reset(self) -> None:
        """Drop the calibration."""
        self.fingers = self.thumb = self.scale = None

    def calibrate(self, open_hand_points: np.ndarray) -> None:
        """Calibrate the finger scaling and reference on an open hand."""
        P = self._to_left(open_hand_points)
        self.scale = self.robot_lengths / (np.linalg.norm(P[TIP_POINTS] - P[0], axis=1) + 1e-6)
        self.fingers = FingerTheta(P)
        self.thumb = ThumbPinch(self.kin, P, self.scale, self.pinch)
        for _ in range(WARMUP):
            self.retarget(open_hand_points)

    def retarget(self, points: np.ndarray) -> np.ndarray:
        """Convert 21 hand points into joint1..20 angles of this side."""
        P = self._to_left(points)
        q = self.thumb.solve(self._theta_copy(P), P)
        return q * self.kin.mirror_sign if self.side == 'right' else q

    def _theta_copy(self, P):
        """Return the copied index to pinky angles of left-hand points."""
        ang, L = self.fingers.angles(P), self.kin.limits
        q = np.zeros(20)
        for f in range(1, 5):
            spread, flex = ang[f]
            ids = finger_joints(f)
            q[ids] = np.clip([0.0 if f == 2 else spread - ang[2][0],
                              *(self.finger_gain * flex)], *L[ids].T)
            if f > 2:
                q[ids[0]] = min(q[ids[0]], q[finger_joints(f - 1)[0]])
        return q

    def _to_left(self, points):
        """Return the points in the left-hand convention."""
        P = np.asarray(points, dtype=float)
        if P.shape != (21, 3):
            raise ValueError(f'expected (21, 3) points, got {P.shape}')
        if not np.isfinite(P).all():
            raise ValueError('hand points must be finite')
        bones = np.diff(P[1:].reshape(5, 4, 3), axis=1)
        if np.any(np.linalg.norm(bones, axis=2) < 1e-7):
            raise ValueError('hand points must have nonzero finger bone lengths')
        return P * MIRROR if self.side == 'right' else P


__all__ = ['HandRetargeter', 'PinchConfig']
