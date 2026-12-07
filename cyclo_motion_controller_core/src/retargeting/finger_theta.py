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

"""Index to pinky joint angles copied from human hand points."""

from __future__ import annotations

import numpy as np
from retargeting.hand_kinematics import finger_points
from scipy.spatial.transform import Rotation


PALM_NORMAL = np.array([1.0, 0.0, 0.0])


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
        self.ref = {}
        for f in range(1, 5):
            nb = _bones(ref, f)
            flex = [_unit(np.cross(b, PALM_NORMAL)) for b in nb]
            self.ref[f] = (nb[0], flex, _perp(PALM_NORMAL, nb[0]),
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


__all__ = ['FingerTheta']
