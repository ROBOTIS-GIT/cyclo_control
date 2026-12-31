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

import os
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import xacro


JOINT_NAMES = [f'finger_l_joint{i}' for i in range(1, 21)]
WRIST_LINK = 'hx5_d20_left_base'
TIP_LINKS = [f'finger_end_l_link{f}' for f in range(1, 6)]

TIP_POINTS = [4, 8, 12, 16, 20]
THUMB = np.arange(4)

PAD_NORMAL_AXIS = [2, 0, 0, 0, 0]
FLEX_AXIS = [0, 1, 1, 1, 1]
MIRROR = np.array([1.0, -1.0, 1.0])


def finger_joints(finger: int) -> np.ndarray:
    """Return the spread, mcp, pip and dip joint indices of finger 1..4."""
    return np.arange(4 * finger, 4 * finger + 4)


def finger_points(finger: int) -> np.ndarray:
    """Return the MediaPipe point indices of finger 0..4, base to tip."""
    return np.arange(1 + 4 * finger, 5 + 4 * finger)


def _read_stl(path):
    """Return the triangles (N, 3, 3) of a binary or ASCII STL file."""
    with open(path, 'rb') as f:
        b = f.read()
    if b[:5] == b'solid' and b'facet' in b[:300]:
        v = [ln.split()[1:] for ln in b.decode().splitlines() if ln.strip().startswith('vertex')]
        return np.array(v, dtype=float).reshape(-1, 3, 3)
    n = struct.unpack('<I', b[80:84])[0]
    record = np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')])
    rec = np.frombuffer(b[84:84 + 50 * n], dtype=record)
    return rec['v'].reshape(-1, 3, 3).astype(float)


def _resolve(uri):
    """Return the file path of a package:// or file:// mesh URI."""
    if uri.startswith('package://'):
        from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
        package, rel = uri[len('package://'):].split('/', 1)
        try:
            return os.path.join(get_package_share_directory(package), rel)
        except PackageNotFoundError as exc:
            raise FileNotFoundError(f'Cannot locate mesh package {package}') from exc
    return uri[len('file://'):] if uri.startswith('file://') else uri


def _ray_exit(tri, origin, direction):
    """Return the farthest point where a ray leaves a triangle mesh."""
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - v0
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        raise ValueError('the pad normal through the fingertip frame misses the fingertip mesh')
    return origin + direction * t[hit].max()


def pad_offsets_from_meshes(urdf_xml: str, tip_links=TIP_LINKS) -> np.ndarray:
    """Return each pad point in its fingertip frame, where the pad normal leaves the mesh."""
    root = ET.fromstring(urdf_xml)
    links = {link.get('name'): link for link in root.iter('link')}
    joints = {j.find('child').get('link'): j for j in root.iter('joint')
              if j.find('child') is not None}
    pads = []
    for tip, axis in zip(tip_links, PAD_NORMAL_AXIS):
        joint = joints[tip]
        origin = joint.find('origin')
        xyz, rpy = (np.array((origin.get(k, '0 0 0') if origin is not None else '0 0 0').split(),
                             float) for k in ('xyz', 'rpy'))
        collision = links[joint.find('parent').get('link')].find('collision')
        mesh = collision.find('geometry/mesh') if collision is not None else None
        if mesh is None:
            raise FileNotFoundError(f'{tip} has no fingertip collision mesh')
        placed = collision.find('origin')
        if np.any(rpy) or (placed is not None and np.any(np.array(
                f"{placed.get('xyz', '0 0 0')} {placed.get('rpy', '0 0 0')}".split(), float))):
            raise ValueError(f'{tip}: need an unrotated tip frame on a mesh collision; '
                             'pass pad_offsets')
        tri = _read_stl(_resolve(mesh.get('filename'))) * np.array(
            mesh.get('scale', '1 1 1').split(), float)
        pads.append(_ray_exit(tri, xyz, np.eye(3)[axis]) - xyz)
    return np.array(pads)


FINGER_FLEX = np.concatenate([finger_joints(f)[1:] for f in range(1, 5)])


class HandKinematics:
    """Forward kinematics, frame Jacobians and pad points of the left ROBOTIS hand."""

    def __init__(self, description: str, pad_offsets=None) -> None:
        """Load the left-hand xacro or URDF; pad points default to the fingertip mesh surfaces."""
        xml = xacro.process_file(str(description)).toxml()
        self.model = pin.buildModelFromXML(xml)
        self.data = self.model.createData()
        self.idx = [self.model.joints[self.model.getJointId(n)].idx_q for n in JOINT_NAMES]
        if self.model.nq != 20 or sorted(self.idx) != list(range(20)):
            raise ValueError(f'{description}: expected 20 revolute joints {JOINT_NAMES}')
        self.limits = np.stack([self.model.lowerPositionLimit[self.idx],
                                self.model.upperPositionLimit[self.idx]], axis=1)
        frame = self.model.getFrameId
        self.wrist = frame(WRIST_LINK, pin.BODY)
        self.tips = [frame(n, pin.BODY) for n in TIP_LINKS]
        self.pads = (pad_offsets_from_meshes(xml) if pad_offsets is None
                     else np.asarray(pad_offsets, dtype=float).reshape(5, 3))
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

    def tip(self, finger, cols):
        """Return the fingertip frame origin and its world-frame Jacobian columns."""
        T, Jl = self._frame(self.tips[finger])
        return T.translation, T.rotation @ Jl[:3, cols]

    def pad(self, finger, cols):
        """Return the pad contact point of a finger and its Jacobian columns."""
        T, Jl = self._frame(self.tips[finger])
        offset = self.pads[finger]
        J = T.rotation @ (Jl[:3] - pin.skew(offset) @ Jl[3:])
        return T.translation + T.rotation @ offset, J[:, cols]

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
    'pad_offsets_from_meshes',
]
