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

"""Articulated HX5 hand envelopes for AI Worker palm approach."""

from itertools import product
from pathlib import Path

import numpy as np
import pinocchio as pin
from retargeting.arm_retargeter import Palm
import xacro


class HX5Palm:
    """Combine the follower's wrist mount with the articulated hand description."""

    def __init__(self, follower, wrist, side, description, revision):
        """Cache mesh bounds once, keeping only eight corners per collision mesh."""
        base = f'hx5_d20_{side}_base'
        arm = pin.buildModelFromUrdf(str(follower))
        if not all(arm.existFrame(name, pin.BODY) for name in (wrist, base)):
            raise ValueError(f'Expected {wrist} and {base} in {follower}')
        link, hand = (arm.frames[arm.getFrameId(n, pin.BODY)] for n in (wrist, base))
        if link.parentJoint != hand.parentJoint:
            raise ValueError(f'{base} must be rigidly attached to {wrist}')
        mount = link.placement.inverse() * hand.placement

        folder = Path(description)
        source = folder / 'urdf' / f'hx5_d20_{revision}' / f'hx5_d20_{side}.xacro'
        xml = xacro.process_file(str(source)).toxml()
        model = pin.buildModelFromXML(xml)
        self.model = model
        self.data = model.createData()
        self.names = tuple(model.names)[1:]
        if model.nq != len(self.names) or not model.existFrame(base, pin.BODY):
            raise ValueError(f'Unexpected HX5 joint layout in {source}')
        base_id = model.getFrameId(base, pin.BODY)
        self.to_wrist = mount * model.frames[base_id].placement.inverse()
        geometry = pin.buildGeomFromUrdfString(
            model, xml, pin.GeometryType.COLLISION, package_dirs=[str(folder.parent)])
        self.boxes = []
        base_points = []
        for obj in geometry.geometryObjects:
            vertices = obj.geometry.vertices()
            corners = np.array(list(product(*zip(vertices.min(0), vertices.max(0)))))
            box = corners @ obj.placement.rotation.T + obj.placement.translation
            self.boxes.append((obj.parentJoint, box))
            if obj.parentFrame == base_id:
                base_points.append(box)
        if not base_points or {i for i, _ in self.boxes} != set(range(model.njoints)):
            raise ValueError(f'Incomplete palm or finger collision meshes in {source}')

        # HX5 base convention is +X out of the palm, +Z toward the digits.
        points = np.vstack(base_points)
        lo, hi = points.min(0), points.max(0)
        center = (lo + hi) / 2
        center[0] = hi[0]
        self.center = self.to_wrist.act(center)
        self.normal = mount.rotation[:, 0].copy()
        self.width = hi[1] - lo[1]

    def at(self, positions):
        """Return the support points at the measured joint angles in model order."""
        q = np.asarray(positions, dtype=float)
        if q.shape != (self.model.nq,) or not np.isfinite(q).all():
            raise ValueError('Invalid HX5 finger positions')
        pin.forwardKinematics(self.model, self.data, q)
        points = []
        for joint, box in self.boxes:
            pose = self.to_wrist * self.data.oMi[joint]
            points.append(box @ pose.rotation.T + pose.translation)
        return Palm(self.center, self.normal, self.width, np.vstack(points))
