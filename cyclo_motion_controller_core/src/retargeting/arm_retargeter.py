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

"""Wrist-first VR retargeting. All pairs are ordered right, left in base axes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Pose:
    """Position in metres and orientation of a wrist."""

    position: np.ndarray
    rotation: Rotation

    def relative_to(self, other: Pose) -> Pose:
        """Express this pose in the other wrist frame."""
        inverse = other.rotation.inv()
        return Pose(inverse.apply(self.position - other.position), inverse * self.rotation)


@dataclass(frozen=True)
class Arm:
    """A frame of human tracking or robot feedback with an optional elbow."""

    shoulder: np.ndarray
    wrist: Pose
    elbow: np.ndarray | None = None

    @property
    def reach(self) -> np.ndarray:
        """Return the wrist in shoulder-relative, base-aligned coordinates."""
        return self.wrist.position - self.shoulder


@dataclass(frozen=True)
class Palm:
    """Front of the palm and enclosing hand points, all in the robot wrist frame."""

    center: np.ndarray
    normal: np.ndarray
    width: float
    points: np.ndarray

    def __post_init__(self):
        """Reject incomplete geometry before using it to limit closure."""
        if (self.center.shape != (3,) or self.normal.shape != (3,)
                or self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points)
                or not np.isfinite(self.center).all() or not np.isfinite(self.points).all()
                or not np.isclose(norm(self.normal), 1.0)
                or not np.isfinite(self.width) or self.width <= 0):
            raise ValueError('Invalid wrist-relative palm geometry')


@dataclass(frozen=True)
class MappingConfig:
    """Gains and discontinuity limits in publisher units, radians and seconds."""

    translation_gain: float = 1.0
    smoothing_time: float = 0.02
    max_position_step: float = 0.10
    max_rotation_step: float = np.pi / 6
    timeout: float = 0.25
    capture_position_tolerance: float = 0.03
    capture_rotation_tolerance: float = np.deg2rad(10.0)
    palm_clearance: float = 0.01

    def __post_init__(self):
        """Reject invalid gains before the first input frame."""
        if not np.isfinite(self.smoothing_time) or self.smoothing_time < 0:
            raise ValueError('smoothing_time must be finite and non-negative')
        for value in (self.translation_gain, self.max_position_step, self.max_rotation_step,
                      self.timeout, self.capture_position_tolerance,
                      self.capture_rotation_tolerance, self.palm_clearance):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('Gains, timeouts and step limits must be finite and positive')


def _blend(previous: Pose, target: Pose, alpha: float) -> Pose:
    delta = target.rotation * previous.rotation.inv()
    return Pose(
        previous.position + alpha * (target.position - previous.position),
        Rotation.from_rotvec(alpha * delta.as_rotvec()) * previous.rotation,
    )


def _smoothstep(value):
    x = np.clip(value, 0., 1.)
    return x * x * (3. - 2. * x)


def _palm_approach(start, anchors, human, wrists, palms, gain):
    """Blend from independent motion to the observed relative palm pose."""
    # The VR publisher expresses both wrists in robot link7 axes. Apply the
    # same mounts to obtain virtual hands in the operator's two wrist frames.
    span = gain * (human[1].wrist.position - human[0].wrist.position)
    distance = norm(span)
    width = sum(p.width for p in palms) / 2
    initial = gain * norm(start[1].wrist.position - start[0].wrist.position)
    robot_span = norm(anchors[1].wrist.position - anchors[0].wrist.position)
    # Allow enough travel to absorb the clutch mismatch. Otherwise a narrower
    # robot pair can cross before the human wrists even enter the approach.
    # For parallel closure, the slope is 1 + (robot_span - initial) / travel.
    # Keeping travel >= the mismatch when initial > robot_span makes this
    # monotone. A cubic blend here can reverse the hands mid-approach.
    near = min(width, robot_span / 2, initial / 2)
    travel = min(initial - near, width + abs(initial - robot_span))
    if travel < 1e-6 or distance >= initial or distance >= near + travel:
        return None
    weight = min(1., (near + travel - distance) / travel)
    vr = [h.wrist.rotation for h in human]
    normals = [r.apply(p.normal) for r, p in zip(vr, palms)]
    current = [w.rotation.apply(p.normal) for w, p in zip(wrists, palms)]
    right, left = normals
    if distance < 1e-6:
        raise ValueError('Coincident VR wrists have no approach direction')
    direction = span / distance
    # Require mutually facing palms with overlapping approach directions.
    # Ignore back-to-back and crossed hands and incompatible clutch rotations.
    weight *= _smoothstep(min(-right @ left, right @ direction, -left @ direction,
                              current[0] @ right, current[1] @ left))
    if weight == 0:
        return None
    axis = (right - left) / norm(right - left)
    # Shortest swings align normals while retaining each calibrated twist.
    rotations = []
    for w, n, target in zip(wrists, current, normals):
        swing = Rotation.from_quat(np.r_[np.cross(n, target), 1 + n @ target])
        rotations.append(Rotation.from_rotvec(weight * swing.as_rotvec()) * w.rotation)

    centers = [w.position + w.rotation.apply(p.center) for w, p in zip(wrists, palms)]
    midpoint = (centers[0] + centers[1]) / 2
    offsets = [r.apply(p.center) for r, p in zip(rotations, palms)]
    observed = span + vr[1].apply(palms[1].center) - vr[0].apply(palms[0].center)
    delta = (1 - weight) * (centers[1] - centers[0]) + weight * observed
    targets = tuple(Pose(midpoint + sign * delta / 2 - offset, r)
                    for sign, offset, r in zip((-1, 1), offsets, rotations))
    return targets, axis


def _separate_hands(wrists, palms, axis, clearance):
    """Project filtered goals onto the minimum separation of the live hand envelopes."""
    # Use the final rotations. Filtering after this projection can let moving
    # fingers enter the gap. Only change the closing component, preserving
    # the midpoint and intentional tangential offsets (e.g. a staggered grasp).
    minimum = clearance
    for p, w, outward in zip(palms, wrists, (axis, -axis)):
        minimum += np.max(p.points @ w.rotation.inv().apply(outward))
    span = wrists[1].position - wrists[0].position
    shift = axis * max(0., minimum - span @ axis) / 2
    return (Pose(wrists[0].position - shift, wrists[0].rotation),
            Pose(wrists[1].position + shift, wrists[1].rotation))


def _object_rotation(start: tuple[Arm, Arm], current: tuple[Arm, Arm]) -> Rotation:
    """Fit one rotation to both wrist triads and the observed hand-to-hand direction."""
    # Each wrist can have a different controller-to-hand offset. It cancels
    # in its spatial rotation delta. A normalized chord ignores squeezing.
    fit = sum((b.wrist.rotation * a.wrist.rotation.inv()).as_matrix()
              for a, b in zip(start, current))
    before = start[1].wrist.position - start[0].wrist.position
    after = current[1].wrist.position - current[0].wrist.position
    length = max(norm(before), norm(after))
    if length > 1e-6:
        # Downweight the direction continuously as either hand pair collapses.
        fit += 2.0 * np.outer(after, before) / length**2
    u, singular, vt = np.linalg.svd(fit)
    if singular[1] < 1e-6:
        raise ValueError('Ambiguous grasp rotation')
    u[:, -1] *= np.linalg.det(u @ vt)
    return Rotation.from_matrix(u @ vt)


def _pole(arm: Arm):
    if arm.elbow is None or norm(arm.reach) < 1e-6:
        return None
    axis = arm.reach / norm(arm.reach)
    upper = arm.elbow - arm.shoulder
    pole = upper - axis * np.dot(axis, upper)
    radius = norm(pole)
    if radius < 1e-6:
        return None
    return axis, pole / radius, radius, radius / norm(upper)


def _transport(pole, before, after):
    # Shortest rotation between two unit vectors, undefined at antipodes.
    if np.dot(before, after) < -0.999:
        return None
    return pole - (before + after) * (np.dot(pole, after) / (1.0 + np.dot(before, after)))


def _swivel_hint(human_start: Arm, human: Arm, robot_start: Arm, robot: Arm):
    """Apply only the change in elbow swivel around the shoulder-wrist axis."""
    poles = [_pole(a) for a in (human_start, human, robot_start, robot)]
    if any(p is None for p in poles):
        return None
    h0, h, r0, r = poles
    hp = _transport(h0[1], h0[0], h[0])
    rp = _transport(r0[1], r0[0], r[0])
    if hp is None or rp is None:
        return None
    sin = np.dot(np.cross(h[0], hp), h[1])
    cos = np.dot(hp, h[1])
    target = cos * rp + sin * np.cross(r[0], rp)
    # Fade near straight arms. Only ask for the tangential component, so
    # elbow tracking never defines a wrist radius or a reach distance.
    quality = min(p[3] for p in poles)
    confidence = quality**2 / (quality**2 + 0.2**2)
    tangent = np.cross(r[0], r[1])
    return robot.elbow + confidence * r[2] * tangent * np.dot(target, tangent)


def _close(a: Pose, b: Pose, position_limit: float, rotation_limit: float) -> bool:
    return (norm(a.position - b.position) <= position_limit and
            (a.rotation * b.rotation.inv()).magnitude() <= rotation_limit)


class CaptureError(ValueError):
    """The robot has not yet reached the requested hand configuration."""


class ArmRetargeter:
    """Map one activation at a time, rejecting discontinuities before filtering."""

    def __init__(self, config: MappingConfig = MappingConfig()):
        """Start an uncalibrated session with the grasp released."""
        self.config = config
        self.locked = False
        self.palm_active = False
        self.stamp_ns = None
        self._previous = None
        self._goals = None
        self._human_anchor = None
        self._robot_anchor = None
        self._swivel_anchors = [None, None]

    def _elbow(self, side, human, robot):
        # Elbows can be untracked or straight at clutch time. Calibrate the
        # swivel independently on the first usable sample of each arm.
        if self._swivel_anchors[side] is None:
            hp, rp = _pole(human), _pole(robot)
            if hp is None or rp is None or min(hp[3], rp[3]) < 0.2:
                return None
            self._swivel_anchors[side] = (human, robot)
        h0, r0 = self._swivel_anchors[side]
        return _swivel_hint(h0, human, r0, robot)

    def _independent(self, human, robot, alpha, palms):
        goals = []
        for a, b, h, r in zip(self._human_anchor, self._robot_anchor, human, robot):
            position = r.shoulder + b.reach + self.config.translation_gain * (h.reach - a.reach)
            rotation = h.wrist.rotation * a.wrist.rotation.inv() * b.wrist.rotation
            goals.append(Pose(position, rotation))
        approach = None
        if palms is not None:
            approach = _palm_approach(self._human_anchor, self._robot_anchor, human, goals,
                                      palms, self.config.translation_gain)
        if approach is not None:
            goals, axis = approach
        filtered = tuple(_blend(last, goal, alpha) for last, goal in zip(self._goals, goals))
        if approach is not None:
            filtered = _separate_hands(filtered, palms, axis, self.config.palm_clearance)
        return filtered, approach is not None

    def _coordinated(self, human, robot, alpha):
        # Filter the common transform once. Filtering each wrist separately
        # would shorten the baseline during rotations.
        anchors = self._robot_anchor
        midpoint = (anchors[0].wrist.position + anchors[1].wrist.position) / 2
        shift = sum(
            (r.shoulder - b.shoulder) + self.config.translation_gain * (h.reach - a.reach)
            for a, b, h, r in zip(self._human_anchor, anchors, human, robot)
        ) / 2
        previous = Pose(
            (self._goals[0].position + self._goals[1].position) / 2,
            self._goals[0].rotation * anchors[0].wrist.rotation.inv(),
        )
        target = Pose(midpoint + shift, _object_rotation(self._human_anchor, human))
        motion = _blend(previous, target, alpha)
        return tuple(Pose(
            motion.position + motion.rotation.apply(a.wrist.position - midpoint),
            motion.rotation * a.wrist.rotation,
        ) for a in anchors)

    def update(self, stamp_ns: int, human: tuple[Arm, Arm], robot: tuple[Arm, Arm],
               capture: bool = False, *,
               palms: tuple[Palm, Palm] | None = None) -> tuple[Arm, Arm]:
        """Return goals for a complete frame. A timeout requires a new session."""
        cfg = self.config
        if stamp_ns <= 0 or (self.stamp_ns is not None and stamp_ns <= self.stamp_ns):
            raise ValueError('Expected a new positive sample stamp')
        for arm in (*human, *robot):
            for v in (arm.shoulder, arm.wrist.position, arm.elbow):
                if v is not None and (v.shape != (3,) or not np.isfinite(v).all()):
                    raise ValueError('Invalid arm position')

        if self.stamp_ns is not None:
            dt = (stamp_ns - self.stamp_ns) * 1e-9
            if dt > cfg.timeout:
                raise TimeoutError('Tracking lost. Toggle reactivate off then on')
            for a, b in zip(self._previous, human):
                valid = _close(a.wrist, b.wrist, cfg.max_position_step, cfg.max_rotation_step)
                travel = norm(a.reach - b.reach) * cfg.translation_gain
                if not valid or travel > cfg.max_position_step:
                    raise ValueError('VR wrist jump')

        palm_active = False
        if self.stamp_ns is None or capture != self.locked:
            if capture and self._goals is not None:
                for r, last in zip(robot, self._goals):
                    if not _close(r.wrist, last, cfg.capture_position_tolerance,
                                  cfg.capture_rotation_tolerance):
                        raise CaptureError('Wait for the wrists to settle before grasp capture')
            # Capture measured wrists. On release use the last rigid commands
            # so any squeezing while carrying cannot cause a jump.
            if self._goals is None or capture:
                goals = tuple(r.wrist for r in robot)
            else:
                goals = self._goals
            self._human_anchor = human
            self._robot_anchor = tuple(Arm(r.shoulder, g, r.elbow) for r, g in zip(robot, goals))
            self._swivel_anchors = [None, None]
            self.locked = capture
        else:
            alpha = -np.expm1(-dt / cfg.smoothing_time) if cfg.smoothing_time else 1.0
            if self.locked:
                goals = self._coordinated(human, robot, alpha)
            else:
                goals, palm_active = self._independent(human, robot, alpha, palms)
            for last, goal in zip(self._goals, goals):
                if not _close(last, goal, cfg.max_position_step, cfg.max_rotation_step):
                    raise ValueError('Robot wrist goal jump')

        self.palm_active = palm_active
        self._previous, self._goals, self.stamp_ns = human, goals, stamp_ns
        return tuple(Arm(r.shoulder, goal, self._elbow(i, h, r))
                     for i, (h, r, goal) in enumerate(zip(human, robot, goals)))
