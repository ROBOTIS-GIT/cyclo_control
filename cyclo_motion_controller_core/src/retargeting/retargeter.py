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
from retargeting import thumb_pinch
from retargeting.finger_theta import FingerTheta
from retargeting.hand_kinematics import finger_joints, HandKinematics, MIRROR, TIP_POINTS
from retargeting.thumb_pinch import ThumbPinch


WARMUP = 60
OPEN_HAND_BEND = np.deg2rad(45.0)
THUMB_SPEED_CAPS = ('MAX_THUMB_STEP', 'MAX_THUMB_STEP_FAST', 'GRASP_MIN_STEP')
THUMB_SPEED_BASE = {n: getattr(thumb_pinch, n)
                    for n in THUMB_SPEED_CAPS + ('MAX_THUMB_ACCEL',)}


def set_pinch_window(near: float, far: float) -> None:
    """Set the thumb-to-fingertip distance range of the pinch contact."""
    if not (np.isfinite([near, far]).all() and 0 < near < far and far > thumb_pinch.D_TOUCH):
        raise ValueError(f'need 0 < near < far and far > {thumb_pinch.D_TOUCH}, '
                         f'got near={near}, far={far}')
    thumb_pinch.D_NEAR, thumb_pinch.D_FAR = float(near), float(far)


def set_twist_window(near: float, far: float) -> None:
    """Set the thumb-to-fingertip distance range of the thumb turn-in."""
    if not (np.isfinite([near, far]).all() and 0 < near < far):
        raise ValueError(f'need 0 < near < far, got near={near}, far={far}')
    thumb_pinch.D_TWIST_NEAR, thumb_pinch.D_TWIST_FAR = float(near), float(far)


def set_spread_limit(limit: Sequence[float]) -> None:
    """Set the pinch spread offset bound of index, middle, ring and pinky."""
    limit = np.asarray(limit, dtype=float)
    if limit.shape != (4,) or not np.isfinite(limit).all() or (limit < 0).any():
        raise ValueError(f'need 4 spread limits >= 0 (index..pinky), got {limit}')
    thumb_pinch.MAX_SPREAD_OFFSET = np.concatenate([[0.0], limit])


def set_grasp_gate(on_deg: Optional[float] = None, full_deg: Optional[float] = None,
                   bias_deg: float = 8.0) -> None:
    """Enable grasp mode between two finger flexion angles, or disable it."""
    if on_deg is None and full_deg is None:
        thumb_pinch.GRASP_GATE = None
        return
    if not (np.isfinite([on_deg, full_deg, bias_deg]).all() and 0 <= on_deg < full_deg
            and 0 <= bias_deg <= 20):
        raise ValueError(f'need 0 <= on < full (deg) and 0 <= bias <= 20 deg, '
                         f'got on={on_deg}, full={full_deg}, bias={bias_deg}')
    thumb_pinch.GRASP_GATE = (float(on_deg), float(full_deg))
    thumb_pinch.GRASP_BIAS = np.deg2rad(float(bias_deg))


def set_thumb_speed(scale: float = 1.0) -> None:
    """Scale the speed of the thumb output follower."""
    scale = float(scale)
    if not (np.isfinite(scale) and 0.25 <= scale <= 4.0):
        raise ValueError(f'need 0.25 <= thumb speed scale <= 4, got {scale}')
    for n in THUMB_SPEED_CAPS:
        setattr(thumb_pinch, n, THUMB_SPEED_BASE[n] * scale)
    thumb_pinch.MAX_THUMB_ACCEL = THUMB_SPEED_BASE['MAX_THUMB_ACCEL'] * scale ** 2


class FingerTuning:
    """Flexion gains and speed-adaptive smoothing of the copied fingers."""

    D_CUTOFF = 1.0

    def __init__(self, gain: Sequence[float] = (1.0, 1.0, 1.0), smooth_hz: float = 0.0,
                 beta: float = 5.0, rate: float = 30.0) -> None:
        """Initialize the gains and the One-Euro filter."""
        self.gain = np.asarray(gain, dtype=float)
        if self.gain.shape != (3,) or not np.isfinite(self.gain).all() or (self.gain < 0).any():
            raise ValueError(f'finger gain must be 3 values >= 0 (mcp, pip, dip), got {gain}')
        if not (np.isfinite([smooth_hz, beta, rate]).all() and smooth_hz >= 0 and beta >= 0
                and rate > 0):
            raise ValueError('need smooth_hz >= 0, beta >= 0, rate > 0')
        self.smooth_hz, self.beta, self.dt = float(smooth_hz), float(beta), 1.0 / float(rate)
        self.reset()

    def reset(self) -> None:
        """Reset the filter state."""
        self.q = self.dq = None

    def apply(self, q: np.ndarray, limits: np.ndarray) -> np.ndarray:
        """Return a tuned copy of the joint angles."""
        if self.smooth_hz == 0 and (self.gain == 1).all():
            return q
        q = q.copy()
        fingers = q[4:].reshape(4, 4)
        fingers[:, 1:] *= self.gain
        q[4:] = np.clip(q[4:], *limits[4:].T)
        if self.smooth_hz > 0:
            if self.q is None:
                self.q, self.dq = q[4:].copy(), np.zeros(16)
            self.dq += self._alpha(self.D_CUTOFF) * ((q[4:] - self.q) / self.dt - self.dq)
            cutoff = self.smooth_hz + self.beta * np.abs(self.dq)
            self.q = self.q + self._alpha(cutoff) * (q[4:] - self.q)
            q[4:] = self.q
        return q

    def _alpha(self, cutoff):
        w = 2 * np.pi * cutoff * self.dt
        return w / (1 + w)


class HandRetargeter:
    """Retarget 21 human hand points to the ROBOTIS hand."""

    def __init__(self, description: str, side: str = 'right',
                 finger_tuning: Optional[FingerTuning] = None) -> None:
        """Initialize the retargeter from the left-hand description for either side."""
        if side not in ('left', 'right'):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.side = side
        self.tuning = finger_tuning if finger_tuning is not None else FingerTuning()
        if not np.isclose(self.tuning.dt, 1.0 / 30.0, rtol=0, atol=1e-12):
            raise ValueError('The thumb follower requires a fixed 30 Hz rate')
        self.kin = HandKinematics(description)
        self.robot_lengths = self.kin.finger_lengths()
        self.reset()

    @property
    def calibrated(self) -> bool:
        """Return whether an open-hand reference is set."""
        return self.thumb is not None

    @property
    def contact_weight(self) -> float:
        """Return the pinch contact weight of the last frame."""
        return self.thumb.weight

    @property
    def grasp_weight(self) -> float:
        """Return the grasp-mode weight of the last frame."""
        return self.thumb.grasp if self.thumb is not None else 0.0

    @property
    def hand_open(self) -> bool:
        """Return whether every human finger of the last frame is open."""
        bend = np.abs(self.last_theta[4:].reshape(4, 4)[:, 1:]).sum(axis=1)
        return bool(np.all(bend < OPEN_HAND_BEND))

    def hold_thumb(self, q: np.ndarray, mask: np.ndarray) -> None:
        """Restart the thumb output at rest at q for the masked joints."""
        tp = self.thumb
        sign = self.kin.mirror_sign[:4] if self.side == 'right' else 1.0
        tp.thumb_out = np.where(mask, np.asarray(q)[:4] * sign, tp.thumb_out)
        tp.thumb_vel = np.where(mask, 0.0, tp.thumb_vel)

    def reset(self) -> None:
        """Drop the calibration."""
        self.fingers = self.thumb = self.scale = self.last_theta = None
        self.tuning.reset()

    def calibrate(self, open_hand_points: np.ndarray) -> None:
        """Calibrate the finger scaling and reference on an open hand."""
        P = self._to_left(open_hand_points)
        self.scale = self.robot_lengths / (np.linalg.norm(P[TIP_POINTS] - P[0], axis=1) + 1e-6)
        self.fingers = FingerTheta(P)
        self.tuning.reset()
        self.thumb = ThumbPinch(self.kin, P, self.scale)
        for _ in range(WARMUP):
            self.retarget(open_hand_points)

    def retarget(self, points: np.ndarray) -> np.ndarray:
        """Convert 21 hand points into joint1..20 angles of this side."""
        P = self._to_left(points)
        self.last_theta = self._theta_copy(P)
        q = self.thumb.solve(self.tuning.apply(self.last_theta, self.kin.limits), P)
        return q * self.kin.mirror_sign if self.side == 'right' else q

    def theta_copy(self, points: np.ndarray) -> np.ndarray:
        """Return the copied finger angles of 21 hand points in the left-hand convention."""
        return self._theta_copy(self._to_left(points))

    def _theta_copy(self, P):
        """Return the copied index to pinky angles of left-hand points."""
        ang, L = self.fingers.angles(P), self.kin.limits
        q = np.zeros(20)
        for f in range(1, 5):
            spread, flex = ang[f]
            ids = finger_joints(f)
            q[ids] = np.clip([0.0 if f == 2 else spread - ang[2][0], *flex], *L[ids].T)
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


__all__ = [
    'FingerTuning',
    'HandRetargeter',
    'set_grasp_gate',
    'set_pinch_window',
    'set_spread_limit',
    'set_thumb_speed',
    'set_twist_window',
]
