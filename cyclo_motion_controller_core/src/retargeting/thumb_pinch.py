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

"""Thumb and pinch-partner solver for ROBOTIS hand retargeting."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from retargeting.hand_kinematics import FINGER_FLEX, finger_joints, THUMB, TIP_POINTS
from scipy.optimize import least_squares


# Distances are metres in the human wrist frame.
D_FAR = 0.05
D_NEAR = 0.02
D_TOUCH = 0.012
D_TWIST_FAR = 0.075
D_TWIST_NEAR = 0.03
PRESS = 0.015

W_ABS = 2.0
W_REL = 5.0
W_POINT = 0.1
W_POSTURE = 0.1 * np.array([0.9, 1.2])
W_TWIST = 3.0
W_CENTER = 10.0

MAX_PARTNERS = 2
CENTER_FINGERS = (1,)
FINGER_OFFSET = 0.6
SPREAD_OFFSET_PINCH = 0.1
MAX_SPREAD_OFFSET = np.deg2rad([0.0, 10.0, 10.0, 90.0, 90.0])

GRASP_GATE = None
GATE_SMOOTH = 0.1
GRASP_BIAS = np.deg2rad(8.0)
GRASP_MIN_STEP = np.deg2rad(0.5)

TEMPORAL = 0.25
LOW_PASS = 0.7

# Joint-space norm limits: rad/frame and rad/frame² at 30 Hz.
MAX_THUMB_STEP = np.deg2rad(4.0)
MAX_THUMB_STEP_FAST = np.deg2rad(12.0)
MAX_THUMB_ACCEL = np.deg2rad(0.5)
ACCEL_SCALE_POWER = 2.0
FOLLOW_GAIN = 0.7
APPROACH_REF = 0.003
APPROACH_SMOOTH = 0.8
THUMB_PACE_GAIN = 2.0


def smoothstep(u: float) -> float:
    """Return the cubic smoothstep of u clipped to [0, 1]."""
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def contact_weight(d: float) -> float:
    """Return the contact weight of a thumb-to-fingertip distance."""
    return smoothstep((D_FAR - d) / (D_FAR - D_NEAR))


def _thumb_bend(points):
    """Return the human thumb bend angles at its MCP and IP points."""
    b = np.diff(points[1:5], axis=0)
    u = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.arccos(np.clip([u[0] @ u[1], u[1] @ u[2]], -1, 1))


def _compose(q_theta, fc, x):
    """Return q_theta with the thumb and partner offsets of x applied."""
    q = q_theta.copy()
    q[THUMB] = x[:4]
    q[fc] = q_theta[fc] + x[4:]
    return q


class Partner(NamedTuple):
    """Pinch partner finger of one frame."""

    finger: int
    distance: float
    weight: float
    share: float


def pinch_partners(P: np.ndarray) -> list:
    """Return the closest finger and the second closest one in contact range."""
    dh = np.linalg.norm(P[TIP_POINTS[1:]] - P[4], axis=1)
    order = np.argsort(dh)[:MAX_PARTNERS]
    out = [(int(k) + 1, dh[k], contact_weight(dh[k])) for k in order]
    out = out[:1] + [o for o in out[1:] if o[2] > 0]
    share = np.array([si for *_, si in out]) ** 3
    share = share / share.sum() if share.sum() > 0 else np.eye(len(out))[0]
    return [Partner(f, d, si, w) for (f, d, si), w in zip(out, share)]


class ThumbFollower:
    """Move the thumb output toward the solution with a trapezoidal speed profile."""

    def __init__(self) -> None:
        """Initialize the follower at rest."""
        self.out = None
        self.vel = np.zeros(4)
        self.d_prev = None
        self.p4_prev = None
        self.approach = 0.0
        self.own_pace = 0.0

    def observe(self, distance: float, thumb_tip: np.ndarray) -> None:
        """Update the human thumb pace."""
        if self.d_prev is not None:
            own = THUMB_PACE_GAIN * float(np.linalg.norm(thumb_tip - self.p4_prev))
            pace = max(abs(distance - self.d_prev), own)
            self.approach += APPROACH_SMOOTH * (pace - self.approach)
            self.own_pace += APPROACH_SMOOTH * (own - self.own_pace)
        self.d_prev = distance
        self.p4_prev = thumb_tip.copy()

    def speed_cap(self, g: float) -> float:
        """Return the thumb speed cap for the grasp weight g."""
        cap = float(np.clip(MAX_THUMB_STEP * self.approach / APPROACH_REF,
                            MAX_THUMB_STEP, MAX_THUMB_STEP_FAST))
        if g > 0:
            cap_own = float(np.clip(MAX_THUMB_STEP * self.own_pace / APPROACH_REF,
                                    GRASP_MIN_STEP, MAX_THUMB_STEP_FAST))
            cap = (1 - g) * cap + g * cap_own
        return cap

    def step(self, target: np.ndarray, g: float) -> np.ndarray:
        """Advance the thumb output one frame toward the target."""
        if self.out is None:
            self.out = target.copy()
        err = target - self.out
        dist = np.linalg.norm(err)
        cap = self.speed_cap(g)
        acc = MAX_THUMB_ACCEL * (max(cap, float(np.linalg.norm(self.vel))) / MAX_THUMB_STEP
                                 ) ** ACCEL_SCALE_POWER
        speed = min(cap, FOLLOW_GAIN * dist, np.sqrt(2 * acc * dist))
        v_goal = err / dist * speed if dist > 1e-9 else np.zeros(4)
        dv = v_goal - self.vel
        n_dv = np.linalg.norm(dv)
        if n_dv > acc:
            dv *= acc / n_dv
        self.vel = self.vel + dv
        step_to = self.out + self.vel
        if dist > 1e-9 and (target - step_to) @ err < 0:
            step_to, self.vel = target.copy(), np.zeros(4)
        self.out = step_to
        return self.out


class _PinchCost:
    """Residuals and Jacobian of the per-frame thumb problem."""

    def __init__(self, kin, q_theta, partners, fc, x0, targets, s, contact, twist, posture):
        """Precompute the weights and the constant Jacobian rows."""
        self.kin, self.q_theta, self.fc, self.x0 = kin, q_theta, fc, x0
        self.cols = np.concatenate([THUMB, fc])
        n = len(self.cols)
        self.thumb_target, self.ip_target, self.mcp_target = targets
        self.contact = contact
        self.twist_sign, self.twist_target, self.w_twist = twist
        self.posture = posture
        self.w_abs, self.w_pt = W_ABS * (1 - s), W_POINT * (1 - 0.8 * s)
        freed = SPREAD_OFFSET_PINCH - FINGER_OFFSET
        self.w_off = np.concatenate([[FINGER_OFFSET + freed * p.weight,
                                      FINGER_OFFSET, FINGER_OFFSET, FINGER_OFFSET]
                                     for p in partners])
        self.J_const = np.zeros((2 + 2 * n - 4, n))
        self.J_const[[0, 1], [2, 3]] = W_POSTURE
        self.J_const[2:n - 2, 4:] = np.diag(self.w_off)
        self.J_const[n - 2:, :] = TEMPORAL * np.eye(n)
        self._key, self._value = None, None

    def residuals(self, x):
        """Return the residuals at x."""
        return self(x)[0]

    def jacobian(self, x):
        """Return the Jacobian at x."""
        return self(x)[1]

    def __call__(self, x):
        """Return the residuals and Jacobian at x, evaluated once per x."""
        if self._key != x.tobytes():
            self._key, self._value = x.tobytes(), self._evaluate(x)
        return self._value

    def _evaluate(self, x):
        kin, cols, n = self.kin, self.cols, len(self.cols)
        kin.fk(_compose(self.q_theta, self.fc, x))
        pt, Jt = kin.pad(0, cols)
        pip, Jip = kin.point(kin.thumb_ip, cols)
        pmcp, Jmcp = kin.point(kin.thumb_mcp, cols)
        at, Jat = kin.flex_axis(0, cols)

        r = [self.w_abs * (pt - self.thumb_target)]
        J = [self.w_abs * Jt]
        af_sum, Jaf_sum = np.zeros(3), np.zeros((3, n))
        for f, w_rel, follow, human_gap, w, w_center in self.contact:
            pf, Jf = kin.pad(f, cols)
            nf, Jnf = kin.pad_normal(f, cols)
            af, Jaf = kin.flex_axis(f, cols)
            gap = follow * human_gap + (1 - follow) * (-PRESS * nf)
            r.append(w_rel * (pt - pf - gap))
            J.append(w_rel * (Jt - Jf + (1 - follow) * PRESS * Jnf))
            v, Jv = pt - pf, Jt - Jf
            r.append(w_center * np.array([af @ v, at @ v]))
            J.append(w_center * np.vstack([af @ Jv + v @ Jaf, at @ Jv + v @ Jat]))
            af_sum, Jaf_sum = af_sum + w * af, Jaf_sum + w * Jaf
        r += [self.w_pt * (pip - self.ip_target), self.w_pt * (pmcp - self.mcp_target),
              W_POSTURE * (x[2:4] - self.posture), self.w_off * x[4:], TEMPORAL * (x - self.x0),
              [self.w_twist * (self.twist_sign * at @ af_sum - self.twist_target)]]
        J += [self.w_pt * Jip, self.w_pt * Jmcp, self.J_const,
              self.w_twist * self.twist_sign * (af_sum @ Jat + at @ Jaf_sum)[None]]
        return np.concatenate(r), np.vstack(J)


class ThumbPinch:
    """Solve the thumb and its pinch partners for each frame."""

    def __init__(self, kin, open_points: np.ndarray, scale: np.ndarray) -> None:
        """Initialize the solver from the open-hand points and finger scaling."""
        self.kin, self.scale = kin, scale
        self.open_bend = _thumb_bend(open_points)
        self.thumb = kin.limits[THUMB].mean(1)
        self.offset = np.zeros(20)
        self.offset_out = np.zeros(20)
        self.follower = ThumbFollower()
        self.weight = 0.0
        self.twist_ref = None
        self.grasp = 0.0

    @property
    def thumb_out(self):
        """Return the thumb output of the follower."""
        return self.follower.out

    @thumb_out.setter
    def thumb_out(self, value):
        self.follower.out = value

    @property
    def thumb_vel(self):
        """Return the thumb velocity of the follower."""
        return self.follower.vel

    @thumb_vel.setter
    def thumb_vel(self, value):
        self.follower.vel = value

    def partners(self, P: np.ndarray) -> list:
        """Return the pinch partners of this frame."""
        return pinch_partners(P)

    def solve(self, q_theta: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Return the joint command for a theta-copy pose and hand points."""
        partners = self.partners(P)
        self.follower.observe(partners[0].distance, P[4])
        s = self.weight = max(p.weight for p in partners)
        fc = np.concatenate([finger_joints(p.finger) for p in partners])
        g = self._grasp_weight(q_theta)

        lo, hi = self._bounds(q_theta, partners, fc, g)
        x0 = np.clip(np.concatenate([self.thumb, self.offset[fc]]), lo + 1e-9, hi - 1e-9)
        sc = self.scale
        cost = _PinchCost(
            self.kin, q_theta, partners, fc, x0,
            targets=(P[4] * sc[0], P[3] * sc[0], P[2] * sc[0]),
            s=s, contact=self._contact_terms(P, partners, g),
            twist=self._twist_term(q_theta, partners, fc, x0, g),
            posture=-np.maximum(_thumb_bend(P) - self.open_bend, 0))
        x = least_squares(cost.residuals, x0, jac=cost.jacobian, bounds=(lo, hi), method='trf',
                          xtol=1e-8, ftol=1e-10, max_nfev=60).x

        offset = np.zeros(20)
        offset[fc] = x[4:]
        thumb_out = self.follower.step(x[:4], g)
        self.offset_out = self.offset_out + LOW_PASS * (offset - self.offset_out)
        self.thumb, self.offset = x[:4], offset
        return self._output(q_theta, thumb_out, g)

    def _grasp_weight(self, q_theta):
        """Update and return the grasp weight."""
        if GRASP_GATE is None:
            self.grasp = 0.0
            return self.grasp
        flex = np.mean([q_theta[finger_joints(f)[1:]].sum() for f in (2, 3, 4)])
        on, full = np.deg2rad(GRASP_GATE)
        self.grasp += GATE_SMOOTH * (smoothstep((flex - on) / (full - on)) - self.grasp)
        return self.grasp

    def _contact_terms(self, P, partners, g):
        """Return the contact and centring terms of each partner."""
        tripod = min(p.weight for p in partners) if len(partners) > 1 else 0.0
        pinch_only = 1.0 - g
        terms = []
        for f, d, si, w in partners:
            follow = smoothstep((d - D_TOUCH) / (D_FAR - D_TOUCH))
            human_gap = (P[4] - P[TIP_POINTS[f]]) * self.scale[f]
            w_center = W_CENTER * si * (1.0 if f in CENTER_FINGERS else tripod) * pinch_only
            terms.append((f, W_REL * si, follow, human_gap, w, w_center))
        return terms

    def _bounds(self, q_theta, partners, fc, g):
        """Return the lower and upper bounds of the solver variables."""
        L = self.kin.limits
        lo, hi = np.concatenate([L[THUMB], L[fc] - q_theta[fc, None]]).T
        sp = 4 + 4 * np.arange(len(partners))
        bound = MAX_SPREAD_OFFSET[[p.finger for p in partners]]
        lo[sp] = np.maximum(lo[sp], -bound)
        hi[sp] = np.maximum(np.minimum(hi[sp], bound), lo[sp] + 1e-6)
        if g > 0:
            pinch_only = 1.0 - g
            lo[4:] = lo[4:] * pinch_only
            hi[4:] = np.maximum(hi[4:] * pinch_only, lo[4:] + 1e-6)
        return lo, hi

    def _twist_term(self, q_theta, partners, fc, x0, g):
        """Return the sign, target and weight of the bending-axis alignment term."""
        u = float(np.clip((D_TWIST_FAR - partners[0].distance) / (D_TWIST_FAR - D_TWIST_NEAR),
                          0, 1))
        if u <= 0:
            self.twist_ref = None
        elif self.twist_ref is None or self.twist_ref[0] != partners[0].finger:
            kin = self.kin
            kin.fk(_compose(q_theta, fc, x0))
            c0 = kin.flex_axis(0) @ sum(p.share * kin.flex_axis(p.finger) for p in partners)
            self.twist_ref = (partners[0].finger, 1.0 if c0 >= 0 else -1.0,
                              np.arccos(min(abs(c0), 1.0)))
        sign, target = 1.0, 0.0
        if self.twist_ref is not None:
            sign, target = self.twist_ref[1], np.cos(self.twist_ref[2] * (1 - u))
        return sign, target, W_TWIST * (u > 0) * (1.0 - g)

    def _output(self, q_theta, thumb_out, g):
        """Return the joint command with the thumb output and partner offsets."""
        L = self.kin.limits
        q = q_theta.copy()
        q[THUMB] = np.clip(thumb_out, *L[THUMB].T)
        q[4:] = np.clip(q_theta[4:] + self.offset_out[4:], *L[4:].T)
        if g > 0:
            pinky, ring = finger_joints(4)[2:], finger_joints(3)[2:]
            q[pinky] = np.maximum(q[pinky], g * q[ring])
            q[FINGER_FLEX] = np.clip(q[FINGER_FLEX] + g * GRASP_BIAS, *L[FINGER_FLEX].T)
        return q


__all__ = ['Partner', 'ThumbFollower', 'ThumbPinch', 'contact_weight', 'pinch_partners']
