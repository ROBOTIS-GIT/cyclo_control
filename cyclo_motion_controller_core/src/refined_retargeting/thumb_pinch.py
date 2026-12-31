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

from dataclasses import dataclass, replace
from typing import NamedTuple, Optional, Tuple

import numpy as np
from refined_retargeting.hand_kinematics import FINGER_FLEX, finger_joints, THUMB, TIP_POINTS
from scipy.optimize import least_squares


@dataclass(frozen=True)
class PinchConfig:
    """Thumb pinch and grasp tuning; w_* are relative to the thumb-tip term."""

    pinch_near: float = 0.118   # thumb-finger distance where the pinch is full
    pinch_far: float = 0.295    # thumb-finger distance where the pinch starts
    twist_lead: float = 1.5     # the thumb turns to face the partner from this times the distances
    press: float = 0.015        # how far into the partner pad the thumb aims once closed
    w_contact: float = 2.5      # pull the thumb pad onto the partner pad
    w_posture: Tuple[float, float] = (0.044, 0.061)  # bend the thumb tip joints like the human
    w_twist: float = 1.5        # turn the thumb to face the partner
    w_center: float = 5.0       # keep the pads face to face, not side by side
    w_offset: float = 0.3       # keep partner finger corrections small
    w_temporal: float = 0.125   # stay close to the last frame's solution
    thumb_smoothing: float = 0.7  # 1 is no smoothing; smaller is smoother but slower
    grasp: Optional[Tuple[float, float]] = None  # grasp mode start and full flexion; None is off
    grasp_bias: float = float(np.deg2rad(8.0))   # extra flexion of every finger at full grasp
    grasp_smoothing: float = 0.1  # per-frame step of the grasp weight toward its target

    def __post_init__(self) -> None:
        """Check the ranges."""
        if not 0 < self.pinch_near < self.pinch_far:
            raise ValueError('need 0 < pinch_near < pinch_far')
        if not self.twist_lead >= 1 or not 0 < self.grasp_smoothing <= 1:
            raise ValueError('need twist_lead >= 1 and 0 < grasp_smoothing <= 1')
        weights = [self.press, self.w_contact, *self.w_posture, self.w_twist,
                   self.w_center, self.w_offset, self.w_temporal]
        if len(self.w_posture) != 2 or not np.all(np.isfinite(weights)) or min(weights) < 0:
            raise ValueError('press and weights must be finite and >= 0 (w_posture: 2 values)')
        if not 0 < self.thumb_smoothing <= 1:
            raise ValueError('need 0 < thumb_smoothing <= 1')
        if self.grasp is not None and not (len(self.grasp) == 2
                                           and 0 <= self.grasp[0] < self.grasp[1]):
            raise ValueError('grasp must be None or (on, full) with 0 <= on < full')
        if not 0 <= self.grasp_bias <= np.deg2rad(20.0):
            raise ValueError('need 0 <= grasp_bias <= 20 deg')


def smoothstep(u: float) -> float:
    """Return the cubic smoothstep of u clipped to [0, 1]."""
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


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


def hand_length(P: np.ndarray) -> float:
    """Return the wrist to middle fingertip length along the bones, the same in every pose."""
    return float(np.linalg.norm(np.diff(P[[0, 9, 10, 11, 12]], axis=0), axis=1).sum())


def pinch_partners(P: np.ndarray, cfg: PinchConfig, hand: float) -> list:
    """Return the closest finger and, while in pinch range, the second closest one."""
    dh = np.linalg.norm(P[TIP_POINTS[1:]] - P[4], axis=1) / hand
    order = np.argsort(dh)[:2]
    w = [smoothstep((cfg.pinch_far - dh[k]) / (cfg.pinch_far - cfg.pinch_near)) for k in order]
    out = [(int(k) + 1, dh[k], wk) for k, wk in zip(order, w)]
    out = out[:1] + [o for o in out[1:] if o[2] > 0]
    share = np.array([si for *_, si in out]) ** 3
    share = share / share.sum() if share.sum() > 0 else np.eye(len(out))[0]
    return [Partner(f, d, si, w) for (f, d, si), w in zip(out, share)]


class _PinchCost:
    """Residuals and Jacobian of the per-frame thumb problem."""

    def __init__(self, kin, cfg, q_theta, fc, x0, target, contact, twist, posture, g):
        """Precompute the weights and the constant Jacobian rows."""
        self.kin, self.cfg, self.q_theta, self.fc, self.x0 = kin, cfg, q_theta, fc, x0
        self.cols = np.concatenate([THUMB, fc])
        n = len(self.cols)
        self.target, self.contact, self.posture = target, contact, posture
        self.twist_sign, self.twist_target, self.w_twist = twist
        self.w_posture = np.asarray(cfg.w_posture)
        self.J_const = np.zeros((2 + 2 * n - 4, n))
        self.J_const[[0, 1], [2, 3]] = self.w_posture
        self.J_const[2:n - 2, 4:] = cfg.w_offset * np.eye(n - 4)
        self.w_temporal = cfg.w_temporal * (1 + g)   # stiffer while gripping
        self.J_const[n - 2:, :] = self.w_temporal * np.eye(n)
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
        kin, cfg, cols, n = self.kin, self.cfg, self.cols, len(self.cols)
        kin.fk(_compose(self.q_theta, self.fc, x))
        # Calibration and landmark 4 refer to the end frame. Only contact
        # and centring compare points on the two pad surfaces.
        tip, Jtip = kin.tip(0, cols)
        pt, Jt = kin.pad(0, cols)
        at, Jat = kin.flex_axis(0, cols)

        r = [tip - self.target]
        J = [Jtip]
        af_sum, Jaf_sum = np.zeros(3), np.zeros((3, n))
        for f, w_rel, follow, human_gap, share, w_center in self.contact:
            pf, Jf = kin.pad(f, cols)
            nf, Jnf = kin.pad_normal(f, cols)
            af, Jaf = kin.flex_axis(f, cols)
            gap = follow * human_gap + (1 - follow) * (-cfg.press * nf)
            r.append(w_rel * (pt - pf - gap))
            J.append(w_rel * (Jt - Jf + (1 - follow) * cfg.press * Jnf))
            v, Jv = pt - pf, Jt - Jf
            r.append(w_center * np.array([af @ v, at @ v]))
            J.append(w_center * np.vstack([af @ Jv + v @ Jaf, at @ Jv + v @ Jat]))
            af_sum, Jaf_sum = af_sum + share * af, Jaf_sum + share * Jaf
        r += [self.w_posture * (x[2:4] - self.posture), cfg.w_offset * x[4:],
              self.w_temporal * (x - self.x0),
              [self.w_twist * (self.twist_sign * at @ af_sum - self.twist_target)]]
        J += [self.J_const, self.w_twist * self.twist_sign * (af_sum @ Jat + at @ Jaf_sum)[None]]
        return np.concatenate(r), np.vstack(J)


class ThumbPinch:
    """Solve the thumb and its pinch partners for each frame."""

    def __init__(self, kin, open_points: np.ndarray, scale: np.ndarray,
                 config: PinchConfig = PinchConfig()) -> None:
        """Initialize the solver from the open-hand points and finger scaling."""
        self.kin, self.scale, self.cfg = kin, scale, config
        self.open_bend = _thumb_bend(open_points)
        self.hand = hand_length(open_points)
        self.thumb_len = float(np.linalg.norm(np.diff(open_points[1:5], axis=0), axis=1).sum())
        self.thumb = kin.limits[THUMB].mean(1)
        self.thumb_out = None
        self.offset = np.zeros(20)
        self.grasp = 0.0
        self.twist_ref = None
        self.tip_prev = None
        self.reach = None

    def solve(self, q_theta: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Return the joint command for a theta-copy pose and hand points."""
        partners = pinch_partners(P, self.cfg, self.hand)
        fc = np.concatenate([finger_joints(p.finger)[1:] for p in partners])
        g = self._grasp_weight(q_theta)
        face = 1 - (1 - sum(p.share for p in partners if p.finger < 3)) * partners[0].weight

        lo, hi = self._bounds(q_theta, fc, g)
        # Moving the whole hand must not unlock thumb motion in grasp mode.
        tip = P[4] - P[0]
        target = tip * self.scale[0]
        posture = -np.maximum(_thumb_bend(P) - self.open_bend, 0)

        def start(thumb, offset):
            return np.clip(np.concatenate([thumb, offset[fc]]), lo + 1e-9, hi - 1e-9)

        def fit(x0, k, stay):
            """Solve from x0 with the pad-to-pad terms scaled by k, staying near x0 if stay."""
            cfg = replace(self.cfg, w_offset=self.cfg.w_offset * k, press=self.cfg.press * k,
                          w_temporal=self.cfg.w_temporal * stay)
            cost = _PinchCost(self.kin, cfg, q_theta, fc, x0, target=target,
                              contact=self._contact_terms(P, partners, g, k),
                              twist=twist[:2] + (twist[2] * k,), posture=posture, g=g)
            x = least_squares(cost.residuals, x0, jac=cost.jacobian, bounds=(lo, hi),
                              method='trf', xtol=1e-8, ftol=1e-10, max_nfev=60).x
            offset = np.zeros(20)
            offset[fc] = x[4:]
            return x, offset

        x0 = start(self.thumb, self.offset)
        twist = self._twist_term(q_theta, partners, fc, x0, g)
        x, self.offset = fit(x0, 1.0, True)
        self.thumb, out_offset = x[:4], self.offset
        if face < 1:
            x, out_offset = fit(x if self.reach is None else start(*self.reach), face, False)
            self.reach = (x[:4], out_offset)
        else:
            self.reach = None
        a = self.cfg.thumb_smoothing
        prev = x[:4] if self.thumb_out is None else self.thumb_out
        step = a * (x[:4] - prev)
        if g > 0 and self.tip_prev is not None:
            turn = np.linalg.norm(tip - self.tip_prev) / self.thumb_len / g
            n = np.linalg.norm(step)
            if n > turn:
                step *= turn / n
                if self.reach is None:
                    self.thumb = prev + step
        self.tip_prev = tip
        self.thumb_out = prev + step
        L = self.kin.limits
        q = q_theta.copy()
        q[THUMB] = np.clip(self.thumb_out, *L[THUMB].T)
        q[4:] = np.clip(q_theta[4:] + out_offset[4:], *L[4:].T)
        if g > 0:
            pinky, ring = finger_joints(4)[2:], finger_joints(3)[2:]
            q[pinky] = np.maximum(q[pinky], g * q[ring])
            q[FINGER_FLEX] = np.clip(q[FINGER_FLEX] + g * self.cfg.grasp_bias, *L[FINGER_FLEX].T)
        return q

    def _grasp_weight(self, q_theta):
        """Update and return the grasp weight, 0 when grasp mode is off."""
        if self.cfg.grasp is None:
            return 0.0
        flex = np.mean([q_theta[finger_joints(f)[1:]].sum() for f in (2, 3, 4)])
        on, full = self.cfg.grasp
        target = smoothstep((flex - on) / (full - on))
        self.grasp += self.cfg.grasp_smoothing * (target - self.grasp)
        return self.grasp

    def _contact_terms(self, P, partners, g, face):
        """Return the contact and centring terms of each partner, the second one scaled by face."""
        cfg = self.cfg
        terms = []
        for i, (f, d, si, share) in enumerate(partners):
            follow = smoothstep(d / cfg.pinch_far)
            human_gap = (P[4] - P[TIP_POINTS[f]]) * self.scale[f]
            k = face if i else 1
            terms.append((f, cfg.w_contact * si * ((1 - g) * k if i else 1), follow, human_gap,
                          share, cfg.w_center * si * (1 - g) * k))
        return terms

    def _bounds(self, q_theta, fc, g):
        """Return the lower and upper bounds of the thumb angles and partner flexion offsets."""
        L = self.kin.limits
        lo, hi = np.concatenate([L[THUMB], (L[fc] - q_theta[fc, None]) * (1 - g)]).T
        hi = np.maximum(hi, lo + 1e-6)
        return lo, hi

    def _twist_term(self, q_theta, partners, fc, x0, g):
        """Return the sign, target and weight of the bending-axis alignment term."""
        cfg = self.cfg
        u = float(np.clip((cfg.pinch_far - partners[0].distance / cfg.twist_lead)
                          / (cfg.pinch_far - cfg.pinch_near), 0, 1))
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
        return sign, target, cfg.w_twist * (u > 0) * (1 - g)


__all__ = ['PinchConfig', 'ThumbPinch']
