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
# This file is derived from `dex_retargeting/optimizer.py` in the
# dexsuite/dex-retargeting project:
# https://github.com/dexsuite/dex-retargeting
#
# Original work Copyright (c) 2023 Yuzhe Qin, licensed under the MIT License.
# Modifications in this file are Copyright 2026 ROBOTIS CO., LTD.
#
# Author: Hyunwoo Nam

"""DexPilot-based optimizer used for hand retargeting."""

from typing import Callable, List, Optional, Tuple

import nlopt
import numpy as np

from retargeting.robot_wrapper import RobotWrapper


class DexPilotOptimizer:
    """Optimize robot hand joint targets using the DexPilot formulation."""

    retargeting_type = 'DEXPILOT'

    def __init__(
        self,
        robot: RobotWrapper,
        target_joint_names: List[str],
        finger_tip_link_names: List[str],
        wrist_link_name: str,
        hand_side: str,
        finger_scaling: List[float],
        huber_delta: float = 0.03,
        norm_delta: Optional[float] = None,
        project_dist: float = 0.02,
        escape_dist: float = 0.03,
        max_iter: int = 100,
        eta1: float = 1e-4,
        eta2: float = 3e-2,
        orientation_weight: Optional[float] = None,
        pad_offsets: Optional[np.ndarray] = None,
    ) -> None:
        """Use the robot's distal lengths for angular costs unless given scalar weights."""
        self.robot = robot
        self.num_fingers = 5
        self.pad_offsets = None
        if pad_offsets is not None:
            offsets = np.asarray(pad_offsets, dtype=float)
            if offsets.shape != (self.num_fingers, 3) or not np.isfinite(offsets).all():
                raise ValueError('pad_offsets must be finite (5, 3) fingertip offsets')
            self.pad_offsets = offsets
        self.finger_scaling = np.asarray(finger_scaling, dtype=float)

        joint_names = robot.dof_joint_names
        idx_pin2target = []
        for target_joint_name in target_joint_names:
            if target_joint_name not in joint_names:
                raise ValueError(
                    (
                        f'Joint {target_joint_name} does not appear in the '
                        'robot XML.'
                    )
                )
            idx_pin2target.append(joint_names.index(target_joint_name))
        self.target_joint_names = target_joint_names
        self.idx_pin2target = np.array(idx_pin2target)

        origin_link_index, task_link_index = self.generate_link_indices(
            self.num_fingers
        )
        self.origin_finger_indices = np.array(origin_link_index, dtype=int)
        self.task_finger_indices = np.array(task_link_index, dtype=int)

        self.target_link_human_indices = (
            np.stack([origin_link_index, task_link_index], axis=0) * 4
        ).astype(int)

        link_names = [wrist_link_name] + finger_tip_link_names
        target_origin_link_names = [link_names[i] for i in origin_link_index]
        target_task_link_names = [link_names[i] for i in task_link_index]
        self.origin_link_names = target_origin_link_names
        self.task_link_names = target_task_link_names

        self.huber_delta = float(huber_delta)
        if not np.isfinite(self.huber_delta) or self.huber_delta <= 0:
            raise ValueError('huber_delta must be positive and finite')
        self.project_dist = project_dist
        self.escape_dist = escape_dist
        self.eta1 = eta1
        self.eta2 = eta2

        self.opt = nlopt.opt(nlopt.LD_SLSQP, len(idx_pin2target))
        # The objective is in square metres. Resolve small fingertip corrections.
        self.opt.set_ftol_abs(1e-10)
        self.opt.set_maxeval(max_iter)
        self.opt_dof = len(idx_pin2target)

        if hand_side == 'right':
            self.proximal_link_names = [
                'finger_r_link4',
                'finger_r_link8',
                'finger_r_link12',
                'finger_r_link16',
                'finger_r_link20',
            ]
        elif hand_side == 'left':
            self.proximal_link_names = [
                'finger_l_link4',
                'finger_l_link8',
                'finger_l_link12',
                'finger_l_link16',
                'finger_l_link20',
            ]
        else:
            raise ValueError(f'Unsupported hand side: {hand_side}')

        self.computed_link_names = link_names + self.proximal_link_names

        self.proximal_indices = np.array(
            [
                self.computed_link_names.index(name)
                for name in self.proximal_link_names
            ]
        )
        self.tip_indices = np.array(
            [
                self.computed_link_names.index(name)
                for name in finger_tip_link_names
            ]
        )
        self.origin_link_indices = np.array(
            [
                self.computed_link_names.index(name)
                for name in target_origin_link_names
            ],
            dtype=int,
        )
        self.task_link_indices = np.array(
            [
                self.computed_link_names.index(name)
                for name in target_task_link_names
            ],
            dtype=int,
        )
        self.computed_link_indices = [
            self.robot.get_link_index(name)
            for name in self.computed_link_names
        ]
        direction, motion, self._pinch_dofs = self._finger_geometry()
        self.orientation_weight = direction if orientation_weight is None else orientation_weight
        self.norm_delta = motion if norm_delta is None else norm_delta
        self._tracking_qpos = None

        (
            self.projected,
            self.s2_project_index_origin,
            self.s2_project_index_task,
            self.projected_dist,
        ) = self.set_dexpilot_cache(self.num_fingers, eta1, eta2)

        self.vector_scaling = self.build_vector_scaling()

    def _finger_geometry(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Derive angular costs and pinch degrees of freedom from the hand model."""
        q = self.robot.q0
        self.robot.compute_forward_kinematics(q)
        positions = np.array([
            self.robot.get_link_pose(link)[:3, 3] for link in self.computed_link_indices
        ])
        distal = positions[self.tip_indices] - positions[self.proximal_indices]
        lengths_sq = (distal ** 2).sum(axis=1)
        if not np.all(np.isfinite(lengths_sq) & (lengths_sq > 0)):
            raise ValueError('Each fingertip must have a nonzero distal segment')

        # L² (1 - cos(theta)) is half the squared chord length. For small
        # rotations this is L² theta² / 2. The angular Jacobian identifies the
        # joints driving each tip, independently of joint order or hand side.
        motion = np.zeros(self.opt_dof)
        pinch_dofs = np.zeros((self.num_fingers, self.opt_dof), dtype=bool)
        for finger, tip in enumerate(self.tip_indices):
            link = self.computed_link_indices[tip]
            axes = self.robot.compute_single_link_local_jacobian(q, link)[3:]
            target_axes = axes[:, self.idx_pin2target]
            influence = (target_axes ** 2).sum(axis=0)
            motion += 0.5 * lengths_sq[finger] * influence

            # The thumb can oppose freely. A partner can bend in its own
            # plane about axes parallel to its distal hinge. Pinocchio orders
            # each joint after its ancestors, even on the mirrored hand.
            if finger == 0:
                pinch_dofs[finger] = influence > 0
            else:
                distal_axis = axes[:, np.flatnonzero(axes.any(axis=0))[-1]]
                pinch_dofs[finger] = np.isclose(abs(distal_axis @ target_axes), 1)
        return lengths_sq, motion, pinch_dofs

    def set_joint_limit(
        self,
        joint_limits: np.ndarray,
        epsilon: float = 1e-3,
    ) -> None:
        """Set optimizer bounds from a `(dof, 2)` joint limit array."""
        if joint_limits.shape != (self.opt_dof, 2):
            raise ValueError(
                f'Expected joint limits shape {(self.opt_dof, 2)}, '
                f'got {joint_limits.shape}'
            )
        self.opt.set_lower_bounds((joint_limits[:, 0] - epsilon).tolist())
        self.opt.set_upper_bounds((joint_limits[:, 1] + epsilon).tolist())

    @staticmethod
    def generate_link_indices(num_fingers: int) -> Tuple[List[int], List[int]]:
        """Generate DexPilot origin/task index pairs for a hand."""
        origin, task = [], []
        for i in range(1, num_fingers):
            for j in range(i + 1, num_fingers + 1):
                origin.append(j)
                task.append(i)
        for i in range(1, num_fingers + 1):
            origin.append(0)
            task.append(i)
        return origin, task

    @staticmethod
    def set_dexpilot_cache(
        num_fingers: int,
        eta1: float,
        eta2: float,
    ) -> Tuple[np.ndarray, List[int], List[int], np.ndarray]:
        """Precompute projection bookkeeping for the DexPilot loss."""
        projected = np.zeros(num_fingers * (num_fingers - 1) // 2, dtype=bool)

        s2_project_index_origin = []
        s2_project_index_task = []
        for i in range(0, num_fingers - 2):
            for j in range(i + 1, num_fingers - 1):
                s2_project_index_origin.append(j)
                s2_project_index_task.append(i)

        projected_dist = np.array(
            [eta1] * (num_fingers - 1)
            + [eta2] * ((num_fingers - 1) * (num_fingers - 2) // 2)
        )

        return (
            projected,
            s2_project_index_origin,
            s2_project_index_task,
            projected_dist,
        )

    def build_vector_scaling(self) -> np.ndarray:
        """Build per-vector scaling factors from per-finger multipliers."""
        factors = np.ones(len(self.origin_finger_indices))
        for idx in range(len(self.origin_finger_indices)):
            indices = []
            if self.origin_finger_indices[idx] > 0:
                indices.append(self.origin_finger_indices[idx] - 1)
            if self.task_finger_indices[idx] > 0:
                indices.append(self.task_finger_indices[idx] - 1)
            if indices:
                factors[idx] = float(np.mean(self.finger_scaling[indices]))
        return factors

    def retarget(
        self,
        ref_value: np.ndarray,
        last_qpos: np.ndarray,
        target_dir: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Track the hand, then close a pinch without changing the tracked spread."""
        last_qpos = np.asarray(last_qpos, dtype=np.float64)
        objective = self.get_objective_function(ref_value, last_qpos, target_dir)
        partners = self.projected[:self.num_fingers - 1]
        try:
            if not partners.any():
                self._tracking_qpos = None
                self.opt.set_min_objective(objective)
                return self.opt.optimize(last_qpos)

            # Keep contact corrections out of the next tracking warm start.
            prior = last_qpos if self._tracking_qpos is None else self._tracking_qpos
            tracking = self.get_objective_function(ref_value, prior, target_dir, project=False)
            self.opt.set_min_objective(tracking)
            # Match the physical limits applied by the free-motion retargeter
            # before reusing a solution obtained with NLopt's bound margin.
            limits = self.robot.joint_limits[self.idx_pin2target]
            tracked = np.clip(self.opt.optimize(prior), *limits.T)
            self._tracking_qpos = tracked

            # Equal bounds leave the other joints at this frame's tracked
            # angles, so intentional spread still works throughout a pinch.
            movable = self._pinch_dofs[0] | self._pinch_dofs[1:][partners].any(axis=0)
            pinch = nlopt.opt(self.opt)
            pinch.set_lower_bounds(np.where(movable, self.opt.get_lower_bounds(), tracked))
            pinch.set_upper_bounds(np.where(movable, self.opt.get_upper_bounds(), tracked))
            pinch.set_min_objective(objective)
            return pinch.optimize(np.where(movable, last_qpos, tracked))
        except RuntimeError as error:
            print(error)
            return last_qpos

    def _update_projection(self, distances: np.ndarray) -> None:
        """Latch thumb contacts and the corresponding finger pairs once per frame."""
        n = self.num_fingers - 1
        partners = self.projected[:n]
        partners[distances[:n] < self.project_dist] = True
        partners[distances[:n] > self.escape_dist] = False
        self.projected[n:] = (
            partners[self.s2_project_index_origin] & partners[self.s2_project_index_task]
            & (distances[n:] <= self.project_dist)
        )

    def get_objective_function(
        self,
        target_vector: np.ndarray,
        last_qpos: np.ndarray,
        target_dir: Optional[np.ndarray] = None,
        *,
        project: bool = True,
    ) -> Callable[[np.ndarray, np.ndarray], float]:
        """Build the tracking objective, optionally projecting close finger pairs."""
        target_vector = np.asarray(target_vector, dtype=np.float64)
        len_proj = len(self.projected)
        len_s2 = len(self.s2_project_index_task)
        len_s1 = len_proj - len_s2

        # Detect contact from the measured separation in robot units. Two
        # touching landmarks must stay coincident even for unequal digit scales.
        normal_vec = target_vector * self.vector_scaling[:, None]
        target_vec_dist = np.linalg.norm(normal_vec[:len_proj], axis=1)
        if project:
            self._update_projection(target_vec_dist)
        # The first projection group consists of thumb minus each other tip.
        projected = self.projected if project else np.zeros_like(self.projected)
        contact = np.flatnonzero(projected[:len_s1])
        use_pads = self.pad_offsets is not None and contact.size > 0
        partners = contact + 1

        normal_weight = np.ones(len_proj, dtype=np.float64)
        high_weight = np.array(
            [200] * len_s1 + [400] * len_s2,
            dtype=np.float64,
        )
        weight_proj = np.where(projected, high_weight, normal_weight)
        weight = np.concatenate(
            [
                weight_proj,
                np.full(self.num_fingers, len_proj + self.num_fingers),
            ]
        )

        dir_vec = normal_vec[:len_proj] / np.maximum(target_vec_dist[:, None], 1e-12)
        projected_vec = dir_vec * self.projected_dist[:, None]

        # Outside contact, pair vectors must agree with the five calibrated
        # wrist-to-tip targets. Scaling their difference by the average finger
        # scale would introduce a conflicting goal for unequal proportions.
        tips = normal_vec[len_proj:]
        free_pairs = (tips[self.task_finger_indices[:len_proj] - 1]
                      - tips[self.origin_finger_indices[:len_proj] - 1])
        pairs = np.where(projected[:, None], projected_vec, free_pairs)
        target_vec = np.concatenate([pairs, tips])

        num_vec = target_vec.shape[0]
        # Keep the existing per-frame motion cost on the scale of the
        # strongest vector. Otherwise projection overwhelms it at pinch onset.
        norm_delta = self.norm_delta * (weight.max() / num_vec)
        target_dir_array = (
            np.asarray(target_dir, dtype=np.float64)
            if target_dir is not None
            else None
        )

        def huber_loss(x: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray:
            """Compute Huber loss (Smooth L1 loss) element-wise."""
            diff = x - y
            abs_diff = np.abs(diff)
            quadratic = 0.5 * diff ** 2
            linear = delta * (abs_diff - 0.5 * delta)
            return np.where(abs_diff < delta, quadratic, linear)

        def objective(x: np.ndarray, grad_out: np.ndarray) -> float:
            qpos = np.asarray(x, dtype=np.float64)

            self.robot.compute_forward_kinematics(qpos)
            poses = np.stack([
                self.robot.get_link_pose(idx)
                for idx in self.computed_link_indices
            ])
            body_pos = poses[:, :3, 3]
            rotations = poses[:, :3, :3]

            origin_pos = body_pos[self.origin_link_indices, :]
            task_pos = body_pos[self.task_link_indices, :]
            robot_vec = task_pos - origin_pos
            contact_loss = 0.0
            if use_pads:
                # Match surfaces in a pinch while wrist vectors still track
                # landmarks. Opposed pad offsets minimize the alignment term.
                tip_rot = rotations[self.tip_indices]
                pads = (tip_rot @ self.pad_offsets[..., None])[..., 0]
                robot_vec[contact] += pads[0] - pads[partners]
                alignment = pads[0] + pads[partners]
                alignment_grad = alignment * (weight[contact, None] / num_vec)
                contact_loss = 0.5 * (alignment * alignment_grad).sum()
            vec_diff = robot_vec - target_vec
            vec_dist = np.linalg.norm(vec_diff, axis=1)
            huber_per_vec = huber_loss(vec_dist, np.zeros_like(vec_dist), self.huber_delta)
            pos_loss = (huber_per_vec * weight).sum() / num_vec

            if target_dir_array is not None:
                r_prox = body_pos[self.proximal_indices, :]
                r_tip = body_pos[self.tip_indices, :]
                r_dir = r_tip - r_prox
                r_dir_norm_val = np.linalg.norm(r_dir, axis=1, keepdims=True)
                r_dir_norm_val = np.clip(r_dir_norm_val, a_min=1e-6, a_max=None)
                r_dir_norm = r_dir / r_dir_norm_val
                cos_sim = (r_dir_norm * target_dir_array).sum(axis=1)
                dir_loss = ((1.0 - cos_sim) * self.orientation_weight).sum()
            else:
                dir_loss = 0.0

            reg_loss = (norm_delta * (qpos - last_qpos) ** 2).sum()
            total_loss = pos_loss + dir_loss + reg_loss + contact_loss
            result = float(total_loss)

            if grad_out.size > 0:
                # The radial Huber gradient is the error vector capped at delta.
                scale = self.huber_delta / np.maximum(vec_dist, self.huber_delta)
                vec_diff_grad = vec_diff * (weight * scale / num_vec)[:, None]
                grad_pos = np.zeros_like(body_pos)
                np.add.at(grad_pos, self.task_link_indices, vec_diff_grad)
                np.subtract.at(grad_pos, self.origin_link_indices, vec_diff_grad)

                # Differentiate the normalized tip direction for each digit.
                if target_dir_array is not None:
                    direction_grad = cos_sim[:, None] * r_dir_norm - target_dir_array
                    direction_grad *= np.asarray(self.orientation_weight)[..., None]
                    direction_grad /= r_dir_norm_val
                    grad_pos[self.tip_indices] += direction_grad
                    grad_pos[self.proximal_indices] -= direction_grad

                jacobians = np.stack([
                    self.robot.compute_single_link_local_jacobian(qpos, link)
                    for link in self.computed_link_indices
                ])
                if jacobians.shape[2] > self.opt_dof:
                    jacobians = jacobians[:, :, self.idx_pin2target]

                linear = rotations @ jacobians[:, :3]
                grad_qpos = np.einsum('ij,ijk->k', grad_pos, linear)
                if use_pads:
                    # d(R offset) = angular velocity cross (R offset).
                    # Several fingers can contribute to the same thumb.
                    pad_grad = np.zeros_like(pads)
                    pad_grad[0] = (vec_diff_grad[contact] + alignment_grad).sum(axis=0)
                    pad_grad[partners] = alignment_grad - vec_diff_grad[contact]
                    angular = tip_rot @ jacobians[self.tip_indices, 3:]
                    grad_qpos += np.einsum('ij,ijk->k', np.cross(pads, pad_grad), angular)
                grad_qpos += 2 * norm_delta * (x - last_qpos)
                grad_out[:] = np.asarray(grad_qpos, dtype=np.float64)

            return result

        return objective
