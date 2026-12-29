// Copyright 2026 ROBOTIS CO., LTD.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "cyclo_teleoperation/controllers/common/absolute_pose_mode.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <pluginlib/class_list_macros.hpp>

#include "common/type_define.hpp"

namespace cyclo_teleoperation::controllers::common
{
bool AbsolutePoseMode::configure(
  rclcpp::Node & node,
  const std::string & prefix,
  const ModeConfiguration & configuration)
{
  configuration_ = configuration;
  if (configuration_.control_groups.empty()) {
    return false;
  }
  for (const auto & group : configuration_.control_groups) {
    if (group.follower_eef.empty()) {
      return false;
    }
  }
  auto parameter = [&node](const std::string & name, const double default_value) {
      if (!node.has_parameter(name)) {
        return node.declare_parameter(name, default_value);
      }
      return node.get_parameter(name).as_double();
    };
  kp_position_ = parameter(prefix + ".kp_position", 50.0);
  kp_orientation_ = parameter(prefix + ".kp_orientation", 50.0);
  weight_position_ = parameter(prefix + ".weight_position", 10.0);
  weight_orientation_ = parameter(prefix + ".weight_orientation", 1.0);
  constraints_ = ControllerConstraints::declareAndLoad(node, prefix + ".constraints");
  logger_ = node.get_logger();
  std::string frame;
  relative_ = constraints_.positionEnabled() && node.has_parameter(prefix + ".pose_anchor_frame") &&
    node.get_parameter(prefix + ".pose_anchor_frame", frame) && !frame.empty();
  if (constraints_.positionEnabled()) {
    std::tie(lower_, upper_) = configuration_.follower_kinematics->getJointPositionLimit();
  }
  return kp_position_ > 0.0 && kp_orientation_ > 0.0 &&
         weight_position_ > 0.0 && weight_orientation_ > 0.0;
}

bool AbsolutePoseMode::activate(const ModeContext & context)
{
  entries_.clear();
  swivel_ramp_.clear();
  onGroupsEnabled(context.enabled_groups, context);
  return true;
}

void AbsolutePoseMode::onGroupsEnabled(
  const ControlGroupMask groups, const ModeContext & context)
{
  for (const auto & group : configuration_.control_groups) {
    if (!containsControlGroup(groups, group.id)) {continue;}
    swivel_ramp_[group.id] = 0.0;
    if (!constraints_.positionEnabled()) {continue;}
    entries_.erase(group.id);
    for (const int i : group.follower_joint_indices) {
      if (context.follower_position[i] < lower_[i] || context.follower_position[i] > upper_[i]) {
        entries_.try_emplace(group.id);
        break;
      }
    }
  }
}

bool AbsolutePoseMode::prepareEntry(
  const ControlGroupConfiguration & group, const ModeContext & context, Entry & entry)
{
  auto & model = *configuration_.follower_kinematics;
  const auto & ids = group.follower_joint_indices;
  const auto & q = context.follower_position;
  const auto start = model.getPose(group.follower_eef);
  Eigen::VectorXd target = q;
  std::vector<int> free;
  for (const int i : ids) {
    entry.returning.push_back(q[i] < lower_[i] || q[i] > upper_[i]);
    if (q[i] >= lower_[i] && q[i] <= upper_[i]) {
      free.push_back(i);
    } else {
      const double margin = std::min(0.01, 0.5 * (upper_[i] - lower_[i]));
      target[i] = std::clamp(q[i], lower_[i] + margin, upper_[i] - margin);
    }
  }

  if (relative_) {
    // Re-solve each damped step after fixing axes that hit their limits.
    // The preview never changes the live model state.
    for (int step = 0; step < 12 && !free.empty(); ++step) {
      const auto pose = model.computePose(target, group.follower_eef);
      Eigen::VectorXd error(6);
      error.head<3>() = start.translation() - pose.translation();
      error.tail<3>() = cyclo_motion_controller::common::shortestOrientationError(
        start.linear(), pose.linear());
      const auto jacobian = model.computeJacobian(target, group.follower_eef);
      const Eigen::VectorXd before = target;
      auto axes = free;
      while (!axes.empty()) {
        const Eigen::MatrixXd j = jacobian(Eigen::all, axes);
        Eigen::MatrixXd hessian = j.transpose() * j;
        hessian.diagonal().array() += 0.01;
        const Eigen::VectorXd delta = hessian.ldlt().solve(j.transpose() * error);
        if (!delta.allFinite()) {throw std::runtime_error("Invalid relative pose projection");}
        double scale = 1.0;
        size_t hit = axes.size();
        for (size_t k = 0; k < axes.size(); ++k) {
          const int i = axes[k];
          if (delta[k] == 0.0) {continue;}
          const double bound = delta[k] > 0.0 ?
            std::min(upper_[i], before[i] + 0.15) : std::max(lower_[i], before[i] - 0.15);
          const double fraction = (bound - before[i]) / delta[k];
          if (fraction < scale) {scale = fraction; hit = k;}
        }
        if (hit == axes.size()) {
          target(axes) += delta;
          break;
        }
        const int i = axes[hit];
        target[i] += scale * delta[hit];
        error -= jacobian.col(i) * (target[i] - before[i]);
        axes.erase(axes.begin() + hit);
      }
      if ((target - before).cwiseAbs().maxCoeff() < 1e-5) {break;}
    }

    const auto from_base =
      model.getPose(context.cartesian_references[group.id].anchor_frame).inverse();
    entry.start = from_base * start;
    entry.anchor = from_base * model.computePose(target, group.follower_eef);
    const double distance = (entry.anchor.translation() - entry.start.translation()).norm();
    const double angle = Eigen::AngleAxisd(
      entry.start.linear().transpose() * entry.anchor.linear()).angle();
    if (!(distance <= 0.04 && angle <= 0.10)) {
      RCLCPP_WARN(logger_,
        "%s held: joint-limit recovery would shift TCP by %.3f m, %.3f rad. "
        "Reposition in MoveJ before enabling relative pose.", group.name.c_str(), distance, angle);
      return false;
    }
  }
  entry.previous_velocity = context.follower_velocity(ids);
  entry.start_time = context.now_seconds;
  const double duration = std::max(0.3, 1.5 * (target - q).cwiseAbs().maxCoeff() / 0.45);
  if (!entry.trajectory.start(q(ids), target(ids), entry.start_time, duration)) {
    throw std::runtime_error("Invalid relative pose slow start");
  }
  RCLCPP_INFO(logger_, "%s EEF slow start: %.3f s", group.name.c_str(), duration);
  return true;
}

bool AbsolutePoseMode::applyEntry(
  const ControlGroupConfiguration & group, const ModeContext & context,
  Eigen::Affine3d & goal, ModeOutput & output)
{
  auto found = entries_.find(group.id);
  if (found == entries_.end()) {return true;}
  auto & entry = found->second;
  if (!entry.trajectory.active() && !prepareEntry(group, context, entry)) {
    return false;
  }
  // Only teleop changes the anchor. External targets stay absolute in the base frame.
  if (relative_) {
    goal.translation() += entry.anchor.translation() - entry.start.translation();
    goal.linear() = goal.linear() * entry.start.linear().transpose() * entry.anchor.linear();
  }
  if (entry.settled) {return true;}
  const auto sample = entry.trajectory.sample(context.now_seconds);
  if (relative_ && sample.active) {
    const double blend = cyclo_motion_controller::common::math_utils::cubic(
      context.now_seconds, entry.start_time, entry.start_time + entry.trajectory.duration(),
      0.0, 1.0, 0.0, 0.0);
    goal.translation() = entry.start.translation() +
      blend * (goal.translation() - entry.start.translation());
    goal.linear() = cyclo_motion_controller::common::shortestSlerp(
      Eigen::Quaterniond(entry.start.linear()), Eigen::Quaterniond(goal.linear()), blend)
      .toRotationMatrix();
  }
  const auto & ids = group.follower_joint_indices;
  const double previous_dv = entry.acceleration_cap * context.dt;
  if (relative_ && entry.recovered && entry.acceleration_cap < 12.0) {
    const auto & model = *configuration_.follower_kinematics;
    const auto current = model.getPose(context.cartesian_references[group.id].anchor_frame)
      .inverse() * model.getPose(group.follower_eef);
    if ((goal.translation() - current.translation()).norm() < 0.02 &&
      Eigen::AngleAxisd(current.linear().transpose() * goal.linear()).angle() < 0.1)
    {
      // Ease out the entry ramp without requiring the operator to stop moving.
      entry.acceleration_cap = std::min(12.0, entry.acceleration_cap + 15.0 * context.dt);
    }
  }
  const double dv = entry.acceleration_cap * context.dt;
  bool returning = false;
  bool limited = false;
  for (size_t j = 0; j < ids.size(); ++j) {
    const int i = ids[j];
    const double q = context.follower_position[i];
    const bool below = entry.returning[j] && q < lower_[i];
    const bool above = entry.returning[j] && q > upper_[i];
    entry.returning[j] = below || above;
    if (entry.returning[j]) {
      returning = true;
      // The usual barrier would require a large velocity outside its domain.
      // Allow only inward motion until the regular limit is applicable again.
      output.joint_position_limit_enabled[i] = false;
      output.desired_joint_velocity[i] = sample.velocity[j] + 20.0 * (sample.position[j] - q);
      output.joint_tracking_weight[i] = 50.0;
    }
    // Bound acceleration away from rest, but allow immediate braking for
    // collision and position constraints. Keep the cap while catching up.
    const double v = context.follower_velocity[i];
    const double previous = entry.previous_velocity[j];
    limited |= std::abs(v) >= entry.speed_cap - 1e-3 ||
      std::abs(v) >= std::max(previous_dv, std::copysign(1.0, v) * previous + previous_dv) - 1e-3;
    entry.previous_velocity[j] = v;
    const double lo = std::max(-entry.speed_cap, std::min(-dv, v - dv));
    const double hi = std::min(entry.speed_cap, std::max(dv, v + dv));
    output.joint_velocity_bounds[i] = {below ? 0.0 : lo, above ? 0.0 : hi};
  }
  // Release only after several consecutive solutions fit inside the ramp.
  // An accelerating arm can be slow while still pushing against its rate limit.
  if (sample.complete && !returning) {
    // Swivel can resume inside the limits even while the TCP is still catching up.
    entry.recovered = true;
    entry.speed_cap += dv;
    entry.free_time = limited ? 0.0 : entry.free_time + context.dt;
    if (entry.free_time >= 0.15) {
      entry.settled = true;
      RCLCPP_INFO(logger_, "%s EEF slow start completed", group.name.c_str());
    }
  }
  return true;
}

Eigen::Matrix<double, 6, 1> AbsolutePoseMode::desiredVelocity(
  const Eigen::Affine3d & current,
  const Eigen::Affine3d & goal) const
{
  Eigen::Matrix<double, 6, 1> velocity =
    Eigen::Matrix<double, 6, 1>::Zero();
  velocity.head<3>() = kp_position_ * (goal.translation() - current.translation());
  velocity.tail<3>() =
    kp_orientation_ * cyclo_motion_controller::common::shortestOrientationError(
    goal.linear(), current.linear());
  return velocity;
}

void AbsolutePoseMode::trackSwivel(
  const ControlGroupConfiguration & group, const ModeContext & context, ModeOutput & output)
{
  const auto & ref = context.cartesian_references[group.id];
  const auto & ids = group.follower_joint_indices;
  const auto & frames = group.swivel;
  auto & model = *configuration_.follower_kinematics;
  if (ref.anchor_frame.empty() || ids.size() != 7 || frames.elbow.empty()) {return;}
  auto & ramp = swivel_ramp_[group.id];
  const auto entry = entries_.find(group.id);
  if (ref.elbow_direction.isZero() || (entry != entries_.end() && !entry->second.recovered) ||
    !model.hasLinkFrame(frames.shoulder) || !model.hasLinkFrame(frames.elbow) ||
    !model.hasLinkFrame(frames.wrist))
  {
    ramp = 0.0;
    return;
  }
  const Eigen::Vector3d shoulder = model.getPose(frames.shoulder).translation();
  const Eigen::Vector3d arm = model.getPose(frames.wrist).translation() - shoulder;
  const Eigen::Vector3d upper = model.getPose(frames.elbow).translation() - shoulder;
  if (arm.norm() < 0.05) {ramp = 0.0; return;}
  const Eigen::Vector3d axis = arm.normalized();
  const double fraction = arm.dot(upper) / arm.squaredNorm();
  const Eigen::Vector3d radius = upper - fraction * arm;
  const Eigen::Vector3d target = model.getPose(ref.anchor_frame).linear() * ref.elbow_direction;
  const Eigen::Vector3d projected = target - axis.dot(target) * axis;
  if (radius.norm() < 0.04 || projected.norm() < 0.2) {ramp = 0.0; return;}

  // Only penalize velocity in the TCP null space of this arm.
  const Eigen::MatrixXd tcp = model.getJacobian(group.follower_eef)(Eigen::all, ids);
  const Eigen::JacobiSVD<Eigen::MatrixXd> svd(tcp, Eigen::ComputeFullV);
  if (svd.singularValues().minCoeff() < 1e-4) {ramp = 0.0; return;}
  Eigen::VectorXd direction = Eigen::VectorXd::Zero(model.getDof());
  direction(ids) = svd.matrixV().col(6);
  const Eigen::Vector3d tangent = axis.cross(radius.normalized());
  const double error = std::atan2(tangent.dot(projected), radius.normalized().dot(projected));
  const Eigen::Vector3d ds = model.getJacobian(frames.shoulder).topRows(3) * direction;
  const Eigen::Vector3d de = model.getJacobian(frames.elbow).topRows(3) * direction;
  const Eigen::Vector3d dw = model.getJacobian(frames.wrist).topRows(3) * direction;
  // Differentiate the swivel error including the moving shoulder-wrist axis.
  const double rate = tangent.dot(de - ds - fraction * (dw - ds)) / radius.norm() +
    axis.dot(target) * tangent.dot(dw - ds) / (arm.norm() * projected.norm());
  ramp = std::min(1.0, ramp + context.dt / 0.15);
  double speed = std::clamp(10.0 * error * rate / (rate * rate + 0.01), -1.2, 1.2);
  // Slow the whole null-space motion as any of its joints approaches a stop.
  // Clipping one axis in the QP instead could move the tool to satisfy the elbow.
  if (constraints_.positionEnabled()) {
    for (const int i : ids) {
      const double v = direction[i] * speed;
      if (std::abs(v) < 1e-8) {continue;}
      const double remaining = v > 0.0 ? upper_[i] - context.follower_position[i] :
        context.follower_position[i] - lower_[i];
      speed *= std::clamp(remaining / (0.15 * std::abs(v)), 0.0, 1.0);
    }
  }
  output.linear_task_objectives.push_back(
    {direction.transpose(), Eigen::VectorXd::Constant(1, ramp * speed),
      Eigen::VectorXd::Constant(1, 0.5)});
}

bool AbsolutePoseMode::update(const ModeContext & context, ModeOutput & output)
{
  constraints_.apply(configuration_, configuredControlGroups(configuration_), output);
  for (const auto & group : configuration_.control_groups) {
    if (!containsControlGroup(context.enabled_groups, group.id)) {
      if (constraints_.positionEnabled()) {
        entries_.erase(group.id);
        for (const int i : group.follower_joint_indices) {
          const double q = context.follower_position[i];
          output.joint_position_limit_enabled[i] = q >= lower_[i] && q <= upper_[i];
        }
      }
      continue;
    }
    if (
      group.id >= context.cartesian_references.size() ||
      !context.cartesian_references[group.id].valid)
    {
      return false;
    }
    TaskObjective task;
    const auto & reference = context.cartesian_references[group.id];
    Eigen::Affine3d goal = reference.pose;
    if (!applyEntry(group, context, goal, output)) {
      output.rejected_groups |= controlGroupBit(group.id);
      for (const int i : group.follower_joint_indices) {
        output.joint_position_limit_enabled[i] = false;
      }
      continue;
    }
    if (!reference.anchor_frame.empty()) {
      goal = configuration_.follower_kinematics->getPose(reference.anchor_frame) * goal;
    }
    output.eef_pose_references.push_back(EefPoseReference{group.id, goal});
    task.link_name = group.follower_eef;
    task.desired_velocity = desiredVelocity(
      configuration_.follower_kinematics->getPose(group.follower_eef),
      goal);
    task.weight.head<3>().setConstant(weight_position_);
    task.weight.tail<3>().setConstant(weight_orientation_);
    output.task_objectives.push_back(std::move(task));
    trackSwivel(group, context, output);
  }
  output.refine_solution = context.enabled_groups != 0;
  return true;
}
}  // namespace cyclo_teleoperation::controllers::common

PLUGINLIB_EXPORT_CLASS(
  cyclo_teleoperation::controllers::common::AbsolutePoseMode,
  cyclo_teleoperation::TeleoperationMode)
