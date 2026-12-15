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

#include "cyclo_teleoperation/core/pose_sequence_manager.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyclo_teleoperation
{
PoseSequenceManager::GroupSequence PoseSequenceManager::loadSequence(
  rclcpp::Node & node,
  const std::string & prefix,
  const std::vector<std::string> & step_names) const
{
  GroupSequence result;
  for (const auto & group : configuration_.control_groups) {
    Sequence sequence;
    sequence.label = prefix;
    for (const auto & step_name : step_names) {
      const std::string parameter =
        prefix + ".steps." + step_name + "." + group.name + ".positions";
      const auto values = node.get_parameter(parameter).as_double_array();
      if (values.empty()) {
        continue;
      }
      if (values.size() != group.follower_joint_indices.size()) {
        throw std::runtime_error(
                parameter + " must contain " +
                std::to_string(group.follower_joint_indices.size()) + " joints");
      }
      Step step;
      step.name = step_name;
      step.target = Eigen::Map<const Eigen::VectorXd>(values.data(), values.size());
      step.auxiliary_target.setConstant(
        group.auxiliary_joints.size(), std::numeric_limits<double>::quiet_NaN());
      for (size_t i = 0; i < group.auxiliary_joints.size(); ++i) {
        const std::string auxiliary_parameter =
          prefix + ".steps." + step_name + "." + group.name + "." +
          group.auxiliary_joints[i].pose_parameter_name;
        const double value = node.get_parameter(auxiliary_parameter).as_double();
        if (std::isfinite(value)) {
          step.auxiliary_target[i] = value;
        }
      }
      sequence.steps.push_back(std::move(step));
    }
    sequence.duration = node.get_parameter(prefix + ".duration").as_double();
    sequence.completion_tolerance =
      node.get_parameter(prefix + ".completion_tolerance").as_double();
    sequence.timeout = node.get_parameter(prefix + ".timeout").as_double();
    if (sequence.duration <= 0.0) {
      throw std::runtime_error(prefix + ".duration must be positive");
    }
    if (sequence.completion_tolerance <= 0.0) {
      throw std::runtime_error(prefix + ".completion_tolerance must be positive");
    }
    if (sequence.timeout < sequence.duration) {
      throw std::runtime_error(prefix + ".timeout must be no shorter than duration");
    }
    if (!sequence.steps.empty()) {
      result.emplace(group.id, std::move(sequence));
    }
  }
  return result;
}

bool PoseSequenceManager::configure(
  rclcpp::Node & node,
  const ModeConfiguration & configuration,
  const std::vector<int64_t> & available_modes,
  const std::vector<int64_t> & available_presets)
{
  configuration_ = configuration;
  logger_ = node.get_logger();
  if (configuration_.control_groups.empty() || configuration_.control_groups.size() > 64) {
    return false;
  }
  runners_.clear();
  initial_poses_.clear();
  exit_poses_.clear();
  presets_.clear();
  automatic_initial_pose_enabled_.clear();
  for (const auto & group : configuration_.control_groups) {
    if (group.id >= 64 || group.follower_joint_indices.empty()) {
      return false;
    }
    runners_.emplace(group.id, Runner{});
  }

  kp_ = node.get_parameter("pose_sequence.kp_joint").as_double();
  tracking_weight_ = node.get_parameter("pose_sequence.tracking_weight").as_double();
  constraints_ = ControllerConstraints::declareAndLoad(node, "pose_sequence.constraints");
  if (kp_ <= 0.0 || tracking_weight_ <= 0.0) {
    return false;
  }

  for (const int64_t raw_mode : available_modes) {
    if (raw_mode <= 0 || raw_mode > UINT16_MAX) {
      continue;
    }
    const auto mode = static_cast<uint16_t>(raw_mode);
    auto load_mode_sequence = [
      this, &node, mode](const std::string & name, auto & sequences, const bool load_when_disabled)
      {
        const std::string prefix =
          "control_modes." + std::to_string(mode) + "." + name;
        const bool enabled = node.get_parameter(prefix + ".enabled").as_bool();
        const auto step_names =
          node.get_parameter(prefix + ".step_names").as_string_array();
        if (step_names.empty()) {
          if (enabled) {
            throw std::runtime_error(prefix + ".enabled is true, but step_names is empty");
          }
          return;
        }
        if (!enabled && !load_when_disabled) {
          return;
        }
        auto sequence = loadSequence(node, prefix, step_names);
        if (sequence.empty()) {
          throw std::runtime_error(
                  prefix + " defines step_names, but no control group positions are configured");
        }
        sequences[mode] = std::move(sequence);
      };
    const std::string initial_pose_prefix =
      "control_modes." + std::to_string(mode) + ".initial_pose";
    automatic_initial_pose_enabled_[mode] =
      node.get_parameter(initial_pose_prefix + ".enabled").as_bool();
    load_mode_sequence("initial_pose", initial_poses_, true);
    load_mode_sequence("exit_pose", exit_poses_, false);
  }

  for (const int64_t raw_preset : available_presets) {
    if (raw_preset <= 0 || raw_preset > UINT16_MAX) {
      continue;
    }
    const auto preset = static_cast<uint16_t>(raw_preset);
    const std::string prefix = "presets." + std::to_string(preset);
    const auto step_names = node.get_parameter(prefix + ".step_names").as_string_array();
    if (step_names.empty()) {
      throw std::runtime_error(prefix + ".step_names is empty");
    }
    auto sequence = loadSequence(node, prefix, step_names);
    if (sequence.empty()) {
      throw std::runtime_error(prefix + " has no configured control group positions");
    }
    presets_[preset] = std::move(sequence);
  }
  return true;
}

const ControlGroupConfiguration * PoseSequenceManager::group(const ControlGroupId id) const
{
  for (const auto & candidate : configuration_.control_groups) {
    if (candidate.id == id) {
      return &candidate;
    }
  }
  return nullptr;
}

void PoseSequenceManager::rebaseActiveSequences(const ModeContext & context)
{
  for (const auto & group_config : configuration_.control_groups) {
    auto & runner = runners_.at(group_config.id);
    if (!runner.active || runner.sequence == nullptr) {
      continue;
    }

    const bool was_moving = runner.moving;
    runner.start.resize(group_config.follower_joint_indices.size());
    for (size_t i = 0; i < group_config.follower_joint_indices.size(); ++i) {
      runner.start[i] =
        context.measured_follower_position[group_config.follower_joint_indices[i]];
    }
    if (!group_config.auxiliary_joints.empty()) {
      runner.auxiliary_start = context.measured_auxiliary_position.at(group_config.id);
    }
    runner.start_time = context.now_seconds;

    // A completed preset or final-initial pose remains an active hold objective. If the follower
    // restarted at a different position, resume it through the normal pose interpolation instead
    // of applying its old target immediately. A sequence that was already moving always restarts
    // its current step so multi-step progression is preserved.
    bool target_changed = false;
    const auto & step = runner.sequence->steps.at(runner.step_index);
    runner.interpolator.start(
      runner.start, step.target, runner.start_time, runner.sequence->duration);
    for (size_t i = 0; i < group_config.follower_joint_indices.size(); ++i) {
      if (
        std::abs(step.target[i] - runner.start[i]) >
        runner.sequence->completion_tolerance)
      {
        target_changed = true;
        break;
      }
    }
    if (!target_changed) {
      for (Eigen::Index i = 0; i < step.auxiliary_target.size(); ++i) {
        if (
          std::isfinite(step.auxiliary_target[i]) &&
          std::abs(step.auxiliary_target[i] - runner.auxiliary_start[i]) >
          runner.sequence->completion_tolerance)
        {
          target_changed = true;
          break;
        }
      }
    }
    runner.moving = was_moving || target_changed;
    runner.state = runner.moving ? 2 : 3;
    if (runner.moving) {
      RCLCPP_INFO(logger_, "%s pose restarted from feedback: %s, step=%s",
        group_config.name.c_str(), runner.sequence->label.c_str(), step.name.c_str());
    }
  }
}

bool PoseSequenceManager::hasInitialPose(const uint16_t mode) const
{
  return initial_poses_.count(mode) != 0;
}

bool PoseSequenceManager::automaticInitialPoseEnabled(const uint16_t mode) const
{
  const auto enabled = automatic_initial_pose_enabled_.find(mode);
  return enabled != automatic_initial_pose_enabled_.end() && enabled->second;
}

ControlGroupMask PoseSequenceManager::initialPoseGroups(const uint16_t mode) const
{
  const auto sequence = initial_poses_.find(mode);
  if (sequence == initial_poses_.end()) {
    return 0;
  }
  ControlGroupMask groups = 0;
  for (const auto & item : sequence->second) {
    groups |= controlGroupBit(item.first);
  }
  return groups;
}

bool PoseSequenceManager::startRunner(
  Runner & runner,
  const Sequence & sequence,
  const Purpose purpose,
  const ControlGroupConfiguration & group_config,
  const ModeContext & context,
  const bool final_step_only)
{
  if (sequence.steps.empty()) {
    return true;
  }
  runner.sequence = &sequence;
  const auto & indices = group_config.follower_joint_indices;
  runner.start = context.follower_position(indices);
  runner.auxiliary_start.resize(group_config.auxiliary_joints.size());
  if (!group_config.auxiliary_joints.empty()) {
    if (group_config.id >= context.measured_auxiliary_position.size()) {
      return false;
    }
    runner.auxiliary_start = context.measured_auxiliary_position[group_config.id];
    if (runner.auxiliary_start.size() !=
      static_cast<Eigen::Index>(group_config.auxiliary_joints.size()))
    {
      return false;
    }
  }
  runner.step_index = final_step_only ? sequence.steps.size() - 1 : 0;
  runner.start_time = context.now_seconds;
  if (!runner.interpolator.startFixedPose(
      runner.start, context.follower_velocity(indices), sequence.steps.at(runner.step_index).target,
      runner.start_time, sequence.duration, sequence.timeout))
  {
    return false;
  }
  runner.purpose = purpose;
  runner.active = true;
  runner.moving = true;
  runner.state = 2;
  RCLCPP_INFO(logger_, "%s pose started: %s, step=%s (%.3f s)",
    group_config.name.c_str(), sequence.label.c_str(),
    sequence.steps.at(runner.step_index).name.c_str(), runner.interpolator.duration());
  return true;
}

bool PoseSequenceManager::startGroupSequence(
  const GroupSequence & sequence,
  const Purpose purpose,
  const ControlGroupMask groups,
  const ModeContext & context,
  const bool final_step_only)
{
  for (const auto & group_config : configuration_.control_groups) {
    if (!containsControlGroup(groups, group_config.id)) {
      continue;
    }
    const auto configured = sequence.find(group_config.id);
    if (configured == sequence.end()) {
      error_message_ = "Pose sequence is not configured for control group '" +
        group_config.name + "'";
      return false;
    }
  }
  for (const auto & group_config : configuration_.control_groups) {
    if (!containsControlGroup(groups, group_config.id)) {
      continue;
    }
    const auto configured = sequence.find(group_config.id);
    if (!startRunner(
      runners_.at(group_config.id), configured->second, purpose,
      group_config, context, final_step_only))
    {
      return false;
    }
  }
  return true;
}

bool PoseSequenceManager::startInitialPose(
  const uint16_t mode, const ModeContext & context)
{
  cancelInitialPose();
  error_message_.clear();
  const auto sequence = initial_poses_.find(mode);
  if (sequence == initial_poses_.end()) {
    return true;
  }
  return startGroupSequence(
    sequence->second, Purpose::kInitialPose, initialPoseGroups(mode), context);
}

bool PoseSequenceManager::updateRunner(
  Runner & runner,
  const Purpose purpose,
  const ControlGroupConfiguration & group_config,
  const ModeContext & context,
  ModeOutput & output)
{
  if (!runner.active || runner.purpose != purpose || runner.sequence == nullptr) {
    return true;
  }
  const Step & step = runner.sequence->steps.at(runner.step_index);
  const double elapsed = context.now_seconds - runner.start_time;
  JointTrajectorySample sample;
  if (runner.moving) {
    sample = runner.interpolator.sample(context.now_seconds);
  }
  if (sample.position.size() == 0 || !runner.moving) {
    sample.position = step.target;
    sample.velocity.setZero(step.target.size());
  }
  applyJointTrajectoryTracking(
    group_config, sample, context.follower_position, kp_, tracking_weight_, output);
  constraints_.apply(
    configuration_, controlGroupBit(group_config.id), output);
  const double alpha = runner.moving ?
    std::clamp(elapsed / runner.interpolator.duration(), 0.0, 1.0) : 1.0;
  if (!group_config.auxiliary_joints.empty()) {
    Eigen::VectorXd auxiliary_target =
      Eigen::VectorXd::Constant(
      group_config.auxiliary_joints.size(), std::numeric_limits<double>::quiet_NaN());
    for (Eigen::Index i = 0; i < step.auxiliary_target.size(); ++i) {
      if (!std::isfinite(step.auxiliary_target[i])) {
        continue;
      }
      auxiliary_target[i] = runner.auxiliary_start[i] +
        alpha * (step.auxiliary_target[i] - runner.auxiliary_start[i]);
    }
    output.auxiliary_position_targets[group_config.id] = std::move(auxiliary_target);
  }

  if (!runner.moving) {
    return true;
  }
  double maximum_error = 0.0;
  for (size_t i = 0; i < group_config.follower_joint_indices.size(); ++i) {
    maximum_error = std::max(
      maximum_error,
      std::abs(
        step.target[i] -
        context.measured_follower_position[group_config.follower_joint_indices[i]]));
  }
  if (!group_config.auxiliary_joints.empty()) {
    if (group_config.id >= context.measured_auxiliary_position.size()) {
      error_message_ = "Auxiliary feedback is unavailable for control group '" +
        group_config.name + "'";
      return false;
    }
    const auto & measured_auxiliary = context.measured_auxiliary_position[group_config.id];
    if (measured_auxiliary.size() != step.auxiliary_target.size()) {
      error_message_ = "Auxiliary feedback size does not match control group '" +
        group_config.name + "'";
      return false;
    }
    for (Eigen::Index i = 0; i < step.auxiliary_target.size(); ++i) {
      if (std::isfinite(step.auxiliary_target[i])) {
        maximum_error = std::max(
          maximum_error, std::abs(step.auxiliary_target[i] - measured_auxiliary[i]));
      }
    }
  }
  if (
    elapsed >= runner.interpolator.duration() &&
    maximum_error <= runner.sequence->completion_tolerance)
  {
    RCLCPP_INFO(logger_, "%s pose step reached: %s, step=%s",
      group_config.name.c_str(), runner.sequence->label.c_str(), step.name.c_str());
    if (runner.step_index + 1 < runner.sequence->steps.size()) {
      ++runner.step_index;
      const auto & indices = group_config.follower_joint_indices;
      runner.start = context.follower_position(indices);
      if (!group_config.auxiliary_joints.empty()) {
        runner.auxiliary_start = context.measured_auxiliary_position[group_config.id];
      }
      runner.start_time = context.now_seconds;
      if (!runner.interpolator.startFixedPose(
          runner.start, context.follower_velocity(indices),
          runner.sequence->steps.at(runner.step_index).target, runner.start_time,
          runner.sequence->duration, runner.sequence->timeout))
      {
        error_message_ = "Failed to start pose sequence interpolation";
        return false;
      }
    } else {
      runner.moving = false;
      runner.state = 3;
      RCLCPP_INFO(logger_, "%s pose completed: %s",
        group_config.name.c_str(), runner.sequence->label.c_str());
    }
    return true;
  }
  if (elapsed >= runner.sequence->timeout) {
    runner.active = false;
    runner.moving = false;
    runner.state = 4;
    error_message_ =
      group_config.name + " pose timed out: " + runner.sequence->label +
      ", step=" + step.name + " after " + std::to_string(runner.sequence->timeout) +
      " s; maximum position error=" + std::to_string(maximum_error);
    return false;
  }
  return true;
}

bool PoseSequenceManager::updateRunners(
  const Purpose purpose, const ModeContext & context, ModeOutput & output)
{
  for (const auto & group_config : configuration_.control_groups) {
    if (!updateRunner(
        runners_.at(group_config.id), purpose, group_config, context, output))
    {
      return false;
    }
  }
  return true;
}

bool PoseSequenceManager::updateInitialPose(
  const ModeContext & context, ModeOutput & output)
{
  return updateRunners(Purpose::kInitialPose, context, output);
}

bool PoseSequenceManager::initialPoseMoving() const
{
  return activeGroups(Purpose::kInitialPose, true) != 0;
}

ControlGroupMask PoseSequenceManager::activeInitialPoseGroups() const
{
  return activeGroups(Purpose::kInitialPose, false);
}

void PoseSequenceManager::cancelRunner(Runner & runner, const Purpose purpose)
{
  if (runner.purpose == purpose) {
    runner = Runner{};
  }
}

void PoseSequenceManager::cancelRunners(
  const Purpose purpose, const ControlGroupMask groups)
{
  for (auto & runner : runners_) {
    if (containsControlGroup(groups, runner.first)) {
      cancelRunner(runner.second, purpose);
    }
  }
}

void PoseSequenceManager::cancelInitialPose()
{
  cancelRunners(Purpose::kInitialPose, std::numeric_limits<ControlGroupMask>::max());
}

bool PoseSequenceManager::startFinalInitialPose(
  const uint16_t mode,
  const ControlGroupMask groups,
  const ModeContext & context)
{
  error_message_.clear();
  const auto sequence = initial_poses_.find(mode);
  if (sequence == initial_poses_.end()) {
    error_message_ = "No initial pose configured for control mode " + std::to_string(mode);
    return false;
  }
  if (groups == 0) {
    error_message_ = "No control group was selected for the initial pose";
    return false;
  }
  return startGroupSequence(
    sequence->second, Purpose::kFinalInitialPose, groups, context, true);
}

bool PoseSequenceManager::updateFinalInitialPoses(
  const ModeContext & context, ModeOutput & output)
{
  return updateRunners(Purpose::kFinalInitialPose, context, output);
}

void PoseSequenceManager::cancelFinalInitialPoses(const ControlGroupMask groups)
{
  cancelRunners(Purpose::kFinalInitialPose, groups);
}

ControlGroupMask PoseSequenceManager::activeFinalInitialPoseGroups() const
{
  return activeGroups(Purpose::kFinalInitialPose, false);
}

ControlGroupMask PoseSequenceManager::movingFinalInitialPoseGroups() const
{
  return activeGroups(Purpose::kFinalInitialPose, true);
}

uint8_t PoseSequenceManager::finalInitialPoseState(const ControlGroupId group_id) const
{
  return runnerState(group_id, Purpose::kFinalInitialPose);
}

bool PoseSequenceManager::hasExitPose(const uint16_t mode) const
{
  return exit_poses_.count(mode) != 0;
}

bool PoseSequenceManager::startExitPose(
  const uint16_t mode, const ModeContext & context)
{
  cancelExitPose();
  error_message_.clear();
  const auto sequence = exit_poses_.find(mode);
  if (sequence == exit_poses_.end()) {
    return true;
  }
  ControlGroupMask groups = 0;
  for (const auto & item : sequence->second) {
    groups |= controlGroupBit(item.first);
  }
  return startGroupSequence(sequence->second, Purpose::kExitPose, groups, context);
}

bool PoseSequenceManager::updateExitPose(
  const ModeContext & context, ModeOutput & output)
{
  return updateRunners(Purpose::kExitPose, context, output);
}

bool PoseSequenceManager::exitPoseMoving() const
{
  return activeGroups(Purpose::kExitPose, true) != 0;
}

ControlGroupMask PoseSequenceManager::activeExitPoseGroups() const
{
  return activeGroups(Purpose::kExitPose, false);
}

void PoseSequenceManager::cancelExitPose()
{
  cancelRunners(Purpose::kExitPose, std::numeric_limits<ControlGroupMask>::max());
}

bool PoseSequenceManager::hasPreset(
  const uint16_t preset, const ControlGroupId group_id) const
{
  const auto sequence = presets_.find(preset);
  return sequence != presets_.end() && sequence->second.count(group_id) != 0;
}

bool PoseSequenceManager::canHandoffToPose(
  uint16_t mode, ControlGroupMask presets, const std::vector<uint16_t> & ids,
  ControlGroupMask final_initial, const ModeContext & context) const
{
  // The caller has already validated mode, preset IDs and group membership.
  for (const auto & group : configuration_.control_groups) {
    const bool initial = containsControlGroup(final_initial, group.id);
    if (!initial && !containsControlGroup(presets, group.id)) {continue;}
    const auto & sequence = initial ? initial_poses_.at(mode).at(group.id) :
      presets_.at(ids.at(group.id)).at(group.id);
    const auto & step = initial ? sequence.steps.back() : sequence.steps.front();
    const auto & indices = group.follower_joint_indices;
    JointTrajectoryInterpolator preview;
    if (!preview.startFixedPose(
        context.follower_position(indices), context.follower_velocity(indices), step.target,
        context.now_seconds, sequence.duration, sequence.timeout))
    {
      return false;
    }
  }
  return true;
}

bool PoseSequenceManager::startPreset(
  const ControlGroupMask groups,
  const std::vector<uint16_t> & preset_ids,
  const ModeContext & context)
{
  error_message_.clear();
  std::unordered_map<ControlGroupId, const Sequence *> selected_sequences;
  for (const auto & group_config : configuration_.control_groups) {
    if (!containsControlGroup(groups, group_config.id)) {
      continue;
    }
    if (group_config.id >= preset_ids.size()) {
      error_message_ = "No preset ID was supplied for control group '" +
        group_config.name + "'";
      return false;
    }
    const auto preset = presets_.find(preset_ids[group_config.id]);
    if (preset == presets_.end()) {
      error_message_ = "Unknown preset ID for control group '" + group_config.name + "'";
      return false;
    }
    const auto sequence = preset->second.find(group_config.id);
    if (sequence == preset->second.end()) {
      error_message_ = "Preset is not configured for control group '" +
        group_config.name + "'";
      return false;
    }
    selected_sequences[group_config.id] = &sequence->second;
  }
  for (const auto & group_config : configuration_.control_groups) {
    if (!containsControlGroup(groups, group_config.id)) {
      continue;
    }
    if (!startRunner(
        runners_.at(group_config.id), *selected_sequences.at(group_config.id), Purpose::kPreset,
        group_config, context))
    {
      return false;
    }
  }
  return true;
}

bool PoseSequenceManager::updatePresets(
  const ModeContext & context, ModeOutput & output)
{
  return updateRunners(Purpose::kPreset, context, output);
}

void PoseSequenceManager::cancelPresets(const ControlGroupMask groups)
{
  cancelRunners(Purpose::kPreset, groups);
}

ControlGroupMask PoseSequenceManager::activeGroups(
  const Purpose purpose, const bool moving_only) const
{
  ControlGroupMask groups = 0;
  for (const auto & runner : runners_) {
    if (
      runner.second.purpose == purpose && runner.second.active &&
      (!moving_only || runner.second.moving))
    {
      groups |= controlGroupBit(runner.first);
    }
  }
  return groups;
}

ControlGroupMask PoseSequenceManager::activePresetGroups() const
{
  return activeGroups(Purpose::kPreset, false);
}

ControlGroupMask PoseSequenceManager::movingPresetGroups() const
{
  return activeGroups(Purpose::kPreset, true);
}

uint8_t PoseSequenceManager::runnerState(
  const ControlGroupId group_id, const Purpose purpose) const
{
  const auto runner = runners_.find(group_id);
  if (runner == runners_.end() || runner->second.purpose != purpose) {
    return 0;
  }
  return runner->second.state;
}

uint8_t PoseSequenceManager::presetState(const ControlGroupId group_id) const
{
  return runnerState(group_id, Purpose::kPreset);
}
}  // namespace cyclo_teleoperation
