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
#include "cyclo_teleoperation/core/action_input.hpp"
#include <algorithm>
#include <cmath>
#include <utility>
#include <stdexcept>
#include <unordered_set>

namespace cyclo_teleoperation
{
ActionInput::ActionInput(
  rclcpp::Node & node, RobotTeleoperation & robot,
  std::function<bool()> enabled, std::function<std::string()> reference_type,
  std::function<std::optional<std::string>()> anchor_frame)
: node_(node), robot_(robot), enabled_(std::move(enabled)),
  reference_type_(std::move(reference_type)), anchor_frame_(std::move(anchor_frame))
{
  frame_ = node.declare_parameter("model_action_reference_frame", "base_link");
  timeout_ = node.declare_parameter("model_action_timeout", 0.5);
  if (!std::isfinite(timeout_) || timeout_ <= 0.0) {
    throw std::runtime_error("model_action_timeout must be finite and positive");
  }
  size_t size = 0;
  for (const auto & group : robot.modeConfiguration().control_groups) {
    size = std::max(size, static_cast<size_t>(group.id) + 1);
  }
  poses_.resize(size);
  controller_states_.resize(size);
  immediate_direct_.resize(size);
  gripper_outputs_.resize(size);
  joint_received_.resize(size); pose_received_.resize(size); gripper_received_.resize(size);
  joint_times_.assign(size, node.now()); pose_times_.assign(size, node.now());
  joint_stamps_.assign(size, rclcpp::Time(0, 0, node.get_clock()->get_clock_type()));
  pose_stamps_ = joint_stamps_;
  const auto qos = rclcpp::QoS(1).reliable();
  rclcpp::SubscriptionOptions external_input_options;
  // Never consume our own teleop reference as a model action during source handoff.
  external_input_options.ignore_local_publications = true;
  std::unordered_map<std::string, std::pair<ControlGroupId, std::string>> target_frames;
  for (const auto & group : robot.modeConfiguration().control_groups) {
    const auto id = group.id;
    const auto frame = "leader_" + group.name;
    target_frames.emplace(frame + "_target", std::make_pair(id, frame + "_elbow_target"));
    const std::string prefix = "commands." + group.name;
    const auto joint_topic = node.declare_parameter(
      prefix + ".joint_topic", "/action/" + group.name + "/gripper");
    const auto pose_topic = node.declare_parameter(
      prefix + ".pose_topic", "/action/" + group.name + "/pose");
    if (group.auxiliary_joints.size() == 1) {
      std::string state_topic;
      if (node.has_parameter(prefix + ".controller_state_topic") &&
        node.get_parameter(prefix + ".controller_state_topic", state_topic) &&
        !state_topic.empty())
      {
        controller_inputs_.push_back(node.create_subscription<ControllerState>(
          state_topic, rclcpp::SensorDataQoS().keep_last(1),
            [this, id](ControllerState::ConstSharedPtr state) {
              controller_states_[id] = std::move(state);
          }));
      }
      gripper_outputs_[id] =
        node.create_publisher<trajectory_msgs::msg::JointTrajectory>(joint_topic, qos);
    }
    joints_.push_back(node.create_subscription<trajectory_msgs::msg::JointTrajectory>(
      joint_topic, qos, [this, id](const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
          // Joint model mode is always direct; this channel is only gripper input for EEF.
          if (!enabled_() || anchor_frame_() || reference_type_() != "absolute_eef_pose") {return;}
          rclcpp::Time stamp(0, 0, node_.get_clock()->get_clock_type());
          if (!validStamp(msg->header.stamp, joint_stamps_[id], stamp)) {return;}
          try {
            if (!robot_.updateGripperReference(*msg, id)) {
              RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
                "Gripper command ignored for group %u: missing or invalid joint data", id);
              return;
            }
          } catch (const std::exception & error) {
            RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
              "Invalid joint command ignored: %s", error.what());
            return;
          }
          if (stamp.nanoseconds() != 0) {joint_stamps_[id] = stamp;}
          gripper_received_[id] = true;
      }, external_input_options));
    pose_inputs_.push_back(node.create_subscription<geometry_msgs::msg::PoseStamped>(
      pose_topic, qos, [this, id](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
          if (!enabled_() || reference_type_() != "absolute_eef_pose") {return;}
          if (anchor_frame_()) {return;}  // Teleop consumes only leader TF, never its own actions.
          if (msg->header.frame_id != frame_) {
            RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
              "Pose command ignored for group %u: frame '%s' must be '%s'",
              id, msg->header.frame_id.c_str(), frame_.c_str());
            return;
          }
          const auto & p = msg->pose.position;
          const auto & q = msg->pose.orientation;
          acceptPose(id, msg->header.stamp, {p.x, p.y, p.z}, {q.w, q.x, q.y, q.z}, "");
      }, external_input_options));
  }
  leader_targets_ = node.create_subscription<tf2_msgs::msg::TFMessage>(
    "/tf", rclcpp::QoS(20).best_effort(),
    [this, frames = std::move(target_frames)](const tf2_msgs::msg::TFMessage & msg) {
      if (!enabled_()) {return;}
      for (const auto & tf : msg.transforms) {
        const auto it = frames.find(tf.child_frame_id);
        if (it == frames.end()) {continue;}
        const auto anchor = anchor_frame_();
        if (!anchor || tf.header.frame_id != (anchor->empty() ? frame_ : *anchor)) {continue;}
        if (tf.header.stamp.sec == 0 && tf.header.stamp.nanosec == 0) {continue;}
        const auto & p = tf.transform.translation;
        const auto & q = tf.transform.rotation;
        // Only use a swivel from this exact target sample; never latch a stale elbow.
        Eigen::Vector3d elbow = Eigen::Vector3d::Zero();
        const auto & [id, child] = it->second;
        for (const auto & hint : msg.transforms) {
          if (hint.child_frame_id != child || hint.header != tf.header) {continue;}
          const auto & r = hint.transform.rotation;
          const Eigen::Quaterniond rotation(r.w, r.x, r.y, r.z);
          if (std::abs(rotation.squaredNorm() - 1.0) < 1e-5) {
            elbow = rotation.normalized() * Eigen::Vector3d::UnitX();
          }
          break;
        }
        acceptPose(id, tf.header.stamp, {p.x, p.y, p.z}, {q.w, q.x, q.y, q.z},
          *anchor, elbow);
      }
    });
  direct_channels_ = robot.followerCommandChannels();
  std::unordered_set<ControlGroupId> direct_groups;
  std::unordered_set<std::string> direct_topics;
  for (const auto & channel : direct_channels_) {
    const auto & groups = robot.modeConfiguration().control_groups;
    if (channel.topic.empty() ||
      std::none_of(groups.begin(), groups.end(), [&channel](const auto & group) {
        return group.id == channel.group_id;
      }) || !direct_groups.insert(channel.group_id).second ||
      !direct_topics.insert(
        node.get_node_topics_interface()->resolve_topic_name(channel.topic)).second)
    {
      throw std::runtime_error("Follower command channels must uniquely map each control group");
    }
    direct_inputs_.push_back(node.create_subscription<trajectory_msgs::msg::JointTrajectory>(
      channel.topic, qos,
        [this, id = channel.group_id](const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
          if (!enabled_() || reference_type_() != "absolute_joint_position") {return;}
          immediate_direct_[id] = false;
        // Observation only: the follower already receives this message directly. Validation
        // here protects status/FK; it cannot reject a command on behalf of the follower.
          rclcpp::Time stamp(0, 0, node_.get_clock()->get_clock_type());
          if (!validStamp(msg->header.stamp, joint_stamps_[id], stamp)) {return;}
          try {
            if (!robot_.updateLeaderReference(*msg, id)) {
              RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
                "Invalid direct joint input for group %u; Cyclo cannot block follower delivery",
              id);
              return;
            }
          } catch (const std::exception & error) {
            RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
            "Invalid direct external command observation ignored: %s", error.what());
            return;
          }
          joint_received_[id] = true;
          immediate_direct_[id] = msg->points.size() == 1 &&
          rclcpp::Duration(msg->points.front().time_from_start).nanoseconds() == 0;
          gripper_received_[id] = true;
          joint_times_[id] = stamp.nanoseconds() == 0 ? node_.now() : stamp;
          if (stamp.nanoseconds() != 0) {joint_stamps_[id] = stamp;}
      }, external_input_options));
  }
  if (direct_groups.size() != robot.modeConfiguration().control_groups.size()) {
    throw std::runtime_error(
        "Robot must expose a follower command channel for every control group");
  }
  clear();
}

std::optional<double> ActionInput::handoffGripper(const ControlGroupConfiguration & group) const
{
  if (group.auxiliary_joints.size() != 1) {return std::nullopt;}
  const auto id = group.id;
  // The controller reference is the current setpoint, not the endpoint of a queued
  // trajectory or the measured opening of a gripper blocked by an object.
  const auto & state = controller_states_[id];
  if (state && state->reference.positions.size() == state->joint_names.size()) {
    rclcpp::Time stamp(0, 0, reset_time_.get_clock_type());
    const auto & names = state->joint_names;
    const auto & name = group.auxiliary_joints.front().joint_name;
    const auto it = std::find(names.begin(), names.end(), name);
    if (it != names.end() && std::count(names.begin(), names.end(), name) == 1 &&
      validStamp(state->header.stamp, reset_time_, stamp) && stamp.nanoseconds() != 0)
    {
      const double value = state->reference.positions[it - names.begin()];
      if (std::isfinite(value)) {return value;}
    }
  }
  // Some simulators do not publish JTC state. Never promote a waypoint to a hold.
  if (immediate_direct_[id] && joint_received_[id] && containsControlGroup(freshGroups(), id)) {
    return robot_.leaderAuxiliaryReference()[id][0];
  }
  return std::nullopt;
}

void ActionInput::publishGrippers(const GroupAuxiliaryPositions & commands)
{
  for (const auto & group : robot_.modeConfiguration().control_groups) {
    const auto & publisher = gripper_outputs_[group.id];
    if (!publisher) {continue;}
    trajectory_msgs::msg::JointTrajectory message;
    message.joint_names = {group.auxiliary_joints.front().joint_name};
    message.points.resize(1);
    message.points.front().positions = {commands.at(group.id)[0]};
    publisher->publish(message);
  }
}

bool ActionInput::validStamp(
  const builtin_interfaces::msg::Time & message, const rclcpp::Time & previous,
  rclcpp::Time & stamp) const
{
  if (message.sec < 0 || message.nanosec >= 1000000000u) {
    RCLCPP_DEBUG_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
      "Command ignored by Cyclo: invalid timestamp");
    return false;
  }
  stamp = rclcpp::Time(message, node_.get_clock()->get_clock_type());
  // Zero means immediate, for compatibility with existing JointTrajectory publishers.
  if (stamp.nanoseconds() == 0) {return true;}
  const double age = (node_.now() - stamp).seconds();
  const bool valid = stamp >= reset_time_ && stamp >= previous && age >= 0.0 && age <= timeout_;
  if (!valid) {
    RCLCPP_DEBUG_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
      "Command ignored by Cyclo: stale, future, or out-of-order timestamp (age=%.3f s)", age);
  }
  return valid;
}

void ActionInput::clear()
{
  std::fill(controller_states_.begin(), controller_states_.end(), nullptr);
  std::fill(immediate_direct_.begin(), immediate_direct_.end(), false);
  std::fill(joint_received_.begin(), joint_received_.end(), false);
  std::fill(pose_received_.begin(), pose_received_.end(), false);
  std::fill(gripper_received_.begin(), gripper_received_.end(), false);
  for (auto & pose : poses_) {
    pose.valid = false;
  }
  reset_time_ = node_.now();
  std::fill(joint_stamps_.begin(), joint_stamps_.end(), reset_time_);
  std::fill(pose_stamps_.begin(), pose_stamps_.end(), reset_time_);
}

void ActionInput::clearGroups(const ControlGroupMask groups)
{
  for (const auto & group : robot_.modeConfiguration().control_groups) {
    if (!containsControlGroup(groups, group.id)) {continue;}
    poses_[group.id].valid = false;
    pose_received_[group.id] = false;
    gripper_received_[group.id] = false;
    pose_stamps_[group.id] = node_.now();
  }
}

void ActionInput::acceptPose(
  const ControlGroupId id, const builtin_interfaces::msg::Time & time,
  const Eigen::Vector3d & position, const Eigen::Quaterniond & rotation,
  const std::string & anchor, const Eigen::Vector3d & elbow)
{
  rclcpp::Time stamp(0, 0, node_.get_clock()->get_clock_type());
  if (!validStamp(time, pose_stamps_[id], stamp)) {return;}
  if (!position.allFinite() || !std::isfinite(rotation.norm()) || rotation.norm() < 1e-9) {
    RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000,
      "Pose command ignored for group %u: non-finite position or invalid quaternion", id);
    return;
  }
  auto & reference = poses_[id];
  reference.pose.translation() = position;
  reference.pose.linear() = rotation.normalized().toRotationMatrix();
  reference.anchor_frame = anchor;
  reference.elbow_direction = elbow;
  reference.valid = true;
  ++reference.sequence;
  pose_received_[id] = true;
  pose_times_[id] = stamp.nanoseconds() == 0 ? node_.now() : stamp;
  if (stamp.nanoseconds() != 0) {pose_stamps_[id] = stamp;}
}

ControlGroupMask ActionInput::freshGroups() const
{
  const bool pose = reference_type_() == "absolute_eef_pose";
  ControlGroupMask result = 0;
  for (const auto & group : robot_.modeConfiguration().control_groups) {
    const auto id = group.id;
    const double age = (node_.now() - (pose ? pose_times_[id] : joint_times_[id])).seconds();
    if ((pose ? pose_received_[id] : joint_received_[id]) && age >= 0.0 && age <= timeout_) {
      result |= controlGroupBit(id);
    }
  }
  return result;
}
}  // namespace cyclo_teleoperation
