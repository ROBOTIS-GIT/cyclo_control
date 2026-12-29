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
#pragma once
#include <unordered_map>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <control_msgs/msg/joint_trajectory_controller_state.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include "cyclo_teleoperation/core/robot_teleoperation.hpp"

namespace cyclo_teleoperation
{
// Converts shared ROS action inputs into validated per-group references. No robot names,
// joint counts, QP, ROS services or controller implementations are known here.
class ActionInput
{
public:
  ActionInput(
    rclcpp::Node & node, RobotTeleoperation & robot,
    std::function<bool()> enabled, std::function<std::string()> reference_type,
    std::function<std::optional<std::string>()> anchor_frame);
  void clear();
  void clearGroups(ControlGroupMask groups);
  ControlGroupMask freshGroups() const;
  bool hasGripper(ControlGroupId group) const {return gripper_received_.at(group);}
  std::optional<double> handoffGripper(const ControlGroupConfiguration & group) const;
  void publishGrippers(const GroupAuxiliaryPositions & commands);
  const GroupCartesianReferences & cartesianReferences() const {return poses_;}

private:
  bool validStamp(
    const builtin_interfaces::msg::Time & message, const rclcpp::Time & previous,
    rclcpp::Time & stamp) const;
  rclcpp::Node & node_;
  RobotTeleoperation & robot_;
  std::function<bool()> enabled_;
  std::function<std::string()> reference_type_;
  std::function<std::optional<std::string>()> anchor_frame_;
  void acceptPose(
    ControlGroupId id, const builtin_interfaces::msg::Time & time,
    const Eigen::Vector3d & position, const Eigen::Quaterniond & rotation,
    const std::string & anchor, const Eigen::Vector3d & elbow = Eigen::Vector3d::Zero());
  std::vector<rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr>
  gripper_outputs_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr leader_targets_;
  std::string frame_;
  double timeout_;
  GroupCartesianReferences poses_;
  std::vector<bool> joint_received_, pose_received_, gripper_received_;
  std::vector<rclcpp::Time> joint_times_, pose_times_;
  std::vector<rclcpp::Time> joint_stamps_, pose_stamps_;
  rclcpp::Time reset_time_{0, 0, RCL_ROS_TIME};
  std::vector<rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr> joints_;
  std::vector<rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr> pose_inputs_;
  std::vector<JointTrajectoryChannel> direct_channels_;
  using ControllerState = control_msgs::msg::JointTrajectoryControllerState;
  std::vector<rclcpp::Subscription<ControllerState>::SharedPtr> controller_inputs_;
  std::vector<ControllerState::ConstSharedPtr> controller_states_;
  std::vector<bool> immediate_direct_;
  std::vector<rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr>
  direct_inputs_;
};
}  // namespace cyclo_teleoperation
