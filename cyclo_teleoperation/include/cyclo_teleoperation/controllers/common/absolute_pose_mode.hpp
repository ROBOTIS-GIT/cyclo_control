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

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <string>
#include <unordered_map>
#include <vector>

#include "cyclo_teleoperation/core/controller_constraints.hpp"
#include "cyclo_teleoperation/core/joint_trajectory_interpolator.hpp"
#include "cyclo_teleoperation/core/teleoperation_mode.hpp"

namespace cyclo_teleoperation::controllers::common
{
class AbsolutePoseMode : public TeleoperationMode
{
public:
  bool configure(
    rclcpp::Node & node,
    const std::string & parameter_prefix,
    const ModeConfiguration & configuration) override;
  bool activate(const ModeContext & context) override;
  void onGroupsEnabled(
    ControlGroupMask groups, const ModeContext & context) override;
  bool update(const ModeContext & context, ModeOutput & output) override;

private:
  struct Entry
  {
    JointTrajectoryInterpolator trajectory;
    Eigen::Affine3d start = Eigen::Affine3d::Identity();
    Eigen::Affine3d anchor = Eigen::Affine3d::Identity();
    std::vector<bool> returning;
    bool recovered = false;
    bool settled = false;
    double free_time = 0.0;
    double speed_cap = 0.6;
    double acceleration_cap = 3.0;
    Eigen::VectorXd previous_velocity;
    double start_time = 0.0;
  };

  bool prepareEntry(
    const ControlGroupConfiguration & group, const ModeContext & context, Entry & entry);
  bool applyEntry(
    const ControlGroupConfiguration & group, const ModeContext & context,
    Eigen::Affine3d & goal, ModeOutput & output);
  void trackSwivel(
    const ControlGroupConfiguration & group, const ModeContext & context, ModeOutput & output);

  Eigen::Matrix<double, 6, 1> desiredVelocity(
    const Eigen::Affine3d & current,
    const Eigen::Affine3d & goal) const;

  ModeConfiguration configuration_;
  ControllerConstraints constraints_;
  std::unordered_map<ControlGroupId, Entry> entries_;
  std::unordered_map<ControlGroupId, double> swivel_ramp_;
  Eigen::VectorXd lower_, upper_;
  bool relative_ = false;
  rclcpp::Logger logger_{rclcpp::get_logger("absolute_pose_mode")};
  double kp_position_ = 50.0;
  double kp_orientation_ = 50.0;
  double weight_position_ = 10.0;
  double weight_orientation_ = 1.0;
};
}  // namespace cyclo_teleoperation::controllers::common
