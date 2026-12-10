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

#include <cstdint>

#include "cyclo_teleoperation/core/joint_trajectory_interpolator.hpp"

namespace cyclo_teleoperation
{
using FixedDurationSlowStartSample = JointTrajectorySample;

class FixedDurationSlowStart
{
public:
  void reset();
  void restart(
    uint64_t current_sequence, bool wait_for_next_reference = true, bool live_handoff = false);

  FixedDurationSlowStartSample update(
    const Eigen::VectorXd & start_position,
    const Eigen::VectorXd & current_reference,
    uint64_t command_sequence,
    double command_duration,
    double current_time);
  FixedDurationSlowStartSample update(
    const Eigen::VectorXd & start_position,
    const Eigen::VectorXd & start_velocity,
    const Eigen::VectorXd & current_reference,
    uint64_t command_sequence,
    double command_duration,
    double current_time);

  bool waitingForCommand() const {return waiting_for_command_;}
  bool active() const {return active_;}
  double duration() const {return interpolator_.duration();}

private:
  JointTrajectoryInterpolator interpolator_;
  uint64_t last_sequence_ = 0;
  bool waiting_for_command_ = false;
  bool accept_current_reference_ = false;
  bool live_handoff_ = false;
  bool active_ = false;
};
}  // namespace cyclo_teleoperation
