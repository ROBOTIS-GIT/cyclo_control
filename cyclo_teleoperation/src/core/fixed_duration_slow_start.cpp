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

#include "cyclo_teleoperation/core/fixed_duration_slow_start.hpp"

#include <algorithm>
#include <cmath>

namespace cyclo_teleoperation
{
namespace
{
constexpr double kDurationEpsilon = 1e-6;
constexpr double kMinimumMovingHandoffDuration = 0.12;
}

void FixedDurationSlowStart::reset()
{
  interpolator_.reset();
  last_sequence_ = 0;
  waiting_for_command_ = false;
  accept_current_reference_ = false;
  live_handoff_ = false;
  active_ = false;
}

void FixedDurationSlowStart::restart(
  const uint64_t current_sequence, const bool wait_for_next_reference, const bool live_handoff)
{
  reset();
  last_sequence_ = current_sequence;
  waiting_for_command_ = true;
  accept_current_reference_ = !wait_for_next_reference;
  live_handoff_ = live_handoff;
}

FixedDurationSlowStartSample FixedDurationSlowStart::update(
  const Eigen::VectorXd & start_position,
  const Eigen::VectorXd & current_reference,
  const uint64_t command_sequence,
  const double command_duration,
  const double current_time)
{
  return update(
    start_position, Eigen::VectorXd::Zero(start_position.size()), current_reference,
    command_sequence, command_duration, current_time);
}

FixedDurationSlowStartSample FixedDurationSlowStart::update(
  const Eigen::VectorXd & start_position,
  const Eigen::VectorXd & start_velocity,
  const Eigen::VectorXd & current_reference,
  const uint64_t command_sequence,
  const double command_duration,
  const double current_time)
{
  FixedDurationSlowStartSample sample;
  if (
    start_position.size() == 0 || start_position.size() != current_reference.size() ||
    start_position.size() != start_velocity.size() || !start_velocity.allFinite() ||
    !start_position.allFinite() || !current_reference.allFinite() ||
    !std::isfinite(command_duration) || command_duration < 0.0 ||
    !std::isfinite(current_time))
  {
    return sample;
  }

  if (waiting_for_command_ && (accept_current_reference_ || command_sequence != last_sequence_)) {
    last_sequence_ = command_sequence;
    waiting_for_command_ = false;
    accept_current_reference_ = false;
    if (live_handoff_ && !start_velocity.isZero(kDurationEpsilon)) {
      active_ = interpolator_.startLiveHandoff(
        start_position, start_velocity, current_reference, current_time,
        std::max(command_duration, kMinimumMovingHandoffDuration));
    } else if (command_duration > kDurationEpsilon) {
      // Ordinary enable can run collision avoidance while waiting for a fresh command.
      // That correction is not motion to inherit for the full slow-start duration.
      active_ = interpolator_.start(
        start_position, Eigen::VectorXd::Zero(start_position.size()),
        current_reference, current_time, command_duration);
    }
  } else if (!waiting_for_command_ && command_sequence != last_sequence_) {
    last_sequence_ = command_sequence;
  }

  if (waiting_for_command_) {
    sample.position = start_position;
    sample.velocity.setZero(start_position.size());
    return sample;
  }

  if (!active_) {
    sample.position = current_reference;
    sample.velocity.setZero(current_reference.size());
    sample.complete = true;
    return sample;
  }

  sample = interpolator_.sample(current_time, current_reference);
  active_ = sample.active;
  return sample;
}
}  // namespace cyclo_teleoperation
