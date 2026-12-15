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

#include "cyclo_teleoperation/core/joint_trajectory_interpolator.hpp"

#include <algorithm>
#include <cmath>

namespace cyclo_teleoperation
{
namespace
{
constexpr double kMaxBrakeTime = 0.12;  // seconds
constexpr double kMaxLiveHandoffCoast = 0.05;  // radians, reference displacement
}

void JointTrajectoryInterpolator::reset()
{
  start_position_.resize(0);
  start_velocity_.resize(0);
  brake_times_.resize(0);
  target_position_.resize(0);
  start_time_ = 0.0;
  duration_ = 0.0;
  active_ = false;
}

bool JointTrajectoryInterpolator::start(
  const Eigen::VectorXd & start_position,
  const Eigen::VectorXd & target_position,
  const double start_time,
  const double duration)
{
  return start(
    start_position, Eigen::VectorXd::Zero(start_position.size()), target_position,
    start_time, duration);
}

bool JointTrajectoryInterpolator::start(
  const Eigen::VectorXd & start_position,
  const Eigen::VectorXd & start_velocity,
  const Eigen::VectorXd & target_position,
  const double start_time,
  const double duration)
{
  if (
    start_position.size() != start_velocity.size() || !start_velocity.allFinite() ||
    start_position.size() == 0 || start_position.size() != target_position.size() ||
    !start_position.allFinite() || !target_position.allFinite() ||
    !std::isfinite(start_time) || !std::isfinite(duration) || duration <= 0.0)
  {
    reset();
    return false;
  }
  start_position_ = start_position;
  start_velocity_ = start_velocity;
  brake_times_.resize(0);
  target_position_ = target_position;
  start_time_ = start_time;
  duration_ = duration;
  active_ = true;
  return true;
}

bool JointTrajectoryInterpolator::startFixedPose(
  const Eigen::VectorXd & position, const Eigen::VectorXd & velocity,
  const Eigen::VectorXd & target, double now, double duration, double timeout)
{
  if (!start(position, velocity, target, now, duration)) {
    return false;
  }
  // Reference shaping, not a claim about hardware acceleration limits.
  constexpr double kReturnAcceleration = 2.0;  // rad/s^2, after braking
  brake_times_.setZero(position.size());
  double previous;
  do {
    previous = duration_;
    for (Eigen::Index i = 0; i < velocity.size(); ++i) {
      const double v = velocity[i];
      const double delta = target[i] - position[i];
      // A stationary-endpoint cubic is monotone for 0 <= T*v/delta <= 3.
      if (v == 0.0 || brake_times_[i] > 0.0 ||
        (v * delta > 0.0 && std::abs(v) * duration_ <= 3.0 * std::abs(delta)))
      {
        continue;
      }
      // The original cubic first reaches zero velocity at T/(3 - 6*delta/(v*T)).
      // Until that point its velocity is v*(1-t/T)*(1-t/turn), so its excursion
      // is at least |v|*turn/3. Our brake travels only |v|*brake/2.
      const double ratio = (delta / v) / duration;
      // Compare with the requested duration, even if another joint needs longer.
      // If the original curve was monotone, do not brake beyond its endpoint.
      const double excursion_budget = ratio >= 1.0 / 3.0 ? 2.0 * (delta / v) :
        0.5 * duration / (3.0 - 6.0 * ratio);
      const double brake = std::min({kMaxBrakeTime, excursion_budget,
            1.5 * std::abs(v) / kReturnAcceleration});
      brake_times_[i] = brake;
      // Quintic smoothstep has peak absolute second derivative 10/sqrt(3).
      const double travel = std::abs(delta - 0.5 * v * brake);
      duration_ = std::max(duration_, brake +
          std::sqrt((10.0 / std::sqrt(3.0)) * travel / kReturnAcceleration));
    }
  } while (duration_ > previous && duration_ <= timeout);
  if (!std::isfinite(duration_) || !std::isfinite(timeout) || duration_ > timeout) {
    reset();
    return false;
  }
  return true;
}

bool JointTrajectoryInterpolator::startLiveHandoff(
  const Eigen::VectorXd & position, const Eigen::VectorXd & velocity,
  const Eigen::VectorXd & target, const double now, const double duration)
{
  // Brake independently of the moving target, and leave the rest of the original
  // slow-start duration for following it. No old-velocity term survives braking.
  const double brake = std::min(kMaxBrakeTime, duration / 6.0);
  if (!start(position, velocity, target, now, duration)) {
    return false;
  }
  brake_times_.setZero(velocity.size());
  for (Eigen::Index i = 0; i < velocity.size(); ++i) {
    if (velocity[i] != 0.0) {
      // Integral of the braking curve is half the initial velocity times its duration.
      brake_times_[i] = std::min(brake, 2.0 * kMaxLiveHandoffCoast / std::abs(velocity[i]));
    }
  }
  return true;
}

JointTrajectorySample JointTrajectoryInterpolator::sample(const double current_time) const
{
  return sample(current_time, target_position_);
}

JointTrajectorySample JointTrajectoryInterpolator::sample(
  const double current_time, const Eigen::VectorXd & target) const
{
  JointTrajectorySample result;
  if (!active_ || !std::isfinite(current_time) ||
    target.size() != start_position_.size() || !target.allFinite())
  {
    return result;
  }
  const double elapsed = std::max(0.0, current_time - start_time_);
  const double u = std::clamp(elapsed / duration_, 0.0, 1.0);
  if (u >= 1.0) {
    result.position = target;
    result.velocity.setZero(target.size());
    result.complete = true;
    return result;
  }
  // Cubic Hermite for axes that do not need a separate braking phase.
  const double remaining_fraction = 1.0 - u;
  const auto displacement = target - start_position_;
  result.position = start_position_ + u * u * (3.0 - 2.0 * u) * displacement +
    duration_ * u * remaining_fraction * remaining_fraction * start_velocity_;
  result.velocity = (6.0 * u * remaining_fraction / duration_) * displacement +
    remaining_fraction * (1.0 - 3.0 * u) * start_velocity_;
  result.active = true;

  for (Eigen::Index i = 0; i < brake_times_.size(); ++i) {
    const double brake = brake_times_[i];
    if (brake == 0.0) {continue;}
    const double v = start_velocity_[i];
    if (elapsed < brake) {
      const double s = elapsed / brake;
      // Integrate v * (1 - smoothstep(s)); acceleration is zero at both ends.
      result.position[i] = start_position_[i] + v * elapsed * (1.0 - s * s * (1.0 - 0.5 * s));
      result.velocity[i] = v * (1.0 - s) * (1.0 - s) * (1.0 + 2.0 * s);
    } else {
      const double stop = start_position_[i] + 0.5 * v * brake;
      const double delta = target[i] - stop;
      const double remaining = duration_ - brake;
      const double s = (elapsed - brake) / remaining;
      result.position[i] = stop + delta * s * s * s * (10.0 + s * (6.0 * s - 15.0));
      result.velocity[i] = delta * 30.0 * s * s * (1.0 - s) * (1.0 - s) / remaining;
    }
  }
  return result;
}

void applyJointTrajectoryTracking(
  const ControlGroupConfiguration & group,
  const JointTrajectorySample & sample,
  const Eigen::VectorXd & current_position,
  const double kp,
  const double tracking_weight,
  ModeOutput & output)
{
  if (
    sample.position.size() != static_cast<Eigen::Index>(group.follower_joint_indices.size()) ||
    sample.velocity.size() != sample.position.size())
  {
    return;
  }
  for (size_t i = 0; i < group.follower_joint_indices.size(); ++i) {
    const int index = group.follower_joint_indices[i];
    output.desired_joint_velocity[index] = sample.velocity[i] +
      kp * (sample.position[i] - current_position[index]);
    output.joint_tracking_weight[index] = tracking_weight;
  }
}
}  // namespace cyclo_teleoperation
