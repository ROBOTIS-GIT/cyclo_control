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

#include <gtest/gtest.h>

#include "cyclo_teleoperation/core/fixed_duration_slow_start.hpp"

namespace cyclo_teleoperation
{
TEST(MotionHandoff, MovingPoseReversesContinuouslyAndStopsAtTarget)
{
  JointTrajectoryInterpolator pose;
  const Eigen::Vector2d start(0.5, -0.5), velocity(-1.0, 1.0), target(1.0, -1.0);
  ASSERT_TRUE(pose.start(start, velocity, target, 10.0, 2.0));
  const auto first = pose.sample(10.0);
  EXPECT_TRUE(first.position.isApprox(start));
  EXPECT_TRUE(first.velocity.isApprox(velocity));

  const auto next = pose.sample(10.001);
  EXPECT_LT(next.position[0], start[0]);
  EXPECT_GT(next.velocity[0], velocity[0]);
  EXPECT_LT(next.velocity[0], 0.0);
  EXPECT_GT(pose.sample(11.0).velocity[0], 0.0);
  const auto end = pose.sample(12.0);
  EXPECT_TRUE(end.complete);
  EXPECT_TRUE(end.position.isApprox(target));
  EXPECT_TRUE(end.velocity.isZero());
}

TEST(MotionHandoff, PreemptAgainMidCurveAndRecoverFromRest)
{
  JointTrajectoryInterpolator pose;
  const Eigen::Vector2d start(0.3, -0.2), target(-0.5, 0.3);
  ASSERT_TRUE(pose.start(start, target, 1.0, 2.0));
  EXPECT_TRUE(pose.sample(1.0).velocity.isZero());
  const auto moving = pose.sample(1.5);
  const double h = 1e-5;
  const Eigen::VectorXd derivative =
    (pose.sample(1.5 + h).position - pose.sample(1.5 - h).position) / (2 * h);
  EXPECT_TRUE(moving.velocity.isApprox(derivative, 1e-8));
  ASSERT_TRUE(pose.start(moving.position, moving.velocity, start, 1.5, 2.0));
  EXPECT_TRUE(pose.sample(1.5).position.isApprox(moving.position));
  EXPECT_TRUE(pose.sample(1.5).velocity.isApprox(moving.velocity));
  ASSERT_TRUE(pose.start(start, target, 2.0, 2.0));  // measured rebase after a disconnect
  EXPECT_TRUE(pose.sample(2.0).velocity.isZero());
}

TEST(MotionHandoff, ResumeUsesCurrentValidLeaderAndKeepsFollowingNewSamples)
{
  FixedDurationSlowStart resume;
  const Eigen::Vector2d start(0.5, -0.5), velocity(-1.0, 0.75), leader(1.0, 0.0);
  resume.restart(4, false);
  const auto first = resume.update(start, velocity, leader, 4, 2.0, 10.0);
  EXPECT_TRUE(first.active);
  EXPECT_TRUE(first.position.isApprox(start));
  EXPECT_TRUE(first.velocity.isApprox(velocity));

  const Eigen::Vector2d next_leader(0.9, -0.1);
  const auto mid = resume.update(start, velocity, next_leader, 5, 0.5, 11.0);
  EXPECT_TRUE(mid.position.isApprox((start + next_leader) / 2.0 + 0.25 * velocity));
  EXPECT_DOUBLE_EQ(resume.duration(), 2.0);
  const auto end = resume.update(start, velocity, next_leader, 5, 0.5, 12.0);
  EXPECT_TRUE(end.complete);
  EXPECT_TRUE(end.position.isApprox(next_leader));
  EXPECT_TRUE(end.velocity.isZero());
}

TEST(MotionHandoff, ResumeFromHoldWaitsForFreshSampleAndStartsFromRest)
{
  FixedDurationSlowStart resume;
  const Eigen::Vector2d start(0.5, -0.5), leader(1.0, 0.0);
  resume.restart(4);
  const auto waiting = resume.update(start, leader, 4, 2.0, 10.0);
  EXPECT_TRUE(resume.waitingForCommand());
  EXPECT_TRUE(waiting.position.isApprox(start));
  EXPECT_TRUE(waiting.velocity.isZero());
  const auto first = resume.update(start, leader, 5, 2.0, 10.1);
  EXPECT_TRUE(first.active);
  EXPECT_TRUE(first.velocity.isZero());
}
}  // namespace cyclo_teleoperation
