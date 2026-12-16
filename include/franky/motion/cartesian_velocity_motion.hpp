#pragma once

#include "franky/motion/cartesian_velocity_waypoint_motion.hpp"

namespace franky {

/**
 * @brief Cartesian velocity motion with a single target velocity.
 */
class CartesianVelocityMotion : public CartesianVelocityWaypointMotion {
 public:
  /**
   * @brief Construct a Cartesian velocity motion.
   *
   * @param target                   The target Cartesian velocity.
   * @param duration                 For how long the target is held after it
   * has been reached. Default is 1s.
   * @param relative_dynamics_factor The relative dynamics factor for this
   * motion. The factor will get multiplied with the robot's global dynamics
   * factor to get the actual dynamics factor for this motion.
   * @param ee_frame                 The end-effector frame for which the target
   * is defined. This is a transformation from the configured end-effector frame
   * to the end-effector frame the target is defined for.
   * @param axes                     The axes of the target twists. End-effector
   * axes turn with the commanded tool orientation throughout the motion.
   */
  explicit CartesianVelocityMotion(
      const RobotVelocity &target, const franka::Duration &duration = franka::Duration(1000),
      const RelativeDynamicsFactor &relative_dynamics_factor = 1.0, const Affine &ee_frame = Affine::Identity(),
      CartesianAxes axes = CartesianAxes::kBase);
};

}  // namespace franky
