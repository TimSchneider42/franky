#include "franky/motion/cartesian_velocity_waypoint_motion.hpp"

#include <ruckig/ruckig.hpp>
#include <utility>

#include "franky/cartesian_state.hpp"
#include "franky/robot.hpp"
#include "franky/util.hpp"

namespace franky {

CartesianVelocityWaypointMotion::CartesianVelocityWaypointMotion(
    const std::vector<VelocityWaypoint<RobotVelocity>> &waypoints,
    const RelativeDynamicsFactor &relative_dynamics_factor, Affine ee_frame, CartesianAxes axes)
    : VelocityWaypointMotion(waypoints, relative_dynamics_factor), ee_frame_(std::move(ee_frame)), axes_(axes) {}

void CartesianVelocityWaypointMotion::checkWaypoint(const VelocityWaypoint<RobotVelocity> &waypoint) const {
  auto [vel_lim, acc_lim, jerk_lim] = getAbsoluteInputLimits();
  if ((waypoint.target.vector_repr().array().abs() > vel_lim.array()).any()) {
    std::stringstream ss;
    ss << "Waypoint velocity " << waypoint.target.vector_repr() << " exceeds maximum velocity " << vel_lim << ".";
    throw std::runtime_error(ss.str());
  }
}

void CartesianVelocityWaypointMotion::initWaypointMotion(
    const RobotState &robot_state, const std::optional<franka::CartesianVelocities> &previous_command,
    ruckig::InputParameter<7> &input_parameter) {
  RobotVelocity current_velocity;
  if (previous_command.has_value()) {
    current_velocity = RobotVelocity(previous_command.value()).withElbowVelocity(robot_state.delbow_c);
  } else {
    current_velocity = RobotVelocity(robot_state.O_dP_EE_c, robot_state.delbow_c);
  }
  const auto [velocity, acceleration] = plannerState(robot_state, current_velocity);
  input_parameter.current_position = toStdD<7>(velocity);
  input_parameter.current_velocity = toStdD<7>(acceleration);
  input_parameter.current_acceleration = toStdD<7>(Vector7d::Zero());

  if (previous_command.has_value() && previous_command->hasElbow())
    last_elbow_pos_ = previous_command.value().elbow[0];
  else
    last_elbow_pos_ = robot_state.elbow_c.joint_3_pos();
  last_elbow_vel_ = robot_state.delbow_c;
}

franka::CartesianVelocities CartesianVelocityWaypointMotion::getControlSignal(
    const RobotState &robot_state, const franka::Duration &time_step,
    const std::optional<franka::CartesianVelocities> &previous_command,
    const ruckig::InputParameter<7> &input_parameter) {
  auto has_elbow = input_parameter.enabled[6];
  RobotVelocity target_vel(toEigenD<7>(input_parameter.current_position));
  if (axes_ == CartesianAxes::kEndEffector) {
    target_vel = target_vel.transform(robot_state.O_T_EE_c.linear() * ee_frame_.linear());
  }
  // Convert the ee_frame twist to the configured EE using its current commanded orientation.
  const Eigen::Vector3d frame_to_ee_world = -robot_state.O_T_EE_c.linear() * ee_frame_.translation();
  target_vel = target_vel.changeEndEffectorFrame(frame_to_ee_world);
  if (has_elbow) {
    auto time_step_s = time_step.toSec();
    auto current_elbow_vel = input_parameter.current_position[6];
    auto current_elbow_acc = input_parameter.current_velocity[6];
    auto current_elbow_pos = last_elbow_pos_;
    if (time_step_s > 0.0) {
      auto last_elbow_acc = 2 * (current_elbow_vel - last_elbow_vel_) / time_step_s - current_elbow_acc;
      auto elbow_jerk = (current_elbow_acc - last_elbow_acc) / time_step_s;
      current_elbow_pos += current_elbow_vel * time_step_s - 0.5 * current_elbow_acc * std::pow(time_step_s, 2) +
                           1.0 / 6.0 * elbow_jerk * std::pow(time_step_s, 3);
    }

    // Even on libfranka's zero-period first callback, retain the velocity that
    // was actually emitted as the reconstruction baseline for the next tick.
    last_elbow_vel_ = current_elbow_vel;
    last_elbow_pos_ = current_elbow_pos;
    auto current_elbow_flip = robot_state.elbow.joint_4_flip();
    if (previous_command.has_value() && previous_command->hasElbow()) {
      current_elbow_flip = static_cast<FlipDirection>(previous_command->elbow[1]);
    }
    ElbowState elbow_state(current_elbow_pos, current_elbow_flip);
    return target_vel.as_franka_velocity(elbow_state);
  }
  return target_vel.as_franka_velocity();
}

void CartesianVelocityWaypointMotion::setNewWaypoint(
    const RobotState &robot_state, const std::optional<franka::CartesianVelocities> &previous_command,
    const VelocityWaypoint<RobotVelocity> &new_waypoint, ruckig::InputParameter<7> &input_parameter) {
  input_parameter.target_position = toStdD<7>(new_waypoint.target.vector_repr());
  input_parameter.target_velocity = toStdD<7>(Vector7d::Zero());
  const bool had_elbow = input_parameter.enabled[6];
  const bool has_elbow = new_waypoint.target.elbow_velocity().has_value();
  if (has_elbow && !had_elbow) {
    input_parameter.current_position[6] = robot_state.delbow_c;
    input_parameter.current_velocity[6] = robot_state.ddelbow_c;
    input_parameter.current_acceleration[6] = 0.0;
    last_elbow_pos_ = robot_state.elbow_c.joint_3_pos();
    last_elbow_vel_ = robot_state.delbow_c;
  }
  input_parameter.enabled = {true, true, true, true, true, true, has_elbow};
  if (!has_elbow) {
    input_parameter.current_position[6] = 0.0;
    input_parameter.current_velocity[6] = 0.0;
    input_parameter.current_acceleration[6] = 0.0;
    input_parameter.target_position[6] = 0.0;
    input_parameter.target_velocity[6] = 0.0;
    input_parameter.target_acceleration[6] = 0.0;
  }
}

std::tuple<Vector7d, Vector7d, Vector7d> CartesianVelocityWaypointMotion::getAbsoluteInputLimits() const {
  const auto r = robot();
  return {
      vec_cart_rot_elbow(
          r->translation_velocity_limit.get_rt(),
          r->rotation_velocity_limit.get_rt(),
          r->elbow_velocity_limit.get_rt()),
      vec_cart_rot_elbow(
          r->translation_acceleration_limit.get_rt(),
          r->rotation_acceleration_limit.get_rt(),
          r->elbow_acceleration_limit.get_rt()),
      vec_cart_rot_elbow(
          r->translation_jerk_limit.get_rt(), r->rotation_jerk_limit.get_rt(), r->elbow_jerk_limit.get_rt())};
}

std::tuple<Vector7d, Vector7d, Vector7d> CartesianVelocityWaypointMotion::getDesiredState(
    const RobotState &robot_state) const {
  const auto [velocity, acceleration] =
      plannerState(robot_state, RobotVelocity(robot_state.O_dP_EE_d, robot_state.delbow_c));
  return {velocity, acceleration, Vector7d::Zero()};
}

std::pair<Vector7d, Vector7d> CartesianVelocityWaypointMotion::plannerState(
    const RobotState &state, const RobotVelocity &velocity) const {
  const Eigen::Vector3d offset = state.O_T_EE_c.linear() * ee_frame_.translation();
  auto tool_velocity = velocity.changeEndEffectorFrame(offset);
  auto acceleration = state.O_ddP_EE_c;
  if (axes_ == CartesianAxes::kEndEffector) {
    const Eigen::Matrix3d base_to_tool = (state.O_T_EE_c.linear() * ee_frame_.linear()).transpose();
    const auto twist = velocity.end_effector_twist();
    const auto alpha = acceleration.angular_acceleration();
    // Differentiate R^T (v + omega x offset). The centripetal terms cancel.
    const Eigen::Vector3d linear = acceleration.linear_acceleration() + alpha.cross(offset) -
                                   twist.angular_velocity().cross(twist.linear_velocity());
    acceleration = TwistAcceleration(base_to_tool * linear, base_to_tool * alpha);
    tool_velocity = tool_velocity.transform(base_to_tool);
  }
  return {tool_velocity.vector_repr(), (Vector7d() << acceleration.vector_repr(), state.ddelbow_c).finished()};
}

}  // namespace franky
