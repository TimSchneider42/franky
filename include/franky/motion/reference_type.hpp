#pragma once

namespace franky {

/**
 * @brief Enum class for reference types.
 *
 * This enum class defines the reference types for motions (absolute or
 * relative).
 */
enum class ReferenceType {
  /** The target is given in the robot's base frame (or as absolute joint positions). */
  kAbsolute,
  /** The target is given relative to the robot's state when the motion starts. */
  kRelative
};

/**
 * @brief Axes in which Cartesian offsets and velocities are expressed.
 *
 * A pure rotation leaves the controlled point's target position unchanged.
 * End-effector axes include the ee_frame rotation. Relative offsets and their
 * target velocities use the tool orientation at the start of the offset.
 * In velocity control, end-effector axes turn with the commanded tool orientation.
 */
enum class CartesianAxes {
  /** Axes fixed to the robot base. */
  kBase,
  /** Axes of the controlled end-effector frame at the pose the target is measured from. */
  kEndEffector
};

}  // namespace franky
