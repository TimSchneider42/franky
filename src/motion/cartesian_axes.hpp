#pragma once

#include <optional>
#include <stdexcept>

#include "franky/motion/reference_type.hpp"
#include "franky/types.hpp"

namespace franky::detail {

inline void validateAxes(const std::optional<CartesianAxes> &axes, bool has_relative_target) {
  if (axes.has_value() && !has_relative_target) {
    throw std::invalid_argument("axes only applies to relative targets. Absolute targets always use the base axes.");
  }
}

inline Affine applyCartesianOffset(const Affine &start, const Affine &offset, std::optional<CartesianAxes> axes) {
  if (axes.value_or(CartesianAxes::kEndEffector) == CartesianAxes::kEndEffector) return start * offset;

  // Rotate about the controlled point, leaving its position independent of the rotation.
  Affine target = Affine::Identity();
  target.translation() = start.translation() + offset.translation();
  target.linear() = offset.linear() * start.linear();
  return target;
}

}  // namespace franky::detail
