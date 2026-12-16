// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 Pablo Lopez-Custodio, 2026 Nick Walker

#pragma once

#include <Eigen/Dense>
#include <array>
#include <cstddef>
#include <memory>
#include <vector>

constexpr double PI = 3.14159265358979323846;

enum class Frame : uint8_t {
  EndEffector = 0,  // Hand TCP / panda_hand_tcp
  Flange,  // Link 8 / Flange / panda_link8
  Link7,   // Link 7 / panda_link7
  Link6,   // Link 6 / panda_link6
  Link5,   // Link 5 / panda_link5
  Link4,   // Link 4 / panda_link4
  Link3,   // Link 3 / panda_link3
  Link2,   // Link 2 / panda_link2
  Link1,   // Link 1 / panda_link1

  // Aliases
  EE = EndEffector,
  TCP = EndEffector,
};

/**
 * @brief What a franka_J_ik_* solver writes to its outputs.
 */
enum class Output : uint8_t {
  JacobianOnly = 0,       // Fill Jsols; leave qsols filled with NaN.
  JointsAndJacobian = 1,  // Fill both.
};

/**
 * @brief The joint limits solutions are wrapped into and checked against.
 */
enum class LimitPreset : uint8_t {
  Panda = 0,  // Franka Emika Panda / FER
  FR3,        // Franka Research 3
  Custom,     // SolverTuning::custom_limits
  None,       // no wrapping or limit checks: raw joint angles
};

/**
 * @brief Joint position limits for all 7 Franka joints [rad].
 */
struct JointLimits {
  std::array<double, 7> lower{};
  std::array<double, 7> upper{};
  std::array<double, 7> middle{};

  constexpr JointLimits() = default;
  constexpr JointLimits(const std::array<double, 7>& l,
                        const std::array<double, 7>& u)
      : lower(l), upper(u), middle{0.5 * (l[0] + u[0]), 0.5 * (l[1] + u[1]),
                                   0.5 * (l[2] + u[2]), 0.5 * (l[3] + u[3]),
                                   0.5 * (l[4] + u[4]), 0.5 * (l[5] + u[5]),
                                   0.5 * (l[6] + u[6])} {}
  constexpr JointLimits(const std::array<double, 7>& l,
                        const std::array<double, 7>& u,
                        const std::array<double, 7>& m)
      : lower(l), upper(u), middle(m) {}
};

constexpr JointLimits kPandaJointLimits = {
    {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973},
    {2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973},
    {0.0, 0.0, 0.0, -1.5708, 0.0, 1.8675, 0.0}};

constexpr JointLimits kFr3JointLimits = {
    {-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159},
    {2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159},
    {0.0, 0.0, 0.0, -1.59695, 0.0, 2.5307, 0.0}};

/**
 * @brief Optional solver settings, shared by every entry point.  Each solver
 * uses the subset that applies to it:
 *
 *   q1_sing        every solver
 *   q7_sing        q4, q5, q6 (q7 and swivel parameterise q7 directly)
 *   n_points,
 *   n_fine_search  swivel only
 *   limit_preset,
 *   custom_limits,
 *   check_joint_limits  every solver
 *
 */
struct SolverTuning {
  double q1_sing = PI / 2;  // fallback q1 at a shoulder (type-1) singularity
  // At a type-2 singularity (axis 7 through the shoulder) q4, q5 and q6
  // barely change along the self-motion. The q4, q5 and q6 solvers then
  // return, per arm, the configuration nearest this q7 that holds the locked
  // value exactly, or no rows if the value is out of reach (most are).
  double q7_sing = 0.0;
  unsigned int n_points = 500;     // swivel coarse sweep points, 2..1000
  unsigned int n_fine_search = 3;  // swivel refinement steps, 0..100

  LimitPreset limit_preset = LimitPreset::Panda;
  // Used only under LimitPreset::Custom; must outlive the call.
  const JointLimits* custom_limits = nullptr;
  // false: wrap joints into the limits' range but keep out-of-limit rows.
  bool check_joint_limits = true;
};

// ============================================================================
// Joint-only Inverse Kinematics Solvers
// ============================================================================

/**
 * @brief IK with q4 as free variable.
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-major).
 * @param q4        joint angle of joint 4 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param tuning    [optional] limits and singularity settings; see SolverTuning.
 * @return          number of solutions found.
 */
unsigned int franka_ik_q4(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q4,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});

/**
 * @brief IK with q5 as free variable.
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-major).
 * @param q5        joint angle of joint 5 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param tuning    [optional] limits and singularity settings; see SolverTuning.
 * @return          number of solutions found.
 */
unsigned int franka_ik_q5(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q5,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});

/**
 * @brief IK with q6 as free variable.
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-major).
 * @param q6        joint angle of joint 6 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param tuning    [optional] limits and singularity settings; see SolverTuning.
 * @return          number of solutions found.
 */
unsigned int franka_ik_q6(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q6,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});

/**
 * @brief IK with q7 as free variable.
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-major).
 * @param q7        joint angle of joint 7 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param tuning    [optional] limits and singularity settings; see SolverTuning.
 * @return          number of solutions found.
 */
unsigned int franka_ik_q7(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q7,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});

/**
 * @brief Many franka_ik_q7() solves at once, vectorized across poses.
 * @param n         number of solves.
 * @param r         n positions of frame E with respect to frame O.
 * @param ROE       n rotation matrices of frame E (row-major).
 * @param q7        n joint-7 angles (radians).
 * @param qsols     n solution arrays; qsols[i] receives what
 *                  franka_ik_q7(r[i], ROE[i], q7[i], ...) would, to round-off.
 * @param counts    n solution counts, as franka_ik_q7() returns.
 * @param tuning    [optional] as for franka_ik_q7(); shared by every solve.
 */
void franka_ik_q7_batch(std::size_t n, const std::array<double, 3>* r,
                        const std::array<double, 9>* ROE, const double* q7,
                        std::array<std::array<double, 7>, 8>* qsols,
                        unsigned int* counts, const SolverTuning& tuning = {});

/**
 * @brief franka_ik_q7() for one pose at n values of q7: a sweep of the
 *        self-motion.  As franka_ik_q7_batch() with r and ROE repeated.
 */
void franka_ik_q7_sweep(const std::array<double, 3>& r,
                        const std::array<double, 9>& ROE, std::size_t n,
                        const double* q7,
                        std::array<std::array<double, 7>, 8>* qsols,
                        unsigned int* counts, const SolverTuning& tuning = {});

/**
 * @brief IK with the swivel angle (stereographic SEW) as free variable.
 *
 * Numerical: sweeps joint 7's range with tuning.n_points samples, then
 * refines each root until the arm's swivel matches theta to 1e-10 rad
 * (1e-8 near q5 = +-pi/2 or a straight elbow).
 * Returns up to 4 arms, each followed by its shoulder flip, preferring arms
 * within the joint limits.  A pose can have up to 8 arms at one swivel: the
 * 16-row overload returns them all, and franka_ik_swivel_nearest() the 4
 * nearest a seed.  To solve one pose at many swivel angles, see
 * franka_plan_swivel().
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-major).
 * @param theta     swivel angle in radians (stereographic SEW
 * parameterization).
 * @param qsols     std::array to store 8 solutions.
 * @param tuning    [optional] limits and singularity settings; see SolverTuning.
 * @return          number of solutions found.
 */
unsigned int franka_ik_swivel(const std::array<double, 3>& r,
                              const std::array<double, 9>& ROE,
                              const double theta,
                              std::array<std::array<double, 7>, 8>& qsols,
                              const SolverTuning& tuning = {});

/**
 * @brief franka_ik_swivel() with room for 8 arms (16 rows): every arm found,
 * elbow-up first, then by q7, each followed by its shoulder flip.
 */
unsigned int franka_ik_swivel(const std::array<double, 3>& r,
                              const std::array<double, 9>& ROE,
                              const double theta,
                              std::array<std::array<double, 7>, 16>& qsols,
                              const SolverTuning& tuning = {});

/**
 * @brief The 4 arms at swivel theta nearest a seed configuration, such as
 * the robot's current joints.
 *
 * Solves as the 16-row franka_ik_swivel() does, then keeps the 4 arms with a
 * row nearest q_seed (Euclidean distance in joint space, each difference
 * wrapped to [-pi, pi] when the tuning does not hold the joints to limits),
 * nearest first, each followed by its shoulder flip.  Arms with no row
 * inside the limits come last.  A non-finite seed yields no rows.
 */
unsigned int franka_ik_swivel_nearest(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta, const std::array<double, 7>& q_seed,
    std::array<std::array<double, 7>, 8>& qsols,
    const SolverTuning& tuning = {});

/**
 * @brief A pose's swivel sweep, computed once to solve the pose at many
 *        swivel angles.
 *
 * Most of a franka_ik_swivel() call is a sweep that does not depend on theta.
 * franka_plan_swivel() runs it once; franka_ik_swivel(plan, theta, ...) then
 * returns the same rows, bit for bit, as franka_ik_swivel(r, ROE, theta,
 * ..., tuning), at a fraction of the cost.  Plans are immutable: copies share
 * one, and threads may solve from it concurrently.  A default-constructed
 * plan, or one for an invalid or unreachable pose, yields no rows.
 */
class SwivelPlan {
 public:
  struct Impl;  // opaque; construct plans with franka_plan_swivel()
  SwivelPlan() = default;
  explicit SwivelPlan(std::shared_ptr<const Impl> impl)
      : impl_(std::move(impl)) {}
  const Impl* impl() const { return impl_.get(); }

 private:
  std::shared_ptr<const Impl> impl_;
};

/**
 * @brief Sweeps a pose for franka_ik_swivel(plan, ...).
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E (row-major).
 * @param tuning    [optional] as for franka_ik_swivel(); kept by the plan,
 *                  custom limits included (copied), and used by every solve
 *                  from it.
 */
SwivelPlan franka_plan_swivel(const std::array<double, 3>& r,
                              const std::array<double, 9>& ROE,
                              const SolverTuning& tuning = {});

/**
 * @brief franka_ik_swivel() for a planned pose.
 */
unsigned int franka_ik_swivel(const SwivelPlan& plan, const double theta,
                              std::array<std::array<double, 7>, 8>& qsols);
unsigned int franka_ik_swivel(const SwivelPlan& plan, const double theta,
                              std::array<std::array<double, 7>, 16>& qsols);

/**
 * @brief franka_ik_swivel_nearest() for a planned pose.
 */
unsigned int franka_ik_swivel_nearest(
    const SwivelPlan& plan, const double theta,
    const std::array<double, 7>& q_seed,
    std::array<std::array<double, 7>, 8>& qsols);

// ============================================================================
// Joint + Jacobian Inverse Kinematics Solvers
//
//   output       Output::JointsAndJacobian fills qsols as well as Jsols;
//                Output::JacobianOnly skips the joint angles and leaves qsols
//                NaN.
//   Jacobian_ee  frame the Jacobian is expressed in: EndEffector, Flange or
//                Link6. Any other frame returns 0 solutions.
// ============================================================================

/**
 * @brief IK with q4 as free variable, computing Jacobians and, under
 * Output::JointsAndJacobian, joint angles.
 */
unsigned int franka_J_ik_q4(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q4, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});

/**
 * @brief IK with q5 as free variable, computing Jacobians and, under
 * Output::JointsAndJacobian, joint angles.
 */
unsigned int franka_J_ik_q5(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q5, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});

/**
 * @brief IK with q6 as free variable, computing Jacobians and, under
 * Output::JointsAndJacobian, joint angles.
 */
unsigned int franka_J_ik_q6(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q6, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});

/**
 * @brief IK with q7 as free variable, computing Jacobians and, under
 * Output::JointsAndJacobian, joint angles.
 */
unsigned int franka_J_ik_q7(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q7, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});

/**
 * @brief IK with swivel angle as free variable, computing Jacobians and, under
 * Output::JointsAndJacobian, joint angles.
 */
unsigned int franka_J_ik_swivel(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});
unsigned int franka_J_ik_swivel(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 16>& Jsols,
    std::array<std::array<double, 7>, 16>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});

/**
 * @brief franka_J_ik_swivel() for a planned pose.
 */
unsigned int franka_J_ik_swivel(
    const SwivelPlan& plan, const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector);
unsigned int franka_J_ik_swivel(
    const SwivelPlan& plan, const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 16>& Jsols,
    std::array<std::array<double, 7>, 16>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector);

// ============================================================================
// Kinematics and Jacobian Utilities
// ============================================================================

/**
 * @brief Forward kinematics.
 * @param q         joint angles.
 * @param ee        end-effector frame (defaults to Frame::EndEffector).
 * @return          transformation matrix of ee frame with respect to frame O.
 */
Eigen::Matrix4d franka_fk(const std::array<double, 7>& q,
                          const Frame ee = Frame::EndEffector);

/**
 * @brief Computes the Jacobian given the joint angles.
 * @param q         joint angles.
 * @param ee        [optional] end-effector frame (defaults to
 * Frame::EndEffector).
 * @return          transpose of J: one row per joint, angular then linear.
 */
std::array<std::array<double, 6>, 7> J_from_q(
    const std::array<double, 7>& q, const Frame ee = Frame::EndEffector);

/**
 * @brief Computes the joint angles given a Jacobian and the rotation matrix of
 * the ee frame.
 * @param J         transpose of J.
 * @param R         the rotation matrix of ee frame with respect to frame O.
 * @param ee        [optional] end-effector frame (Frame::EndEffector or
 * Frame::Flange).
 * @return          joint angles q.
 */
std::array<double, 7> J_to_q(const std::array<std::array<double, 6>, 7>& J,
                             const std::array<std::array<double, 3>, 3>& R,
                             const Frame ee = Frame::EndEffector);

/**
 * @brief Calculates the swivel angle given the joint angles q using
 * stereographic SEW.
 * @param q         joint angles.
 * @return          swivel angle theta in radians ([-pi, pi]).
 */
double franka_swivel(const std::array<double, 7>& q);
