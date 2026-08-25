#pragma once

#include <franka/control_types.h>
#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/robot.h>
#include <franka/robot_state.h>

#include <chrono>
#include <exception>
#include <future>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "franky/cartesian_state.hpp"
#include "franky/control_signal_type.hpp"
#include "franky/dynamics_limit.hpp"
#include "franky/joint_state.hpp"
#include "franky/kinematics.hpp"
#include "franky/model.hpp"
#include "franky/motion/motion.hpp"
#include "franky/motion/motion_generator.hpp"
#include "franky/relative_dynamics_factor.hpp"
#include "franky/robot_pose.hpp"
#include "franky/robot_state_estimator.hpp"
#include "franky/robot_velocity.hpp"
#include "franky/types.hpp"
#include "franky/util.hpp"
#include "franky/wait_free_triple_buffer.hpp"

namespace franky {

/**
 * @brief Exception thrown when an invalid motion type is used.
 *
 * This exception is thrown when a motion is asynchronously executed and a new
 * motion of a different type is set before the previous one finished.
 */
struct InvalidMotionTypeException : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Exception thrown when a motion is started more than once.
 *
 * Motions maintain internal state, hence they must not be reused. Create a new
 * motion instance for every execution instead.
 */
struct MotionReuseException : std::runtime_error {
  using std::runtime_error::runtime_error;
};

namespace detail {

// Saves the calling thread's scheduling and restores it in restore() or the destructor, whichever comes first.
class ThreadSchedulingGuard {
 public:
  ThreadSchedulingGuard();

  ~ThreadSchedulingGuard();

  ThreadSchedulingGuard(const ThreadSchedulingGuard &) = delete;
  ThreadSchedulingGuard &operator=(const ThreadSchedulingGuard &) = delete;

  void restore() noexcept;

 private:
  int policy_{0};
  int priority_{0};
  bool pending_{false};
};

}  // namespace detail

// The guard is a base, as it has to be constructed before franka::Robot, whose constructor raises the calling
// thread to real-time priority (libfranka >= 0.18). Robot restores it, as all threads the caller starts later
// would inherit it.
/**
 * @brief A class representing a Franka robot.
 *
 * This class extends the franka::Robot class and adds additional functionality
 * to it.
 */
class Robot : private detail::ThreadSchedulingGuard, public franka::Robot {
 public:
  /**
   * @brief Global parameters for the robot.
   */
  struct Params {
    /**
     * @brief Relative dynamics factor for the robot.
     *
     * The maximum velocity, acceleration and jerk of the robot are scaled by
     * the factors specified here. Defaults to 0.05, so that new code starts slowly.
     */
    RelativeDynamicsFactor relative_dynamics_factor{0.05};

    /**
     * @brief Default torque threshold for collision behavior.
     */
    double default_torque_threshold{20.0};

    /**
     * @brief Default force threshold for collision behavior.
     */
    double default_force_threshold{30.0};

    /**
     * @brief Default controller mode for the robot.
     *
     * See libfranka documentation for details.
     */
    franka::ControllerMode controller_mode{franka::ControllerMode::kJointImpedance};

    /**
     * @brief Default realtime configuration for the robot.
     *
     * See libfranka documentation for details.
     */
    franka::RealtimeConfig realtime_config{franka::RealtimeConfig::kEnforce};

    /**
     * @brief Kalman parameter: process noise variance of the position.
     */
    double kalman_q_process_var = 0.0001;

    /**
     * @brief Kalman parameter: process noise variance of the velocity.
     */
    double kalman_dq_process_var = 0.001;

    /**
     * @brief Kalman parameter: process noise variance of the acceleration.
     */
    double kalman_ddq_process_var = 0.1;

    /**
     * @brief Kalman parameter: process noise variance of the control signal.
     */
    double kalman_control_process_var = 1;

    /**
     * @brief Kalman parameter: observation noise variance of measured joint
     * positions.
     */
    double kalman_q_obs_var = 0.01;

    /**
     * @brief Kalman parameter: observation noise variance of measured joint
     * velocities.
     */
    double kalman_dq_obs_var = 0.1;

    /**
     * @brief Kalman parameter: observation noise variance of desired joint
     * positions.
     */
    double kalman_q_d_obs_var = 0.0001;

    /**
     * @brief Kalman parameter: observation noise variance of desired joint
     * velocities.
     */
    double kalman_dq_d_obs_var = 0.0001;

    /**
     * @brief Kalman parameter: observation noise variance of desired joint
     * accelerations.
     */
    double kalman_ddq_d_obs_var = 0.0001;

    /**
     * @brief Kalman parameter: rate of adaptation of the robot state to the
     * desired robot state.
     */
    double kalman_control_adaptation_rate = 0.1;
  };

  /** Number of degrees of freedom of the robot */
  static constexpr size_t degrees_of_freedoms{7};

  /** Control rate of the robot [s] */
  static constexpr double control_rate{0.001};

  /**
   * @param fci_hostname The hostname or IP address of the robot.
   */
  explicit Robot(const std::string &fci_hostname);

  /**
   * @param fci_hostname The hostname or IP address of the robot.
   * @param params The parameters for the robot.
   */
  explicit Robot(const std::string &fci_hostname, const Params &params);

  /**
   * @brief Stop and join any asynchronous motion before destroying the robot.
   *
   * Exceptions raised while stopping or joining are discarded because a
   * destructor cannot report asynchronous control errors safely.
   */
  ~Robot() noexcept;

  using franka::Robot::setCollisionBehavior;

  /**
   * @brief Set the collision behavior of the robot.
   *
   * @param torque_threshold The torque threshold for the collision behavior in
   * Nm.
   * @param force_threshold The force threshold for the collision behavior in N.
   */
  void setCollisionBehavior(const ScalarOrArray<7> &torque_threshold, const ScalarOrArray<6> &force_threshold);

  /**
   * @brief Set the collision behavior of the robot.
   *
   * @param lower_torque_threshold The lower torque threshold for the collision
   * behavior in Nm.
   * @param upper_torque_threshold The upper torque threshold for the collision
   * behavior in Nm.
   * @param lower_force_threshold The lower force threshold for the collision
   * behavior in N.
   * @param upper_force_threshold The upper force threshold for the collision
   * behavior in N.
   */
  void setCollisionBehavior(
      const ScalarOrArray<7> &lower_torque_threshold, const ScalarOrArray<7> &upper_torque_threshold,
      const ScalarOrArray<6> &lower_force_threshold, const ScalarOrArray<6> &upper_force_threshold);

  /**
   * @brief Set the collision behavior of the robot.
   *
   * @param lower_torque_threshold_acceleration The lower torque threshold for
   * the collision behavior in Nm during acceleration.
   * @param upper_torque_threshold_acceleration The upper torque threshold for
   * the collision behavior in Nm during acceleration.
   * @param lower_torque_threshold_nominal The lower torque threshold for the
   * collision behavior in Nm during nominal operation.
   * @param upper_torque_threshold_nominal The upper torque threshold for the
   * collision behavior in Nm during nominal operation.
   * @param lower_force_threshold_acceleration The lower force threshold for the
   * collision behavior in N during acceleration.
   * @param upper_force_threshold_acceleration The upper force threshold for the
   * collision behavior in N during acceleration.
   * @param lower_force_threshold_nominal The lower force threshold for the
   * collision behavior in N during nominal operation.
   * @param upper_force_threshold_nominal The upper force threshold for the
   * collision behavior in N during nominal operation.
   */
  void setCollisionBehavior(
      const ScalarOrArray<7> &lower_torque_threshold_acceleration,
      const ScalarOrArray<7> &upper_torque_threshold_acceleration,
      const ScalarOrArray<7> &lower_torque_threshold_nominal, const ScalarOrArray<7> &upper_torque_threshold_nominal,
      const ScalarOrArray<6> &lower_force_threshold_acceleration,
      const ScalarOrArray<6> &upper_force_threshold_acceleration, const ScalarOrArray<6> &lower_force_threshold_nominal,
      const ScalarOrArray<6> &upper_force_threshold_nominal);

  using franka::Robot::setEE;

  /**
   * @brief Set the transformation from the nominal end effector frame to the end effector
   * frame.
   *
   * Same as franka::Robot::setEE, but takes the transformation as an Affine instead of a
   * column-major 4x4 matrix in a flat array.
   *
   * @param NE_T_EE Pose of the end effector frame EE in the nominal end effector frame NE (in the
   * flange frame F for libfranka < 0.8).
   */
  void setEE(const Affine &NE_T_EE);  // NOLINT(readability-identifier-naming)

  using franka::Robot::setK;

  /**
   * @brief Set the transformation from the end effector frame to the stiffness frame.
   *
   * Same as franka::Robot::setK, but takes the transformation as an Affine instead of a
   * column-major 4x4 matrix in a flat array.
   *
   * @param EE_T_K Pose of the stiffness frame K in the end effector frame EE.
   */
  void setK(const Affine &EE_T_K);  // NOLINT(readability-identifier-naming)

  /**
   * @brief Calls the automatic error recovery of the robot and returns whether
   * the recovery was successful.
   * @return Whether the recovery was successful.
   */
  bool recoverFromErrors();

  /**
   * @brief Returns whether the robot has errors.
   * @return Whether the robot has errors.
   */
  [[nodiscard]] bool hasErrors();

  /**
   * @brief Returns the current pose of the robot.
   * @return The current pose of the robot.
   */
  [[nodiscard]] RobotPose currentPose() { return currentCartesianState().pose(); }

  /**
   * @brief Returns the current cartesian velocity of the robot.
   * @return The current cartesian velocity of the robot.
   */
  [[nodiscard]] RobotVelocity currentCartesianVelocity() { return currentCartesianState().velocity(); }

  /**
   * @brief Returns the current cartesian state of the robot.
   * @return The current cartesian state of the robot.
   */
  [[nodiscard]] CartesianState currentCartesianState() {
    auto s = state();
    return {
        {Affine(Eigen::Matrix4d::Map(s.O_T_EE.data())), ElbowState{s.elbow}}, RobotVelocity(s.O_dP_EE_c, s.delbow_c)};
  }

  /**
   * @brief Returns the current joint state of the robot.
   * @return The current joint state of the robot.
   */
  [[nodiscard]] JointState currentJointState() {
    auto s = state();
    return {s.q, s.dq};
  }

  /**
   * @brief Returns the current joint positions of the robot.
   * @return The current joint positions of the robot.
   */
  [[nodiscard]] Vector7d currentJointPositions() { return currentJointState().position(); }

  /**
   * @brief Returns the current joint velocities of the robot.
   * @return The current joint velocities of the robot.
   */
  [[nodiscard]] Vector7d currentJointVelocities() { return currentJointState().velocity(); }

  /**
   * @brief The (lower, upper) joint position limits of the robot [rad], see kDefaultJointLimits.
   */
  [[nodiscard]] const JointLimits &jointPositionLimits() const { return kDefaultJointLimits; }

  /**
   * @brief Analytical inverse kinematics for a target end-effector pose.
   *
   * Convenience wrapper around franky::inverseKinematics that uses the robot's
   * current flange-to-end-effector transform. See franky/kinematics.hpp.
   *
   * @param O_T_EE           Target pose of the end-effector frame relative to base.
   * @param redundancy_value Value at which @p parameter is held [rad].
   * @param parameter        Which quantity resolves the redundancy.
   * @param options          Joint limits and singularity/solver options.
   * @return The valid joint configurations [rad] (possibly empty).
   */
  [[nodiscard]] std::vector<Vector7d> inverseKinematics(
      const Affine &O_T_EE, double redundancy_value, RedundancyParameter parameter = RedundancyParameter::kQ7,
      const IKOptions &options = {}) {
    return franky::inverseKinematics(O_T_EE, redundancy_value, parameter, state().F_T_EE, options);
  }

  /**
   * @brief Analytical inverse kinematics returning the branch nearest the robot's
   * current configuration.
   *
   * Convenience wrapper around franky::inverseKinematicsNearest that seeds with the
   * robot's current joint positions and uses its current flange-to-end-effector
   * transform. With the default arguments this reaches @p O_T_EE while holding the
   * current arm posture (the current joint 7).
   *
   * @param O_T_EE           Target pose of the end-effector frame relative to base.
   * @param options          Joint limits and singularity/solver options.
   * @param redundancy_value Value at which @p parameter is held [rad], or nullopt to
   *                         hold the current configuration's value.
   * @param parameter        Which quantity resolves the redundancy.
   * @param max_distance     Largest acceptable single-joint move from the current
   *                         configuration [rad], or nullopt to accept any distance.
   * @return The nearest valid configuration [rad], or nullopt if none exists (or none
   *         is within @p max_distance).
   */
  [[nodiscard]] std::optional<Vector7d> inverseKinematicsNearest(
      const Affine &O_T_EE, const IKOptions &options = {}, std::optional<double> redundancy_value = std::nullopt,
      RedundancyParameter parameter = RedundancyParameter::kQ7, std::optional<double> max_distance = std::nullopt) {
    auto s = state();
    return franky::inverseKinematicsNearest(O_T_EE, s.q, s.F_T_EE, options, redundancy_value, parameter, max_distance);
  }

  /**
   * @brief Returns the current state of the robot.
   * @return The current state of the robot.
   */
  [[nodiscard]] RobotState state();

  /**
   * @brief Returns the current global relative dynamics factor of the robot.
   * @return The current relative dynamics factor of the robot.
   */
  [[nodiscard]] RelativeDynamicsFactor relative_dynamics_factor();

  /**
   * @brief Returns the current global relative dynamics factor of the robot (Real-Time safe).
   * @return The current relative dynamics factor of the robot.
   */
  [[nodiscard]] RelativeDynamicsFactor relative_dynamics_factor_rt();

  /**
   * @brief Sets the global relative dynamics factor of the robot.
   * @param relative_dynamics_factor The relative dynamics factor to set.
   */
  void setRelativeDynamicsFactor(const RelativeDynamicsFactor &relative_dynamics_factor);

  /**
   * @brief Whether the robot is currently in control, i.e. a motion is being
   * executed.
   */
  [[nodiscard]] bool is_in_control();

  /**
   * @brief The hostname of the robot.
   */
  [[nodiscard]] std::string fci_hostname() const;

  /**
   * @brief Runs franka::Robot::control at real-time priority.
   *
   * Since version 0.18, libfranka raises the priority of the thread constructing the robot instead of the one
   * running the control loop. Robot undoes the former, so this raises the calling thread for the duration of
   * the control loop.
   *
   * @throw franka::RealtimeException if the priority cannot be raised and realtime_config is kEnforce.
   */
  template <typename... Args>
  void control(Args &&...args) {
    detail::ThreadSchedulingGuard guard;
    setControlThreadPriority();
    franka::Robot::control(std::forward<Args>(args)...);
  }

  /**
   * @brief The type of the current control signal.
   */
  [[nodiscard]] std::optional<ControlSignalType> current_control_signal_type();

  /**
   * @brief The model of the robot.
   *
   * The model is loaded in the constructor, so calling this function does not
   * incur any overhead.
   */
  [[nodiscard]] std::shared_ptr<const Model> model() const { return model_; }

#ifdef FRANKA_0_15
  /**
   * @brief The URDF of the robot model as string.
   *
   */
  [[nodiscard]] std::string model_urdf() const { return model_urdf_; }
#endif

  /**
   * @brief Wait for the current motion to finish. Throw any exceptions that
   * occurred during the motion.
   */
  bool joinMotion() {
    std::unique_lock lock(*control_mutex_);
    return joinMotionUnsafe(lock);
  }

  /**
   * @brief Wait for the current motion to finish with a timeout. Throw any
   * exceptions that occurred during the motion.
   *
   * After the timeout has expired, the function will return false.
   * @param timeout The timeout to wait for the motion to finish.
   * @return Whether the motion finished before the timeout expired.
   */
  template <class Rep, class Period>
  bool joinMotion(const std::chrono::duration<Rep, Period> &timeout) {
    std::unique_lock lock(*control_mutex_);
    return joinMotionUnsafe<Rep, Period>(lock, timeout);
  }

  /**
   * @brief Check whether the robot is still in motion. This function is
   * non-blocking and returns immediately. Throw any exceptions that occurred
   * during the motion.
   * @return True if no motion is running.
   */
  [[nodiscard]]
  bool pollMotion() {
    return joinMotion(std::chrono::milliseconds(0));
  }

  // These helper functions are needed as the implicit template deduction does
  // not work on subclasses of Motion

  /**
   * @brief Execute the given motion
   * @param motion The motion to execute.
   * @param async Whether to execute the motion asynchronously.
   * @param limit_rate True if rate limiting should be activated. False by default.
   *   This could distort your motion!
   * @param cutoff_frequency Cutoff frequency for a first order low-pass filter applied on
   *   the user commanded signal. Set to franka::kMaxCutoffFrequency to disable.
   */
  void move(
      const std::shared_ptr<Motion<franka::CartesianPose>> &motion, bool async = false, bool limit_rate = false,
      double cutoff_frequency = franka::kDefaultCutoffFrequency) {
    moveInternal<franka::CartesianPose>(
        motion,
        [this, limit_rate, cutoff_frequency](const ControlFunc<franka::CartesianPose> &m) {
          control(m, params_.controller_mode, limit_rate, cutoff_frequency);
        },
        async);
  }

  /**
   * @brief Execute the given motion
   * @param motion The motion to execute.
   * @param async Whether to execute the motion asynchronously.
   * @param limit_rate True if rate limiting should be activated. False by default.
   *   This could distort your motion!
   * @param cutoff_frequency Cutoff frequency for a first order low-pass filter applied on
   *   the user commanded signal. Set to franka::kMaxCutoffFrequency to disable.
   */
  void move(
      const std::shared_ptr<Motion<franka::CartesianVelocities>> &motion, bool async = false, bool limit_rate = false,
      double cutoff_frequency = franka::kDefaultCutoffFrequency) {
    moveInternal<franka::CartesianVelocities>(
        motion,
        [this, limit_rate, cutoff_frequency](const ControlFunc<franka::CartesianVelocities> &m) {
          control(m, params_.controller_mode, limit_rate, cutoff_frequency);
        },
        async);
  }

  /**
   * @brief Execute the given motion
   * @param motion The motion to execute.
   * @param async Whether to execute the motion asynchronously.
   * @param limit_rate True if rate limiting should be activated. False by default.
   *   This could distort your motion!
   * @param cutoff_frequency Cutoff frequency for a first order low-pass filter applied on
   *   the user commanded signal. Set to franka::kMaxCutoffFrequency to disable.
   */
  void move(
      const std::shared_ptr<Motion<franka::JointPositions>> &motion, bool async = false, bool limit_rate = false,
      double cutoff_frequency = franka::kDefaultCutoffFrequency) {
    moveInternal<franka::JointPositions>(
        motion,
        [this, limit_rate, cutoff_frequency](const ControlFunc<franka::JointPositions> &m) {
          control(m, params_.controller_mode, limit_rate, cutoff_frequency);
        },
        async);
  }

  /**
   * @brief Execute the given motion
   * @param motion The motion to execute.
   * @param async Whether to execute the motion asynchronously.
   * @param limit_rate True if rate limiting should be activated. False by default.
   *   This could distort your motion!
   * @param cutoff_frequency Cutoff frequency for a first order low-pass filter applied on
   *   the user commanded signal. Set to franka::kMaxCutoffFrequency to disable.
   */
  void move(
      const std::shared_ptr<Motion<franka::JointVelocities>> &motion, bool async = false, bool limit_rate = false,
      double cutoff_frequency = franka::kDefaultCutoffFrequency) {
    moveInternal<franka::JointVelocities>(
        motion,
        [this, limit_rate, cutoff_frequency](const ControlFunc<franka::JointVelocities> &m) {
          control(m, params_.controller_mode, limit_rate, cutoff_frequency);
        },
        async);
  }

  /**
   * @brief Execute the given motion
   * @param motion The motion to execute.
   * @param async Whether to execute the motion asynchronously.
   * @param limit_rate True if rate limiting should be activated. False by default.
   *   This could distort your motion!
   * @param cutoff_frequency Cutoff frequency for a first order low-pass filter applied on
   *   the user commanded signal. Set to franka::kMaxCutoffFrequency to disable.
   */
  void move(
      const std::shared_ptr<Motion<franka::Torques>> &motion, bool async = false, bool limit_rate = false,
      double cutoff_frequency = franka::kDefaultCutoffFrequency) {
    moveInternal<franka::Torques>(
        motion,
        [this, limit_rate, cutoff_frequency](const ControlFunc<franka::Torques> &m) {
          control(m, limit_rate, cutoff_frequency);
        },
        async);
  }

 private:
  std::shared_ptr<const Model> model_;
#ifdef FRANKA_0_15
  std::string model_urdf_;
#endif

  template <typename ControlSignalType>
  using ControlFunc = std::function<ControlSignalType(const franka::RobotState &, franka::Duration)>;
  using MotionGeneratorVariant = std::variant<
      std::nullopt_t, MotionGenerator<franka::Torques>, MotionGenerator<franka::JointVelocities>,
      MotionGenerator<franka::JointPositions>, MotionGenerator<franka::CartesianVelocities>,
      MotionGenerator<franka::CartesianPose>>;

  //! The robot's hostname / IP address
  std::string fci_hostname_;
  Params params_;
  // Written by the real-time thread while in control and by user threads (under
  // control_mutex_) otherwise; control_mutex_ synchronizes the writer handover.
  WaitFreeTripleBuffer<RobotState> state_buffer_;
  // Receipt time paired with the robot timestamp currently in state_buffer_.
  // Only accessed by user threads while control_mutex_ is held.
  std::chrono::steady_clock::time_point state_received_at_;
  std::shared_ptr<std::mutex> control_mutex_;
  std::condition_variable control_finished_condition_;
  std::exception_ptr control_exception_;
  std::thread control_thread_;
  MotionGeneratorVariant motion_generator_{std::nullopt};
  bool motion_generator_running_{false};
  WaitFreeTripleBuffer<RelativeDynamicsFactor> relative_dynamics_factor_handle_;

  [[nodiscard]] bool is_in_control_unsafe() const;

  void setControlThreadPriority() const;

 public:
  // IMPORTANT: this has to come after control_mutex_ as otherwise
  // control_mutex_ will be uninitialized when passed to the constructor of the
  // DynamicsLimit class Limits provided by Franka for the FR3:
  // https://frankaemika.github.io/docs/control_parameters.html
  // clang-format off
  /**
   * @brief Translational velocity limit [m/s].
   */
  DynamicsLimit<double> translation_velocity_limit;

  /**
 * @brief Rotational velocity limit [rad/s].
 */
  DynamicsLimit<double> rotation_velocity_limit;

  /**
   * @brief Elbow velocity limit [rad/s].
   */
  DynamicsLimit<double> elbow_velocity_limit;

  /**
   * @brief Translational acceleration limit [m/s²].
   */
  DynamicsLimit<double> translation_acceleration_limit;

  /**
   * @brief Rotational acceleration limit [rad/s²].
   */
  DynamicsLimit<double> rotation_acceleration_limit;

  /**
   * @brief Elbow acceleration limit [rad/s²].
   */
  DynamicsLimit<double> elbow_acceleration_limit;

  /**
   * @brief Translational jerk limit [m/s³].
   */
  DynamicsLimit<double> translation_jerk_limit;

  /**
   * @brief Rotational jerk limit [rad/s³].
   */
  DynamicsLimit<double> rotation_jerk_limit;

  /**
   * @brief Elbow jerk limit [rad/s³].
   */
  DynamicsLimit<double> elbow_jerk_limit;

  /**
   * @brief Joint velocity limit [rad/s].
   */
  DynamicsLimit<Vector7d> joint_velocity_limit;

  /**
   * @brief Joint acceleration limit [rad/s²].
   */
  DynamicsLimit<Vector7d> joint_acceleration_limit;

  /**
   * @brief Joint jerk limit [rad/s³].
   */
  DynamicsLimit<Vector7d> joint_jerk_limit;

  // clang-format on

 private:
  template <class Rep = long, class Period = std::ratio<1>>
  bool joinMotionUnsafe(
      std::unique_lock<std::mutex> &lock,
      const std::optional<std::chrono::duration<Rep, Period>> &timeout = std::nullopt) {
    while (motion_generator_running_) {
      if (timeout.has_value()) {
        if (control_finished_condition_.wait_for(lock, timeout.value()) == std::cv_status::timeout) {
          return false;
        }
      } else {
        control_finished_condition_.wait(lock);
      }
    }
    if (control_thread_.joinable()) control_thread_.join();
    if (control_exception_ != nullptr) {
      auto control_exception = control_exception_;
      control_exception_ = nullptr;
      std::rethrow_exception(control_exception);
    }
    return true;
  }

  template <typename ControlSignalType>
  void moveInternal(
      const std::shared_ptr<Motion<ControlSignalType>> &motion,
      const std::function<void(const ControlFunc<ControlSignalType> &)> &control_func_executor, bool async) {
    if (motion == nullptr) {
      throw std::invalid_argument("The motion must not be null.");
    }
    // Fail-fast check in the user thread; the authoritative lock-free check is in Motion::init.
    if (motion->has_started()) {
      throw MotionReuseException(
          "This motion object has already been started before. Motions cannot be reused; create a new motion "
          "instance instead.");
    }
    {  // Do not remove brace, it is needed to scope the lock
      std::unique_lock lock(*control_mutex_);
      if (is_in_control_unsafe() && motion_generator_running_) {
        if (!std::holds_alternative<MotionGenerator<ControlSignalType>>(motion_generator_)) {
          throw InvalidMotionTypeException(
              "The type of motion cannot change during runtime. Please ensure "
              "that the "
              "previous motion finished before using a new type of motion.");
        }
        std::get<MotionGenerator<ControlSignalType>>(motion_generator_).updateMotion(motion);
      } else {
        joinMotionUnsafe(lock);

        motion_generator_.emplace<MotionGenerator<ControlSignalType>>(this, motion);
        auto motion_generator = &std::get<MotionGenerator<ControlSignalType>>(motion_generator_);
        motion_generator->registerUpdateCallback(
            [this](const RobotState &robot_state, franka::Duration duration, franka::Duration time) {
              // Runs in the real-time control thread, which must not take the buffer mutexes.
              state_buffer_.setUnsafe(robot_state);
            });
        motion_generator_running_ = true;
        control_thread_ = std::thread([this, control_func_executor, motion_generator]() {
          try {
            bool done = false;
            RobotStateEstimator robot_state_estimator(
                params_.kalman_q_process_var,
                params_.kalman_dq_process_var,
                params_.kalman_ddq_process_var,
                params_.kalman_control_process_var,
                params_.kalman_q_obs_var,
                params_.kalman_dq_obs_var,
                params_.kalman_q_d_obs_var,
                params_.kalman_dq_d_obs_var,
                params_.kalman_ddq_d_obs_var,
                params_.kalman_control_adaptation_rate);
            while (!done) {
              control_func_executor(
                  [this, motion_generator, &robot_state_estimator](const franka::RobotState &rs, franka::Duration d) {
                    return (*motion_generator)(robot_state_estimator.update(rs, *model_), d);
                  });
              std::unique_lock lock(*control_mutex_);

              // This code is just for the case that a new motion is set just
              // after the old one terminates. If this happens, we need to
              // continue with this motion, unless an exception occurs.
              done = !motion_generator->has_new_motion();
              if (motion_generator->has_new_motion()) {
                motion_generator->resetTimeUnsafe();
              } else {
                done = true;
                motion_generator_running_ = false;
                control_finished_condition_.notify_all();
              }
            }
          } catch (...) {
            std::unique_lock lock(*control_mutex_);
            control_exception_ = std::current_exception();
            motion_generator_running_ = false;
            control_finished_condition_.notify_all();
          }
        });
      }
    }
    if (!async) joinMotion();
  }
};

}  // namespace franky
