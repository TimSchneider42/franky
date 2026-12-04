#include <pybind11/functional.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <mutex>

#include "docstrings.hpp"
#include "franky.hpp"
#include "sequential_executor.hpp"

namespace py = pybind11;
using namespace pybind11::literals;  // to bring in the '_a' literal
using namespace franky;

namespace {

// Intentionally leaked: the queues can own Python objects, so a static destructor would release
// them after Py_Finalize(). Created on first use, as both worker
// threads are pure overhead for a process that never registers a callback. The mutex is needed on
// free-threaded Python; the control thread only uses the pointers captured at registration.
std::mutex executor_mutex;
SequentialExecutor *executor_instance = nullptr;

SequentialExecutor &callbackExecutor() {
  const std::lock_guard lock(executor_mutex);
  if (executor_instance == nullptr) executor_instance = new SequentialExecutor();
  return *executor_instance;
}

void shutdownCallbackExecutor() {
  SequentialExecutor *executor;
  {
    const std::lock_guard lock(executor_mutex);
    executor = executor_instance;
    executor_instance = nullptr;
  }
  if (executor == nullptr) return;
  {
    // The executor thread may be inside a Python callback, or about to acquire the GIL to destroy
    // one, and can only finish if we let go of the GIL while joining it.
    py::gil_scoped_release release;
    executor->shutdown();
  }
  executor->clearPending();
}

}  // namespace

template <typename ControlSignalType>
void mkMotionAndReactionClasses(py::module_ &m, const std::string &control_signal_name) {
  py::class_<Motion<ControlSignalType>, std::shared_ptr<Motion<ControlSignalType>>> motion_class(
      m, ("Base" + control_signal_name + "Motion").c_str(), DOC(franky, Motion));
  py::class_<Reaction<ControlSignalType>, std::shared_ptr<Reaction<ControlSignalType>>> reaction_class(
      m, (control_signal_name + "Reaction").c_str(), DOC(franky, Reaction));

  motion_class.def_property_readonly("reactions", &Motion<ControlSignalType>::reactions, DOC(franky, Motion, reactions))
      .def("add_reaction", &Motion<ControlSignalType>::addReaction, "reaction"_a, DOC(franky, Motion, addReaction))
      .def(
          "register_callback",
          [](Motion<ControlSignalType> &motion, const typename Motion<ControlSignalType>::CallbackType &callback) {
            // The Python-backed std::function is wrapped in a shared_ptr so that the real-time
            // thread only ever copies the pointer: copying the function itself acquires the GIL
            // (pybind11 guards the py::object refcount) and allocates.
            auto callback_ptr = std::make_shared<const typename Motion<ControlSignalType>::CallbackType>(callback);
            auto *callback_executor = &callbackExecutor();
            motion.registerCallback([callback_ptr, callback_executor](
                                        const RobotState &robot_state,
                                        franka::Duration time_step,
                                        franka::Duration rel_time,
                                        franka::Duration abs_time,
                                        const ControlSignalType &control_signal) {
              // Init-captures: capturing the const-ref parameters by name would create const
              // members, making the closure copy instead of move into the queue's slot.
              callback_executor->add([callback_ptr,
                                      robot_state = robot_state,
                                      time_step,
                                      rel_time,
                                      abs_time,
                                      control_signal = control_signal]() {
                try {
                  (*callback_ptr)(robot_state, time_step, rel_time, abs_time, control_signal);
                } catch (const py::error_already_set &e) {
                  std::cerr << "Error in callback: " << std::endl;
                  py::gil_scoped_acquire gil_acquire;
                  PyErr_Print();
                }
              });
            });
          },
          "callback"_a,
          DOC(franky, Motion, registerCallback));

  reaction_class
      .def(
          py::init<const Condition &, std::shared_ptr<Motion<ControlSignalType>>>(),
          "condition"_a,
          "motion"_a = nullptr,
          DOC(franky, Reaction, Reaction))
      .def(
          "register_callback",
          [](Reaction<ControlSignalType> &reaction,
             const std::function<void(const RobotState &, franka::Duration, franka::Duration)> &callback) {
            // See the motion callback above for why the callback is wrapped in a shared_ptr.
            auto callback_ptr =
                std::make_shared<const std::function<void(const RobotState &, franka::Duration, franka::Duration)>>(
                    callback);
            auto *callback_executor = &callbackExecutor();
            reaction.registerCallback(
                [callback_ptr, callback_executor](
                    const RobotState &robot_state, franka::Duration rel_time, franka::Duration abs_time) {
                  // See the motion callback above for why robot_state is an init-capture.
                  callback_executor->add([callback_ptr, robot_state = robot_state, rel_time, abs_time]() {
                    try {
                      (*callback_ptr)(robot_state, rel_time, abs_time);
                    } catch (const py::error_already_set &e) {
                      py::gil_scoped_acquire gil_acquire;
                      std::cerr << "Error in callback: ";
                      PyErr_Print();
                    }
                  });
                });
          },
          "callback"_a,
          DOC(franky, Reaction, registerCallback));
}

void bind_reactions(py::module &m) {
  // Registered at import, so it runs last (atexit is LIFO)
  // Joins the worker threads while Python is alive, which a static destructor cannot do.
  py::module_::import("atexit").attr("register")(py::cpp_function(&shutdownCallbackExecutor));

  py::class_<Condition>(m, "Condition", DOC(franky, Condition))
      .def(py::init<bool>(), "constant_value"_a, DOC(franky, Condition, Condition_2))
      .def("__invert__", py::overload_cast<const Condition &>(&operator!), py::is_operator())
      .def(py::self == py::self)
      .def(py::self == bool())
      .def(py::self != py::self)
      .def(py::self != bool())
      .def("__and__", py::overload_cast<const Condition &, const Condition &>(&operator&&), py::is_operator())
      .def(
          "__and__", [](const Condition &condition, bool constant) { return condition && constant; }, py::is_operator())
      .def(
          "__rand__",
          [](const Condition &condition, bool constant) { return constant && condition; },
          py::is_operator())
      .def("__or__", py::overload_cast<const Condition &, const Condition &>(&operator||), py::is_operator())
      .def(
          "__or__", [](const Condition &condition, bool constant) { return condition || constant; }, py::is_operator())
      .def(
          "__ror__", [](const Condition &condition, bool constant) { return constant || condition; }, py::is_operator())
      .def("__repr__", &Condition::repr);
  py::implicitly_convertible<bool, Condition>();

  py::class_<Measure>(m, "Measure", DOC(franky, Measure))
      .def_property_readonly_static(
          "FORCE_X", [](py::object) { return Measure::ForceX(); }, DOC(franky, Measure, ForceX))
      .def_property_readonly_static(
          "FORCE_Y", [](py::object) { return Measure::ForceY(); }, DOC(franky, Measure, ForceY))
      .def_property_readonly_static(
          "FORCE_Z", [](py::object) { return Measure::ForceZ(); }, DOC(franky, Measure, ForceZ))
      .def_property_readonly_static(
          "REL_TIME", [](py::object) { return Measure::RelTime(); }, DOC(franky, Measure, RelTime))
      .def_property_readonly_static(
          "ABS_TIME", [](py::object) { return Measure::AbsTime(); }, DOC(franky, Measure, AbsTime))
      .def(-py::self)
      .def(py::self == py::self)
      .def(py::self == double_t())
      .def(py::self != py::self)
      .def(py::self != double_t())
      .def(py::self > py::self)
      .def(py::self > double_t())
      .def(py::self >= py::self)
      .def(py::self >= double_t())
      .def(py::self < py::self)
      .def(py::self < double_t())
      .def(py::self <= py::self)
      .def(py::self <= double_t())
      .def(py::self + py::self)
      .def(py::self + double_t())
      .def(double_t() + py::self)
      .def(py::self - py::self)
      .def(py::self - double_t())
      .def(double_t() - py::self)
      .def(py::self * py::self)
      .def(py::self * double_t())
      .def(double_t() * py::self)
      .def(py::self / py::self)
      .def(py::self / double_t())
      .def(double_t() / py::self)
      .def("__pow__", py::overload_cast<const Measure &, const Measure &>(&measure_pow), py::is_operator())
      .def(
          "__pow__",
          [](const Measure &measure, double constant) { return measure_pow(measure, constant); },
          py::is_operator())
      .def(
          "__rpow__",
          [](const Measure &measure, double constant) { return measure_pow(constant, measure); },
          py::is_operator())
      .def("__repr__", &Measure::repr);

  mkMotionAndReactionClasses<franka::Torques>(m, "Torque");
  mkMotionAndReactionClasses<franka::JointVelocities>(m, "JointVelocity");
  mkMotionAndReactionClasses<franka::JointPositions>(m, "JointPosition");
  mkMotionAndReactionClasses<franka::CartesianVelocities>(m, "CartesianVelocity");
  mkMotionAndReactionClasses<franka::CartesianPose>(m, "CartesianPose");
}
