# AGENTS.md

Instructions for AI coding agents. The first part covers writing code that **uses** franky to control a Franka robot,
the second part covers working **on** this repository.

## Using franky

franky is a Python and C++ library for controlling Franka robots (FR3 and Panda) without ROS and without writing
1 kHz real-time loops. Full documentation: https://timschneider42.github.io/franky/

### Setup

```bash
pip install franky-control  # import name: franky
pip install franky-sim      # optional simulator (Python >= 3.10, MuJoCo)
```

On the real robot, franky needs a real-time kernel, FCI enabled, and the brakes unlocked (`franky.Desk` can do the
latter two programmatically). Robots on older firmware or the Franka Panda need wheels matching their robot server
version; see the README.

### Simulation with franky-sim

[franky-sim](https://github.com/TimSchneider42/franky-sim) simulates an FR3 with gripper in MuJoCo and speaks the real
robot's network protocol, so the same franky code runs against it unchanged. Develop and test there before touching
the real robot. Either start it in the same script:

```python
from franky import Gripper, RealtimeConfig, Robot
from franky_sim import SimulationServer
from franky_sim.mujoco_simulator import MujocoSimulator

with MujocoSimulator(enable_visualization=True) as sim:  # False for headless runs, e.g. tests or CI
    robot_model = sim.add_robot()
    with SimulationServer(sim) as server:
        server.run_async()  # runs the simulation in real time in a background thread
        robot = Robot(robot_model.hostname, realtime_config=RealtimeConfig.Ignore)
        gripper = Gripper(robot_model.hostname)
        ...  # Same code as for the real robot
```

or run it as a separate process with `franky-sim --render` (omit `--render` for headless), which prints the
hostname to connect to with `Robot(hostname, realtime_config=RealtimeConfig.Ignore)`.

- `RealtimeConfig.Ignore` lets franky connect without a real-time kernel; without it, `Robot(...)` raises a
  `RealtimeException`. Do not use it on the real robot: it hides a broken real-time setup, which then shows up as
  discontinuity or `communication_constraints_violation` errors.
- Objects can be added to the scene before the server starts through `sim.worldbody` (MuJoCo XML elements); after
  that, `sim.model` and `sim.data` give access to the MuJoCo state, e.g. to check object positions in tests.
- The simulation is a good check for logic, frames, and safety, but not for exact accuracy: tracking errors of about
  1 cm under gravity or with low stiffness are normal there.
- For CLI options, scene setup, supported robot server versions, and more, see franky-sim's
  [AGENTS.md](https://github.com/TimSchneider42/franky-sim/blob/main/AGENTS.md).

### Choosing how to control the robot

| Task                                                 | Use                                                                                                              |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Run a learned policy (streamed end-effector targets) | `CRISPTracker(robot, period=<policy period>)`, then `tracker.set_target(Affine(position, quaternion))` each step |
| Compliant tracking, teleoperation, virtual fixtures  | `CartesianImpedanceTracker`, `JointImpedanceTracker`                                                             |
| Scripted point-to-point motions                      | `JointMotion`, `CartesianMotion`, `JointWaypointMotion`, `CartesianWaypointMotion`                               |
| Velocity control                                     | `JointVelocityMotion`, `CartesianVelocityMotion`                                                                 |
| Direct joint torques                                 | `SimpleTorqueMotion`                                                                                             |
| Gripper                                              | `franky.Gripper("<robot IP>")` with `move`, `grasp`, `open`, and the `width` property                            |

Never write your own 1 kHz control loop in Python. Trajectory motions are planned and executed by franky, and the
trackers run their controller at 1 kHz in the background while your loop only updates targets at its own rate.

### Rules that are easy to get wrong

- Units are m, rad, s, N, and Nm. `Affine(translation, quaternion)` takes the quaternion as `[x, y, z, w]`.
- Poses are in the robot base frame. `CartesianMotion(pose, ReferenceType.Relative)` is relative to the current
  end-effector pose and uses its axes. Pass `axes=CartesianAxes.Base` to move along the base axes. Velocity motions
  use base axes unless you pass `axes=CartesianAxes.EndEffector`.
- Trajectory motions (`JointMotion`, `CartesianMotion`, waypoint and velocity motions) are limited to 5% of the
  robot's velocity, acceleration, and jerk by default (`robot.relative_dynamics_factor = 0.05`). Keep this low while
  developing and raise it only once the code works on the robot. Impedance and torque control ignore it.
- `robot.move(motion)` blocks until the motion finishes. `robot.move(motion, asynchronous=True)` returns immediately,
  a new `move` preempts the running motion, and `robot.join_motion()` waits for it.
- Impedance and torque motions never finish on their own. Use the trackers as context managers (leaving the `with`
  block stops the controller) or end the motion with `robot.move(TorqueStopMotion())`.
- Robot errors raise `franky.ControlException`; call `robot.recover_from_errors()` before moving again.
- Read the state with `robot.current_cartesian_state.pose.end_effector_pose` and
  `robot.current_joint_state.position`.

### Troubleshooting

Full guide: https://timschneider42.github.io/franky/getting-started/troubleshooting.html

- `IncompatibleVersionException ... (server version: N, library version: M)`: the installed wheel does not match the
  robot's firmware. Run `pip uninstall franky-control`, then
  `pip install franky-control --extra-index-url "https://timschneider42.github.io/franky/whl/by-robot-server-version/N/"`.
- `motion aborted by reflex! ["..._discontinuity"]`: a single missed control cycle is enough, so if these appear out
  of nowhere, check the real-time setup and CPU load first. Otherwise the dynamics are too high: lower
  `relative_dynamics_factor`, keep motion callbacks short, and prefer `JointMotion` near joint limits or singularities.
  Catch the `ControlException` and call `robot.recover_from_errors()`.
- `motion aborted by reflex! ["communication_constraints_violation"]`: many missed control cycles; real-time kernel
  or permissions missing, or the computer is overloaded.
- `cartesian_reflex` / `joint_reflex`: contact forces above the collision thresholds; adjust them with
  `robot.set_collision_behavior(...)` or move more slowly.
- `NetworkException: ... Connection timeout`: the cable must go to the control box, the computer needs an IP in the
  robot's subnet, and FCI must be active.

## Working on franky

### Layout

- `include/franky/`, `src/`: C++ library. `python/bind_*.cpp`: pybind11 bindings. `franky/`: Python package
  (re-exports the bindings and adds pure-Python helpers such as the trackers in `franky/tracker.py`).
- `doc/`: Sphinx (MyST) documentation; guide chapters in `doc/guide/`, Python API listing in `doc/api/python.md`.
- `tests/pytest/`: integration tests against franky-sim. `examples/`: runnable examples.
- `docker/common/`: dependency install scripts; pinned versions in `docker/common/dependency_versions`.

### Building and testing

- Dependencies: libfranka, Eigen, pybind11, Ruckig, POCO, and Pinocchio (libfranka >= 0.14). Install them with the
  `docker/common/install-*` scripts or use `docker compose run --rm franky-build run-tests`.
- Build the Python module with `pip install .` (scikit-build-core).
- Run the tests with `pip install franky-sim pytest pytest-timeout` and `pytest tests/pytest`, from a directory outside
  the repository root: otherwise the source `franky/` package, which lacks the compiled module, shadows the installed one.
- franky supports every libfranka version in `.github/libfranka-versions.json`. Guard version-specific code with the
  `FRANKA_0_9`, `FRANKA_0_15`, ... defines set in `CMakeLists.txt`.

### Conventions

- Work on `dev`; `master` holds releases.
- Run `pre-commit run --files <files>` (black, clang-format, Markdown link check) before committing.
- Python docstrings of bound C++ entities come from the Doxygen comments in the headers and are checked in as
  `python/docstrings.hpp`. After changing header comments, regenerate it with
  `cmake --build build --target franky-docstrings` instead of editing it by hand.
- Docstrings are parsed as reStructuredText by Sphinx. New public Python classes and functions must be added to
  `doc/api/python.md`.
- Keep code comments short and limited to non-obvious constraints.
