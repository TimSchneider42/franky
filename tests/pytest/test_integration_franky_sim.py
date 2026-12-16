"""
Integration tests using franky to control the simulated FR3 robot.

Each test spins up a Mujoco-backed SimulationServer, connects with franky's Robot,
executes motions covering every joint / Cartesian direction, and asserts the robot
reached the expected pose.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import franky
import numpy as np
import pytest

from franky_sim import SimulationServer
from franky_sim.mujoco_simulator import MujocoSimulator

# Tolerances
JOINT_ATOL = 0.03  # rad – how close the joint must be to the target
CART_ATOL = 0.025  # m   – how close the Cartesian position must be to the target


@contextmanager
def sim_server_context():
    """Start a Genesis simulation + protocol server and tear it down afterwards."""
    with MujocoSimulator() as sim:
        robot = sim.add_robot()
        with SimulationServer(sim) as server:
            server.run_async()
            yield robot


def make_robot(hostname: str) -> franky.Robot:
    """Create a franky Robot connected to the local simulation."""
    return franky.Robot(
        hostname,
        realtime_config=franky.RealtimeConfig.Ignore,
        relative_dynamics_factor=0.2,
    )


# ---------------------------------------------------------------------------
# Test 1 – Joint position control
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_joint_position_control():
    """
    Use JointWaypointMotion to drive all 7 joints through four different
    configurations, covering both positive and negative directions for every
    joint.  Verifies that the robot settles at each commanded position.
    """
    # All values are within FR3 joint limits.
    # Initial: [0.0, 0.0, 0.0, -1.57, 0.0, 1.57, 0.785]
    waypoints = [
        [-0.3, 0.1, 0.3, -1.4, 0.1, 1.8, 0.7],
        [0.2, -0.1, 0.1, -1.7, -0.1, 1.6, 0.9],
        [0.0, 0.2, -0.3, -1.6, -0.2, 1.5, 0.3],
        [-0.2, -0.3, 0.2, -1.3, 0.3, 2.0, 1.0],
    ]

    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        for i, waypoint in enumerate(waypoints):
            robot.move(franky.JointWaypointMotion([franky.JointWaypoint(waypoint)]))
            q_actual = list(robot.current_joint_state.position)
            np.testing.assert_allclose(
                q_actual,
                waypoint,
                atol=JOINT_ATOL,
                err_msg=f"Waypoint {i + 1}: joint positions out of tolerance",
            )


# ---------------------------------------------------------------------------
# Test 2 – Joint velocity control
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_joint_velocity_control():
    """
    Apply four sequential joint-velocity phases.  Each phase exercises all
    joints; the sign pattern rotates across phases so every joint is driven
    in both directions.  After each phase the sign of the displacement is
    verified.
    """
    hold_ms = 400  # ms per phase

    phases = [
        ([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], "A – all positive"),
        ([-0.1, -0.1, -0.1, 0.1, -0.1, 0.1, -0.1], "B – mixed"),
        ([0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1], "C – alternating"),
        ([-0.1, 0.1, -0.1, 0.1, -0.1, 0.1, -0.1], "D – alternating reversed"),
    ]

    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        for velocities, label in phases:
            q_before = np.array(robot.current_joint_state.position)
            robot.move(
                franky.JointVelocityWaypointMotion(
                    [
                        franky.JointVelocityWaypoint(
                            velocities,
                            hold_target_duration=franky.Duration(hold_ms),
                        )
                    ]
                )
            )
            q_after = np.array(robot.current_joint_state.position)
            delta = q_after - q_before

            for i, (v, d) in enumerate(zip(velocities, delta)):
                assert (
                    np.sign(v) == np.sign(d) or abs(d) < 5e-3
                ), f"Phase {label}, joint {i}: commanded v={v:.3f} but Δq={d:.4f}"


# ---------------------------------------------------------------------------
# Test 3 – Cartesian position control
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "axes", [franky.CartesianAxes.Base, franky.CartesianAxes.EndEffector]
)
def test_cartesian_waypoint_target_velocity(axes):
    # Two collinear steps. The arm should pass through the first at 5 cm/s.
    step = franky.Affine([0, 0, 0.03])
    middle = franky.CartesianState(pose=step, velocity=franky.Twist([0, 0, 0.05]))
    motion = franky.CartesianWaypointMotion(
        [
            franky.CartesianWaypoint(target, franky.ReferenceType.Relative)
            for target in (middle, step)
        ],
        axes=axes,
    )
    samples = []

    def record(state, time_step, rel_time, abs_time, command):
        samples.append((rel_time.to_sec(), command.O_T_EE[14]))

    motion.register_callback(record)
    with sim_server_context() as server:
        robot = make_robot(server.hostname)
        start = robot.state.O_T_EE_c.matrix
        robot.move(motion)

    # Differentiate commanded base Z across the waypoint, avoiding tracking lag.
    direction = 1.0 if axes == franky.CartesianAxes.Base else start[2, 2]
    times, z = np.array(samples).T
    i = np.argmin(abs(z - (start[2, 3] + direction * 0.03)))
    assert 5 <= i < len(z) - 5
    speed = (z[i + 5] - z[i - 5]) / (times[i + 5] - times[i - 5])
    assert speed == pytest.approx(direction * 0.05, abs=0.01)


@pytest.mark.timeout(20)
def test_cartesian_position_control():
    """
    Move the end-effector to six absolute Cartesian targets that offset the
    initial pose in every world-frame axis direction (±x, ±y, ±z).
    """
    offsets = [
        (np.array([0.05, 0.00, 0.00]), "x+"),
        (np.array([-0.05, 0.00, 0.00]), "x-"),
        (np.array([0.00, 0.04, 0.00]), "y+"),
        (np.array([0.00, -0.04, 0.00]), "y-"),
        (np.array([0.00, 0.00, 0.04]), "z+"),
        (np.array([0.00, 0.00, -0.04]), "z-"),
    ]

    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()

        for offset, label in offsets:
            target_translation = initial_translation + offset
            target_matrix = initial_pose.matrix.copy()
            target_matrix[:3, 3] = target_translation
            robot.move(
                franky.CartesianMotion(
                    franky.Affine(target_matrix),
                    franky.ReferenceType.Absolute,
                )
            )
            actual_translation = np.array(
                robot.current_cartesian_state.pose.end_effector_pose.translation
            ).flatten()
            np.testing.assert_allclose(
                actual_translation,
                target_translation,
                atol=CART_ATOL,
                err_msg=f"Cartesian step {label}: position {actual_translation} != "
                f"expected {target_translation}",
            )


@pytest.mark.timeout(20)
def test_cartesian_relative_axes():
    relative = franky.ReferenceType.Relative
    base = franky.CartesianAxes.Base
    # Construct the motions before the starting pose is known, as for a reaction.
    up = franky.Affine([0.0, 0.0, 0.03])
    base_step = franky.CartesianMotion(up, relative, axes=base)
    tool_step = franky.CartesianMotion(up, relative)
    assert tool_step.axes is None

    with sim_server_context() as server:
        robot = make_robot(server.hostname)
        start = robot.state.O_T_EE_c.matrix
        robot.move(base_step)
        after = robot.state.O_T_EE_c.matrix
        np.testing.assert_allclose(
            after[:3, 3] - start[:3, 3], up.translation, atol=0.002
        )
        robot.move(tool_step)
        np.testing.assert_allclose(
            robot.state.O_T_EE_c.matrix, after @ up.matrix, atol=0.002
        )


@pytest.mark.parametrize(
    "axes", [franky.CartesianAxes.Base, franky.CartesianAxes.EndEffector]
)
def test_axes_require_a_relative_target(axes):
    pose = franky.Affine([0.4, 0.0, 0.4])
    absolute = franky.CartesianWaypoint(pose)
    relative = franky.CartesianWaypoint(pose, franky.ReferenceType.Relative)

    with pytest.raises(ValueError, match="relative"):
        franky.CartesianMotion(pose, axes=axes)
    with pytest.raises(ValueError, match="relative"):
        franky.CartesianWaypointMotion([absolute], axes=axes)
    with pytest.raises(ValueError, match="relative"):
        franky.CartesianImpedanceMotion(pose, axes=axes)

    # One relative waypoint is enough.
    assert franky.CartesianWaypointMotion([absolute, relative], axes=axes).axes == axes


@pytest.mark.timeout(20)
def test_relative_base_waypoints_rotate_about_tool_tip():
    tool = franky.Affine([0.08, 0.0, 0.0])
    rotation = franky.Affine([0, 0, 0], [0, 0, np.sin(0.1), np.cos(0.1)])
    with sim_server_context() as server:
        robot = make_robot(server.hostname)
        start = robot.state.O_T_EE_c.matrix @ tool.matrix
        waypoints = [
            franky.CartesianWaypoint(
                franky.Affine([0, 0, 0.03]), franky.ReferenceType.Relative
            ),
            franky.CartesianWaypoint(rotation, franky.ReferenceType.Relative),
        ]
        robot.move(
            franky.CartesianWaypointMotion(
                waypoints, ee_frame=tool, axes=franky.CartesianAxes.Base
            )
        )
        expected = start.copy()
        expected[2, 3] += 0.03
        expected[:3, :3] = rotation.matrix[:3, :3] @ start[:3, :3]
        np.testing.assert_allclose(
            robot.state.O_T_EE_c.matrix @ tool.matrix, expected, atol=0.002
        )


# ---------------------------------------------------------------------------
# Test 4 – Cartesian velocity control
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_cartesian_velocity_follows_rotating_tool():
    tool = franky.Affine([0.04, 0, 0], [np.sin(0.2), 0, 0, np.cos(0.2)])
    twist = franky.Twist([0.04, 0, 0], [0, 0, 0.3])
    assert franky.CartesianVelocityMotion(twist).axes == franky.CartesianAxes.Base
    motion = franky.CartesianVelocityMotion(
        twist,
        franky.Duration(800),
        ee_frame=tool,
        axes=franky.CartesianAxes.EndEffector,
    )
    samples = []

    def record(state, time_step, rel_time, abs_time, command):
        if 300 <= rel_time.to_msec() <= 700:
            samples.append((state.O_T_EE_c.matrix, command.O_dP_EE))

    with sim_server_context() as server:
        robot = make_robot(server.hostname)
        motion.register_callback(record)
        robot.move(motion)

    # The base velocity changes during the hold, but the tool twist stays constant.
    assert len(samples) >= 2
    assert np.linalg.norm(np.subtract(samples[0][1][:3], samples[-1][1][:3])) > 0.002
    for pose, command in (samples[0], samples[-1]):
        rotation = pose[:3, :3] @ tool.matrix[:3, :3]
        offset = pose[:3, :3] @ tool.translation
        angular = command[3:]
        linear = command[:3] + np.cross(angular, offset)
        np.testing.assert_allclose(rotation.T @ linear, [0.04, 0, 0], atol=1e-6)
        np.testing.assert_allclose(rotation.T @ angular, [0, 0, 0.3], atol=1e-6)


@pytest.mark.timeout(20)
def test_cartesian_velocity_preemption_into_tool_axes():
    tool = franky.Affine([0.1, 0, 0.05], [np.sin(0.2), 0, 0, np.cos(0.2)])
    first = franky.CartesianVelocityMotion(
        franky.Twist([0, 0.3, 0], [0, 0, 0.45]),
        franky.Duration(2000),
        franky.RelativeDynamicsFactor(1.0, 0.3, 1.0),
        ee_frame=tool,
    )
    # The low jerk limit keeps the acceleration nearly constant across the handover.
    second = franky.CartesianVelocityMotion(
        franky.Twist([0, 0, 0]),
        franky.Duration(300),
        franky.RelativeDynamicsFactor(1.0, 1.0, 0.005),
        ee_frame=tool,
        axes=franky.CartesianAxes.EndEffector,
    )
    samples = {"first": [], "second": []}

    def recorder(name):
        def record(state, time_step, rel_time, abs_time, command):
            rotation = state.O_T_EE_c.matrix[:3, :3]
            twist = np.array(command.O_dP_EE)
            linear = twist[:3] + np.cross(twist[3:], rotation @ tool.translation)
            samples[name].append((abs_time.to_sec(), np.r_[linear, twist[3:]]))

        return record

    first.register_callback(recorder("first"))
    second.register_callback(recorder("second"))
    # Preempt while the first motion is still accelerating.
    first.add_reaction(
        franky.CartesianVelocityReaction(franky.Measure.REL_TIME > 0.35, second)
    )
    with sim_server_context() as server:
        robot = make_robot(server.hostname)
        robot.move(first)

    def acceleration(a, b):
        return (b[1] - a[1]) / (b[0] - a[0])

    before = acceleration(samples["first"][-3], samples["first"][-2])
    after = acceleration(samples["second"][1], samples["second"][2])
    assert np.linalg.norm(before[:3]) > 0.3
    np.testing.assert_allclose(after, before, atol=0.05)


@pytest.mark.timeout(20)
def test_cartesian_velocity_control():
    """
    Apply six sequential Cartesian velocity phases covering all three
    translation axes in both directions (+x, −x, +y, −y, +z, −z).
    After each phase the sign of the actual displacement is verified.
    """
    hold_ms = 500

    phases = [
        ([0.02, 0.00, 0.00], "x+"),
        ([-0.02, 0.00, 0.00], "x-"),
        ([0.00, 0.02, 0.00], "y+"),
        ([0.00, -0.02, 0.00], "y-"),
        ([0.00, 0.00, 0.02], "z+"),
        ([0.00, 0.00, -0.02], "z-"),
    ]

    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        for vel_xyz, label in phases:
            pos_before = np.array(
                robot.current_cartesian_state.pose.end_effector_pose.translation
            )
            robot.move(
                franky.CartesianVelocityWaypointMotion(
                    [
                        franky.CartesianVelocityWaypoint(
                            franky.Twist(vel_xyz),
                            hold_target_duration=franky.Duration(hold_ms),
                        )
                    ]
                )
            )
            pos_after = np.array(
                robot.current_cartesian_state.pose.end_effector_pose.translation
            )
            displacement = pos_after - pos_before

            for axis, (v, d) in enumerate(zip(vel_xyz, displacement)):
                if abs(v) > 1e-6:  # only check commanded axes
                    assert (
                        np.sign(v) == np.sign(d) or abs(d) < 5e-3
                    ), f"Phase {label}, axis {axis}: commanded v={v:.3f} but Δp={d:.4f}"


# ---------------------------------------------------------------------------
# Test 5 - Joint impedance control
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_joint_impedance_motion():
    """
    Use JointImpedanceMotion to drive all 7 joints to a target configuration.
    Runs asynchronously and is manually stopped since it does not finish automatically.
    """
    target = [-0.1, 0.1, 0.1, -1.5, 0.1, 1.6, 0.8]
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        robot.move(franky.JointImpedanceMotion(target), asynchronous=True)

        import time

        time.sleep(1.0)

        robot.stop()
        try:
            robot.join_motion()
        except franky.ControlException as e:
            if "Move command preempted" not in str(e):
                raise

        q_actual = list(robot.current_joint_state.position)
        np.testing.assert_allclose(
            q_actual,
            target,
            atol=JOINT_ATOL,
            err_msg="Joint positions out of tolerance for JointImpedanceMotion",
        )


# ---------------------------------------------------------------------------
# Test 6 - Cartesian impedance control
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_cartesian_impedance_base_offset():
    motion = franky.CartesianImpedanceMotion(
        franky.Affine([0, 0, 0.03]),
        target_type=franky.ReferenceType.Relative,
        axes=franky.CartesianAxes.Base,
    )
    with sim_server_context() as server:
        robot = make_robot(server.hostname)
        start = robot.state.O_T_EE.matrix
        robot.move(motion, asynchronous=True)
        time.sleep(0.2)
        robot.move(franky.TorqueStopMotion())
        expected = start.copy()
        expected[2, 3] += 0.03
        np.testing.assert_allclose(motion.target.matrix, expected, atol=0.002)


@pytest.mark.timeout(20)
def test_cartesian_impedance_motion():
    """
    Move the end-effector to an absolute Cartesian target using CartesianImpedanceMotion.
    Runs asynchronously and is manually stopped since it does not finish automatically.
    """
    offset = np.array([0.05, 0.05, 0.0])
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()

        target_translation = initial_translation + offset
        target_matrix = initial_pose.matrix.copy()
        target_matrix[:3, 3] = target_translation

        robot.move(
            franky.CartesianImpedanceMotion(franky.Affine(target_matrix)),
            asynchronous=True,
        )

        import time

        time.sleep(1.0)

        robot.stop()
        try:
            robot.join_motion()
        except franky.ControlException as e:
            if "Move command preempted" not in str(e):
                raise

        actual_translation = np.array(
            robot.current_cartesian_state.pose.end_effector_pose.translation
        ).flatten()
        np.testing.assert_allclose(
            actual_translation,
            target_translation,
            atol=CART_ATOL,
            err_msg="Position out of tolerance for CartesianImpedanceMotion",
        )


# ---------------------------------------------------------------------------
# Test 6b - Cartesian impedance null-space posture task
# ---------------------------------------------------------------------------


@pytest.mark.timeout(30)
def test_cartesian_impedance_nullspace_posture():
    """
    Exercise the null-space posture task of the Cartesian impedance controller.

    The end-effector is commanded to hold its current pose while a secondary
    posture objective (a nullspace PostureTask) pulls the joints toward a
    different configuration.  The FR3 has 7 DoF and the Cartesian task constrains 6, so
    the controller can only move the arm along its one-dimensional self-motion
    manifold: the joints must get measurably closer to the null-space target
    while the end-effector pose remains unchanged.

    At the initial configuration [0, 0, 0, -1.57, 0, 1.57, 0.785] joint 2 is
    zero, so the axes of joints 1 and 3 are collinear and the self-motion is
    exactly their counter-rotation: the null-space direction is
    (-1, 0, 1, 0, 0, 0, 0)/sqrt(2).  The posture offsets below have a component
    in that direction, so they are reachable without moving the end-effector.
    (An offset with equal components on joints 1 and 3 would be orthogonal to
    the null space and produce zero projected torque.)

    Phase 1 uses a per-joint stiffness vector to push just joint 1 toward a
    target: with stiffness on only one joint, the projected torque vanishes
    exactly when that joint reaches its target, so it must converge there
    (joint 3 counter-rotates as the null-space byproduct).  Phase 2 uses a
    single scalar stiffness with a target offset lying entirely in the null
    space, which must be reached in all joints.
    """
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()

        def ns_control(nullspace_target: np.ndarray, nullspace_stiffness):
            motion = franky.CartesianImpedanceMotion(
                franky.Affine(initial_pose.matrix),
                posture_task=franky.PostureTask(nullspace_target, nullspace_stiffness),
            )
            # Scalars are broadcast to per-joint gains; readback is a 7-vector.
            np.testing.assert_allclose(
                motion.get_nullspace_gains().posture_stiffness,
                np.broadcast_to(nullspace_stiffness, 7),
            )

            robot.move(motion, asynchronous=True)

            import time

            time.sleep(3.0)

            robot.stop()
            try:
                robot.join_motion()
            except franky.ControlException as e:
                if "Move command preempted" not in str(e):
                    raise

            actual_translation = np.array(
                robot.current_cartesian_state.pose.end_effector_pose.translation
            ).flatten()

            # Primary task: the end-effector must not have been disturbed.
            np.testing.assert_allclose(
                actual_translation,
                initial_translation,
                atol=CART_ATOL,
                err_msg="Null-space posture task disturbed the end-effector position",
            )

        # Phase 1: push just joint 1 toward a target via a per-joint stiffness
        # vector (all other joints have zero stiffness).  Joint 1 must reach
        # its target exactly; joint 3 counter-rotates as the null-space
        # byproduct.
        q_initial = np.array(robot.current_joint_state.position)
        nullspace_target = q_initial.copy()
        nullspace_target[0] += 0.1
        ns_control(nullspace_target, np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        q_final = np.array(robot.current_joint_state.position)

        np.testing.assert_allclose(
            q_final[0],
            nullspace_target[0],
            atol=0.05,
            err_msg="Target joint 1 did not converge to its null-space target",
        )

        # Phase 2: move the joints along the null-space direction toward a
        # target configuration using a single scalar stiffness.
        q_initial = np.array(robot.current_joint_state.position)
        nullspace_offset = np.array([0.4, 0.0, -0.4, 0.0, 0.0, 0.0, 0.0])
        nullspace_target = q_initial + nullspace_offset
        ns_control(nullspace_target, 20.0)
        q_final = np.array(robot.current_joint_state.position)

        # Secondary task: the joints must have moved toward the posture target
        # along the null space.  The target is exactly reachable, so require
        # most of the distance to be covered (PD control leaves some residual).
        dist_initial = np.linalg.norm(q_initial - nullspace_target)
        dist_final = np.linalg.norm(q_final - nullspace_target)
        assert dist_final < 0.5 * dist_initial, (
            f"Joints did not approach the null-space target: "
            f"|q - target| went from {dist_initial:.4f} to {dist_final:.4f}"
        )

        # The motion must be the expected self-motion: joint 1 forward,
        # joint 3 backward.
        assert q_final[0] > q_initial[0] + 0.1, (
            f"Joint 1 did not rotate toward the null-space target "
            f"(Δq = {q_final[0] - q_initial[0]:.4f})"
        )
        assert q_final[2] < q_initial[2] - 0.1, (
            f"Joint 3 did not rotate toward the null-space target "
            f"(Δq = {q_final[2] - q_initial[2]:.4f})"
        )


# ---------------------------------------------------------------------------
# Test 7 - Joint impedance tracker
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_joint_impedance_tracker():
    """
    Use JointImpedanceTracker to dynamically drive joints to a target configuration.
    """
    target = [-0.1, 0.1, 0.1, -1.5, 0.1, 1.6, 0.8]
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        with franky.JointImpedanceTracker(robot, period=0.01) as tracker:
            tracker.set_target(target)

            # Tick a few times and wait for it to settle
            for _ in range(100):
                if not tracker.tick():
                    break

        q_actual = list(robot.current_joint_state.position)
        np.testing.assert_allclose(
            q_actual,
            target,
            atol=JOINT_ATOL,
            err_msg="Joint positions out of tolerance for JointImpedanceTracker",
        )


# ---------------------------------------------------------------------------
# Test 8 - Cartesian impedance tracker
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_cartesian_impedance_tracker():
    """
    Move the end-effector to an absolute Cartesian target using CartesianImpedanceTracker.
    """
    offset = np.array([0.05, -0.05, 0.0])
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()

        target_translation = initial_translation + offset
        target_matrix = initial_pose.matrix.copy()
        target_matrix[:3, 3] = target_translation

        with franky.CartesianImpedanceTracker(robot, period=0.01) as tracker:
            tracker.set_target(franky.Affine(target_matrix))

            # Tick a few times and wait for it to settle
            for _ in range(100):
                if not tracker.tick():
                    break

        actual_translation = np.array(
            robot.current_cartesian_state.pose.end_effector_pose.translation
        ).flatten()
        np.testing.assert_allclose(
            actual_translation,
            target_translation,
            atol=CART_ATOL,
            err_msg="Position out of tolerance for CartesianImpedanceTracker",
        )


# ---------------------------------------------------------------------------
# Test 8e - Operational space control (CRISP)
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_cartesian_impedance_operational_space():
    """
    Reach a Cartesian target with the CRISP-style operational-space variant of the
    impedance controller: the stiffness/damping terms are shaped by the task-space
    inertia and the secondary posture task uses the dynamically consistent
    nullspace projector.
    """
    offset = np.array([0.05, 0.05, 0.0])
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()
        initial_q = np.array(robot.current_joint_state.position)

        target_translation = initial_translation + offset
        target_matrix = initial_pose.matrix.copy()
        target_matrix[:3, 3] = target_translation

        robot.move(
            franky.CartesianImpedanceMotion(
                franky.Affine(target_matrix),
                use_operational_space=True,
                nullspace_projector_type=franky.NullspaceProjectorType.Dynamic,
                posture_task=franky.PostureTask(initial_q, stiffness=2.0),
            ),
            asynchronous=True,
        )
        time.sleep(1.5)

        robot.stop()
        try:
            robot.join_motion()
        except franky.ControlException as e:
            if "Move command preempted" not in str(e):
                raise

        actual_translation = np.array(
            robot.current_cartesian_state.pose.end_effector_pose.translation
        ).flatten()
        np.testing.assert_allclose(
            actual_translation,
            target_translation,
            atol=CART_ATOL,
            err_msg="Position out of tolerance for operational-space control",
        )


# ---------------------------------------------------------------------------
# Test 8f - Local-frame stiffness and filters (CRISP)
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_cartesian_impedance_local_frame_and_filters():
    """
    Reach a Cartesian target with the error and stiffness expressed in the
    end-effector frame and all exponential filters enabled (a smoke test that the
    filtered pipeline converges to the same fixed point).
    """
    offset = np.array([-0.05, 0.05, 0.0])
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()

        target_translation = initial_translation + offset
        target_matrix = initial_pose.matrix.copy()
        target_matrix[:3, 3] = target_translation

        robot.move(
            franky.CartesianImpedanceMotion(
                franky.Affine(target_matrix),
                use_local_frame=True,
                compensate_coriolis=False,
                filters=franky.ImpedanceFilterParams(
                    target_pose_time_constant=0.05,
                    q_time_constant=0.005,
                    dq_time_constant=0.005,
                    output_torque_time_constant=0.002,
                ),
            ),
            asynchronous=True,
        )
        time.sleep(2.0)

        robot.stop()
        try:
            robot.join_motion()
        except franky.ControlException as e:
            if "Move command preempted" not in str(e):
                raise

        actual_translation = np.array(
            robot.current_cartesian_state.pose.end_effector_pose.translation
        ).flatten()
        np.testing.assert_allclose(
            actual_translation,
            target_translation,
            atol=CART_ATOL,
            err_msg="Position out of tolerance for local-frame control with filters",
        )


# ---------------------------------------------------------------------------
# Test 8g - Target pose filter lag (CRISP)
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_cartesian_impedance_target_pose_filter_lag():
    """
    A slow target-pose filter must turn a target jump into a gradual approach:
    shortly after the jump, the end effector must have covered only part of the
    step it would have covered without the filter.
    """
    offset = np.array([0.0, 0.0, 0.08])
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()

        target_matrix = initial_pose.matrix.copy()
        target_matrix[:3, 3] = initial_translation + offset

        robot.move(
            franky.CartesianImpedanceMotion(
                franky.Affine(target_matrix),
                translational_stiffness=1000.0,
                # After 0.4 s a 1.5 s filter has released only ~23% of the step.
                filters=franky.ImpedanceFilterParams(target_pose_time_constant=1.5),
            ),
            asynchronous=True,
        )
        time.sleep(0.4)
        early_translation = np.array(
            robot.current_cartesian_state.pose.end_effector_pose.translation
        ).flatten()

        robot.stop()
        try:
            robot.join_motion()
        except franky.ControlException as e:
            if "Move command preempted" not in str(e):
                raise

        early_progress = (early_translation - initial_translation)[2] / offset[2]
        assert early_progress < 0.6, (
            f"Target filter should delay the approach, but {early_progress:.0%} of the "
            "step was already covered after 0.4 s"
        )


# ---------------------------------------------------------------------------
# Test 8h - Wrench feedforward (CRISP)
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_cartesian_impedance_wrench_feedforward():
    """
    A feedforward wrench must displace the end effector until the impedance
    spring balances it: commanding a downward force F with translational
    stiffness k must settle roughly F/k below the held pose.
    """
    stiffness = 400.0
    force_z = -12.0
    expected_dz = force_z / stiffness  # -0.03 m
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()

        with franky.CartesianImpedanceTracker(
            robot,
            translational_stiffness=stiffness,
            rotational_stiffness=30.0,
            period=0.01,
        ) as tracker:
            wrench = np.array([0.0, 0.0, force_z, 0.0, 0.0, 0.0])
            for _ in range(150):
                if not tracker.tick():
                    break
                tracker.set_target(initial_pose, wrench=wrench)
            settled_translation = np.array(
                robot.current_cartesian_state.pose.end_effector_pose.translation
            ).flatten()

        dz = (settled_translation - initial_translation)[2]
        assert (
            expected_dz - 0.02 < dz < expected_dz + 0.02
        ), f"Wrench feedforward should settle around {expected_dz:+.3f} m in z, got {dz:+.3f} m"


# ---------------------------------------------------------------------------
# Test 8i - Streaming the nullspace posture target (CRISP)
# ---------------------------------------------------------------------------


@pytest.mark.timeout(30)
def test_cartesian_impedance_posture_target_stream():
    """
    Update the nullspace posture target at runtime. The posture task starts at the
    current configuration (no self-motion), then a new target for joint 1 is
    streamed via set_gains(posture_target=...). With stiffness on joint 1 only,
    the projected torque vanishes exactly when joint 1 reaches the new target
    (see test_cartesian_impedance_nullspace_posture for the nullspace geometry),
    while the end-effector pose must remain unchanged.
    """
    joint1_offset = -0.3
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        initial_translation = np.array(initial_pose.translation).flatten()
        initial_q = np.array(robot.current_joint_state.position)

        stiffness = np.zeros(7)
        stiffness[0] = 50.0

        with franky.CartesianImpedanceTracker(
            robot,
            posture_task=franky.PostureTask(initial_q, stiffness),
            period=0.01,
        ) as tracker:
            new_posture = initial_q.copy()
            new_posture[0] += joint1_offset
            tracker.set_gains(posture_target=new_posture)
            np.testing.assert_allclose(
                tracker.motion.get_nullspace_gains().posture_target, new_posture
            )

            for _ in range(500):
                if not tracker.tick():
                    break
            q_settled = np.array(robot.current_joint_state.position)
            settled_translation = np.array(
                robot.current_cartesian_state.pose.end_effector_pose.translation
            ).flatten()

        assert abs(q_settled[0] - new_posture[0]) < 0.1, (
            f"Joint 1 should follow the streamed posture target {new_posture[0]:.2f}, "
            f"got {q_settled[0]:.2f}"
        )
        np.testing.assert_allclose(
            settled_translation,
            initial_translation,
            atol=CART_ATOL,
            err_msg="End-effector position should be unchanged by the posture update",
        )


# ---------------------------------------------------------------------------
# Test 8j - CRISPTracker preset
# ---------------------------------------------------------------------------


@pytest.mark.timeout(30)
def test_crisp_tracker():
    """
    CRISPTracker must apply CRISP's default gains, read the joint limits from the
    URDF, and reach a streamed Cartesian target.
    """
    offset = np.array([0.05, -0.03, 0.02])
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        initial_pose = robot.current_cartesian_state.pose.end_effector_pose
        target_matrix = initial_pose.matrix.copy()
        target_matrix[:3, 3] += offset

        lower, upper = franky.tracker._urdf_joint_limits(robot.model_urdf)
        assert np.all(lower < upper)

        with franky.CRISPTracker(robot, period=0.01) as tracker:
            gains = tracker.motion.get_gains()
            np.testing.assert_allclose(
                np.diag(gains.stiffness), [600.0, 600.0, 600.0, 30.0, 30.0, 30.0]
            )
            np.testing.assert_allclose(
                np.diag(gains.damping), [60.0, 60.0, 60.0, 10.0, 10.0, 10.0]
            )
            for _ in range(300):
                if not tracker.tick():
                    break
                tracker.set_target(franky.Affine(target_matrix))

        actual_translation = np.array(
            robot.current_cartesian_state.pose.end_effector_pose.translation
        ).flatten()
        np.testing.assert_allclose(
            actual_translation,
            target_matrix[:3, 3],
            atol=CART_ATOL,
            err_msg="Position out of tolerance for CRISPTracker",
        )


# ---------------------------------------------------------------------------
# Test 8b - Simple torque control
# ---------------------------------------------------------------------------


@pytest.mark.timeout(30)
def test_simple_torque_motion():
    """
    Feed torques to a running SimpleTorqueMotion and verify the robot follows them.
    Joint 1 rotates about the vertical axis, so gravity does not bias the result.
    """
    torque = np.zeros(7)
    torque[0] = 2.0
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        q_initial = np.array(robot.current_joint_state.position)

        # A timeout well above the feed rate, as this test is about the torques
        # themselves and Python is not a real-time environment.
        motion = franky.SimpleTorqueMotion(signal_timeout=0.2)
        robot.move(motion, asynchronous=True)

        for _ in range(100):
            motion.set_torque(torque)
            time.sleep(0.01)

        np.testing.assert_allclose(motion.get_torque(), torque)

        # Torque motions never finish on their own; TorqueStopMotion ends them cleanly.
        robot.move(franky.TorqueStopMotion(), asynchronous=True)
        robot.join_motion()

        q_final = np.array(robot.current_joint_state.position)
        assert q_final[0] > q_initial[0] + 0.05, (
            f"Joint 1 did not follow the commanded torque "
            f"(Δq = {q_final[0] - q_initial[0]:.4f})"
        )


# ---------------------------------------------------------------------------
# Test 8c - Simple torque control initial torque
# ---------------------------------------------------------------------------


@pytest.mark.timeout(30)
def test_simple_torque_motion_initial_torque():
    """
    Without a signal timeout, SimpleTorqueMotion holds its initial torque
    indefinitely, so the robot moves without any call to set_torque.
    """
    initial_torque = np.zeros(7)
    initial_torque[0] = -2.0
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        q_initial = np.array(robot.current_joint_state.position)

        motion = franky.SimpleTorqueMotion(
            initial_torque=initial_torque, signal_timeout=None
        )
        robot.move(motion, asynchronous=True)
        time.sleep(1.0)

        robot.move(franky.TorqueStopMotion(), asynchronous=True)
        robot.join_motion()

        q_final = np.array(robot.current_joint_state.position)
        assert q_final[0] < q_initial[0] - 0.05, (
            f"Joint 1 did not follow the initial torque "
            f"(Δq = {q_final[0] - q_initial[0]:.4f})"
        )


# ---------------------------------------------------------------------------
# Test 8d - Simple torque control signal watchdog
# ---------------------------------------------------------------------------


@pytest.mark.timeout(30)
def test_simple_torque_motion_signal_timeout():
    """
    A SimpleTorqueMotion that stops receiving torque signals must terminate with a
    TorqueSignalTimeoutException shortly after the default timeout of 50 ms elapsed.
    """
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        motion = franky.SimpleTorqueMotion()
        robot.move(motion, asynchronous=True)

        start_time = time.monotonic()
        with pytest.raises(franky.TorqueSignalTimeoutException):
            robot.join_motion()
        elapsed = time.monotonic() - start_time
        assert elapsed < 2.0, f"Watchdog took too long to fire ({elapsed:.3f}s)"


# ---------------------------------------------------------------------------
# Test 9 – Motion callbacks
# ---------------------------------------------------------------------------


@pytest.mark.timeout(60)
def test_motion_callback_fires_every_time_step():
    """
    Register a motion callback and verify it is invoked once per control step
    of the 1 kHz control loop: a ~5 s motion must produce around 5000
    invocations, in order, with consecutive rel_time values spaced by exactly
    the reported time_step (i.e. no invocation was skipped or dropped).
    """
    hold_ms = 5000

    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        records = []  # (rel_time [ms], time_step [ms]) per invocation

        def cb(robot_state, time_step, rel_time, abs_time, control_signal):
            records.append((rel_time.to_msec(), time_step.to_msec()))

        motion = franky.JointVelocityWaypointMotion(
            [
                franky.JointVelocityWaypoint(
                    [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    hold_target_duration=franky.Duration(hold_ms),
                )
            ]
        )
        motion.register_callback(cb)
        robot.move(motion)

        # Callbacks are queued and run on a separate thread, so they may still
        # be executing after move() returns; wait until the count settles.
        import time

        prev_count = -1
        while len(records) != prev_count:
            prev_count = len(records)
            time.sleep(0.5)

        # One invocation per 1 ms control step: ~5000 for the 5 s hold, plus
        # some slack for the velocity ramp-up/down phases.
        assert hold_ms <= len(records) <= hold_ms + 1000, (
            f"Expected roughly {hold_ms} callback invocations "
            f"(one per 1 kHz control step), got {len(records)}"
        )

        rel_times = np.array([r for r, _ in records])
        time_steps = np.array([s for _, s in records])

        # In order, and no step skipped: each invocation must advance rel_time
        # by exactly the time_step it reported.
        deltas = np.diff(rel_times)
        assert (deltas > 0).all(), "Callback invocations arrived out of order"
        np.testing.assert_array_equal(
            deltas,
            time_steps[1:],
            err_msg="rel_time gaps do not match the reported time steps: "
            "some callback invocations were skipped or dropped",
        )


# ---------------------------------------------------------------------------
# Test 10 – Concurrent access from several user threads
# ---------------------------------------------------------------------------


@pytest.mark.timeout(60)
def test_concurrent_access_from_threads():
    """
    Several threads move the robot, read its state, change the dynamics factor
    and register callbacks at the same time. Nothing may raise or crash, and the
    robot must end at the last commanded configuration.
    """
    import threading

    targets = [
        [-0.2, 0.1, 0.2, -1.4, 0.1, 1.7, 0.7],
        [0.2, -0.1, -0.1, -1.7, -0.1, 1.5, 0.9],
    ]
    final = [0.0, 0.0, 0.0, -1.57, 0.0, 1.57, 0.785]

    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)
        stop = threading.Event()
        errors = []
        callback_count = [0]

        def guarded(fn):
            def run():
                try:
                    fn()
                except BaseException as e:  # noqa: B036
                    errors.append(e)
                    stop.set()

            return run

        def mover(index):
            for i in range(10):
                motion = franky.JointWaypointMotion(
                    [franky.JointWaypoint(targets[(i + index) % 2])]
                )
                motion.register_callback(
                    lambda *_: callback_count.__setitem__(0, callback_count[0] + 1)
                )
                robot.move(motion, asynchronous=True)
                time.sleep(0.05)

        def reader():
            while not stop.is_set():
                assert len(robot.state.q) == 7
                robot.current_cartesian_state.pose.end_effector_pose
                robot.current_joint_state.position
                robot.is_in_control
                robot.current_control_signal_type
                robot.joint_velocity_limit.get()

        def dynamics_changer():
            while not stop.is_set():
                robot.relative_dynamics_factor = 0.15
                robot.relative_dynamics_factor = 0.2

        movers = [
            threading.Thread(target=guarded(lambda i=i: mover(i))) for i in range(3)
        ]
        others = [threading.Thread(target=guarded(reader)) for _ in range(3)]
        others.append(threading.Thread(target=guarded(dynamics_changer)))
        for t in movers + others:
            t.start()
        for t in movers:
            t.join()
        robot.join_motion()
        stop.set()
        for t in others:
            t.join()

        assert not errors, errors
        assert callback_count[0] > 0

        robot.move(franky.JointWaypointMotion([franky.JointWaypoint(final)]))
        np.testing.assert_allclose(
            robot.current_joint_state.position, final, atol=JOINT_ATOL
        )


# ---------------------------------------------------------------------------
# Gripper helpers
# ---------------------------------------------------------------------------

GRIPPER_WIDTH_ATOL = 0.005  # m


def make_gripper(hostname: str) -> franky.Gripper:
    """Create a franky Gripper connected to the local simulation gripper server."""
    return franky.Gripper(hostname)


# ---------------------------------------------------------------------------
# Test 5 – Gripper homing
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_gripper_homing():
    """
    Home the gripper and verify that it opens to its maximum width.
    """
    with sim_server_context() as robot_server:
        gripper = make_gripper(robot_server.hostname)
        initial_width = gripper.width
        result = gripper.homing()
        assert result, "Gripper homing should return True"
        np.testing.assert_allclose(
            gripper.max_width,
            0.08,
            atol=GRIPPER_WIDTH_ATOL,
            err_msg=(
                f"After homing, max_width {gripper.max_width:.4f} m should equal 0.08m"
            ),
        )
        np.testing.assert_allclose(
            gripper.width,
            initial_width,
            atol=GRIPPER_WIDTH_ATOL,
            err_msg=(
                f"After homing, width {gripper.width:.4f} m should equal "
                f"the prior width {initial_width:.4f} m"
            ),
        )


# ---------------------------------------------------------------------------
# Test 6 – Gripper move
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_gripper_move():
    """
    Move the gripper through several target widths and verify the position
    settles at each commanded value.
    """
    target_widths = [0.08, 0.04, 0.01, 0.06, 0.0]

    with sim_server_context() as robot_server:
        gripper = make_gripper(robot_server.hostname)
        for target_width in target_widths:
            result = gripper.move(target_width, 0.05)
            assert result, f"Gripper move to {target_width:.3f} m should return True"
            np.testing.assert_allclose(
                gripper.width,
                target_width,
                atol=GRIPPER_WIDTH_ATOL,
                err_msg=(
                    f"After move({target_width:.3f}), width {gripper.width:.4f} m "
                    f"is outside tolerance"
                ),
            )


# ---------------------------------------------------------------------------
# Test 7 – Gripper grasp success
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_gripper_grasp_success():
    """
    Grasp at an achievable width with generous epsilon.  With no physical object
    blocking the gripper, it reaches the commanded width and the epsilon check
    should succeed.
    """
    with sim_server_context() as robot_server:
        gripper = make_gripper(robot_server.hostname)
        gripper.move(0.08, 0.05)  # start fully open

        result = gripper.grasp(0.04, 0.02, 10.0, epsilon_inner=0.02, epsilon_outer=0.02)
        assert result, "Gripper grasp should succeed when width is within epsilon"
        assert gripper.is_grasped, "is_grasped should be True after a successful grasp"


# ---------------------------------------------------------------------------
# Test 8 – Gripper grasp failure
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_gripper_grasp_failure():
    """
    Grasp at a width slightly above the physical maximum (0.08 m).  The gripper
    can only open to 0.08 m, so it settles there.  The epsilon window around the
    commanded 0.09 m does not cover 0.08 m, so the server returns failure and
    franky raises CommandException.
    """
    with sim_server_context() as robot_server:
        gripper = make_gripper(robot_server.hostname)
        # Commanded 0.09 m, physical limit is 0.08 m:
        # in_range = 0.09 - 0.005 <= 0.08 <= 0.09 + 0.005  →  0.085 <= 0.08  →  False
        with pytest.raises(franky.CommandException):
            gripper.grasp(0.09, 0.02, 10.0, epsilon_inner=0.005, epsilon_outer=0.005)
        assert not gripper.is_grasped, "is_grasped should be False after a failed grasp"


# ---------------------------------------------------------------------------
# Test 9 – Gripper stop
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_gripper_stop():
    """
    Issue stop on an idle gripper; the server should reply with kSuccess and
    franky should return True.
    """
    with sim_server_context() as robot_server:
        gripper = make_gripper(robot_server.hostname)
        gripper.homing()
        result = gripper.stop()
        assert result, "Gripper stop should return True"


# ---------------------------------------------------------------------------
# Test 10 – Motion reuse is rejected
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_motion_reuse_raises():
    """
    Motions maintain internal state and must not be executed more than once.
    Reusing a motion object should raise MotionReuseException, both for
    synchronous moves and when preempting an asynchronous motion.
    """
    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        motion = franky.JointWaypointMotion(
            [franky.JointWaypoint([-0.1, 0.1, 0.1, -1.5, 0.1, 1.6, 0.8])]
        )
        robot.move(motion)
        with pytest.raises(franky.MotionReuseException):
            robot.move(motion)

        # Reuse as a preempting motion of an asynchronous move must also fail.
        async_motion = franky.JointWaypointMotion(
            [franky.JointWaypoint([0.1, -0.1, -0.1, -1.6, -0.1, 1.5, 0.7])]
        )
        robot.move(async_motion, asynchronous=True)
        with pytest.raises(franky.MotionReuseException):
            robot.move(motion, asynchronous=True)
        robot.join_motion()

        # A fresh motion instance still works after the failed attempts.
        robot.move(
            franky.JointWaypointMotion(
                [franky.JointWaypoint([0.0, 0.0, 0.0, -1.57, 0.0, 1.57, 0.785])]
            )
        )


# ---------------------------------------------------------------------------
# Test 11 – End-effector and stiffness frames from Affine
# ---------------------------------------------------------------------------


@pytest.mark.timeout(20)
def test_set_ee_and_k_from_affine():
    """
    set_ee and set_k accept a franky.Affine and send it in the column-major
    layout libfranka expects. The robot state must report the same frames, and
    the end-effector pose must move accordingly. The flat-array overloads keep
    working.
    """
    # Rotation and translation are both non-trivial, so a row-/column-major mix-up shows.
    ne_t_ee = franky.Affine(
        [0.01, -0.02, 0.15], [0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)]
    )
    ee_t_k = franky.Affine(
        [0.0, 0.03, 0.05], [np.sin(np.pi / 12), 0.0, 0.0, np.cos(np.pi / 12)]
    )

    def ee_frame(state):
        # libfranka < 0.8 has no NE frame and sets F_T_EE directly.
        return state.NE_T_EE if hasattr(state, "NE_T_EE") else state.F_T_EE

    def wait_for_frames(robot, ee, k, timeout=1.0):
        # State packets sent before the set_* commands were handled may still be queued.
        deadline = time.monotonic() + timeout
        while True:
            state = robot.state
            if (
                np.allclose(ee_frame(state).matrix, ee, atol=1e-9)
                and np.allclose(state.EE_T_K.matrix, k, atol=1e-9)
            ) or time.monotonic() > deadline:
                return state
            time.sleep(0.01)

    with sim_server_context() as robot_server:
        robot = make_robot(robot_server.hostname)

        state = robot.state
        o_t_ee_before = robot.current_pose.end_effector_pose
        ee_t_ee_new = ee_frame(state).inverse * ne_t_ee

        robot.set_ee(ne_t_ee)
        robot.set_k(ee_t_k)

        state = wait_for_frames(robot, ne_t_ee.matrix, ee_t_k.matrix)
        np.testing.assert_allclose(ee_frame(state).matrix, ne_t_ee.matrix, atol=1e-9)
        np.testing.assert_allclose(state.EE_T_K.matrix, ee_t_k.matrix, atol=1e-9)
        np.testing.assert_allclose(
            robot.current_pose.end_effector_pose.matrix,
            (o_t_ee_before * ee_t_ee_new).matrix,
            atol=1e-3,
        )

        # The flat-array overloads take the column-major matrix and stay available.
        robot.set_ee(list(np.eye(4).flatten(order="F")))
        robot.set_k(list(ne_t_ee.matrix.flatten(order="F")))
        state = wait_for_frames(robot, np.eye(4), ne_t_ee.matrix)
        np.testing.assert_allclose(ee_frame(state).matrix, np.eye(4), atol=1e-9)
        np.testing.assert_allclose(state.EE_T_K.matrix, ne_t_ee.matrix, atol=1e-9)
