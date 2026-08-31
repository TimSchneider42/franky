"""Offline tests for franky's analytical kinematics bindings."""

import numpy as np
import pytest

from franky import Affine, kinematics as kin
from franky.kinematics import RedundancyParameter as Parameter

Q = np.array([0.2, -0.6, 0.3, -1.9, 0.4, 1.5, 0.7])
TOOL = Affine([0.05, -0.02, 0.14], [0.0, 0.0, np.sin(0.35), np.cos(0.35)])
ATOL = 1e-6


@pytest.mark.parametrize("f_t_ee", [Affine(), TOOL], ids=["flange", "tool"])
@pytest.mark.parametrize(
    "parameter, value",
    [
        (Parameter.Q4, Q[3]),
        (Parameter.Q5, Q[4]),
        (Parameter.Q6, Q[5]),
        (Parameter.Q7, Q[6]),
        (Parameter.Swivel, kin.swivel_angle(Q)),
    ],
)
def test_kinematics_round_trip(parameter, value, f_t_ee):
    pose = kin.forward_kinematics(Q, f_t_ee)
    solutions = kin.inverse_kinematics(pose, value, parameter, f_t_ee)
    assert np.any(np.max(np.abs(solutions - Q), axis=1) < ATOL)
    for solution in solutions:
        actual = kin.forward_kinematics(solution, f_t_ee)
        np.testing.assert_allclose(actual.matrix, pose.matrix, atol=ATOL, rtol=0)


def test_unreachable_pose():
    pose = Affine([10.0, 0.0, 0.0])
    assert kin.inverse_kinematics(pose, Q[6]).shape == (0, 7)
    assert kin.inverse_kinematics_nearest(pose, Q) is None


def test_custom_joint_limits_exclude_requested_angle():
    pose = kin.forward_kinematics(Q)
    lower, upper = kin.PANDA_JOINT_LIMITS
    upper = upper.copy()
    upper[6] = Q[6] - 0.1
    options = kin.IKOptions(joint_limits=(lower, upper))
    assert kin.inverse_kinematics(pose, Q[6], options=options).shape == (0, 7)


def test_nearest_limits_largest_joint_change():
    pose = kin.forward_kinematics(Q)
    seed = Q.copy()
    seed[:2] += 0.1
    nearest = kin.inverse_kinematics_nearest(pose, seed, max_distance=0.11)
    np.testing.assert_allclose(nearest, Q, atol=ATOL, rtol=0)
    assert kin.inverse_kinematics_nearest(pose, seed, max_distance=0.09) is None


def test_batch_with_shared_seed_matches_scalar():
    other = Q.copy()
    other[0] += 0.2
    poses = [kin.forward_kinematics(q) for q in (Q, other)]
    expected = [kin.inverse_kinematics_nearest(pose, Q) for pose in poses]
    targets = np.stack([pose.matrix for pose in poses])
    solutions, valid = kin.inverse_kinematics_nearest_batch(targets, Q)
    assert valid.all()
    np.testing.assert_allclose(solutions, expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nearest_rejects_nonfinite_seed(invalid):
    pose = kin.forward_kinematics(Q)
    seed = Q.copy()
    seed[0] = invalid  # Keep the default redundancy parameter (joint 7) finite.

    assert kin.inverse_kinematics_nearest(pose, seed) is None
    assert kin.inverse_kinematics_nearest(pose, seed, max_distance=1e-6) is None

    solutions, valid = kin.inverse_kinematics_nearest_batch(
        [pose, pose], [seed, Q], num_threads=2
    )
    np.testing.assert_array_equal(valid, [False, True])
    assert np.isnan(solutions[0]).all()
    np.testing.assert_allclose(solutions[1], Q, atol=ATOL)


def test_swivel_nearest_considers_all_ten_solutions():
    # Five arms and their shoulder flips fit within the Panda limits.
    q = np.array(
        [0.901186, 0.263954, -1.26072, -0.331996, -0.026143, 1.895842, 2.547348]
    )
    pose = kin.forward_kinematics(q)
    angle = kin.swivel_angle(q)
    parameter = Parameter.Swivel
    options = kin.IKOptions(joint_limits=kin.PANDA_JOINT_LIMITS)
    solutions = kin.inverse_kinematics(pose, angle, parameter, options=options)
    assert solutions.shape == (10, 7)

    kwargs = dict(
        options=options,
        parameter=parameter,
        redundancy_value=angle,
        max_distance=1e-6,
    )
    for seed in solutions:
        nearest = kin.inverse_kinematics_nearest(pose, seed, **kwargs)
        np.testing.assert_allclose(nearest, seed, atol=1e-8, rtol=0)

    batch, valid = kin.inverse_kinematics_nearest_batch(
        [pose] * len(solutions), solutions, num_threads=2, **kwargs
    )
    assert valid.all()
    np.testing.assert_allclose(batch, solutions, atol=1e-8, rtol=0)


@pytest.mark.parametrize(
    "f_t_ee",
    [Affine(), TOOL, Affine([0.0, 0.0, 0.0], [0.0, np.sin(0.55), 0.0, np.cos(0.55)])],
    ids=["flange", "tool", "rotation-only"],
)
def test_jacobian_matches_finite_differences(f_t_ee):
    h = 1e-6
    expected = np.empty((6, 7))
    for j, step in enumerate(h * np.eye(7)):
        plus = kin.forward_kinematics(Q + step, f_t_ee).matrix
        minus = kin.forward_kinematics(Q - step, f_t_ee).matrix
        expected[:3, j] = (plus[:3, 3] - minus[:3, 3]) / (2 * h)

        # Extract base-frame angular velocity from the rotation over the 2h step.
        delta = plus[:3, :3] @ minus[:3, :3].T
        skew = (delta - delta.T) / (4 * h)
        expected[3:, j] = [skew[2, 1], skew[0, 2], skew[1, 0]]

    np.testing.assert_allclose(kin.jacobian(Q, f_t_ee), expected, atol=ATOL, rtol=0)
