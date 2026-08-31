# Analytical Kinematics

`franky.kinematics` uses nominal Franka geometry and works offline. For forward kinematics and Jacobians that account for an individual robot's calibration, use `robot.model`.

Run the examples in order. Angles are in radians and distances in meters.

## Forward kinematics and Jacobians

Start with a joint configuration and compute the flange pose relative to the robot base.

```python
import numpy as np
from franky import Affine, kinematics as kin

q = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])
pose = kin.forward_kinematics(q)
```

To work at a tool tip, pass the same flange-to-tool transform as `f_t_ee` to forward kinematics, inverse kinematics, and the Jacobian.

The geometric Jacobian maps joint velocities to linear and angular velocity in the base frame. For example, rotate only joint 1 at 0.1 rad/s.

```python
dq = np.array([0.1, 0, 0, 0, 0, 0, 0])
twist = kin.jacobian(q) @ dq
linear, angular = twist[:3], twist[3:]  # m/s, rad/s
```

## Inverse kinematics

The arm has seven joints, so a target pose generally leaves one degree of freedom. By default, `inverse_kinematics` fixes joint 7 at the angle you supply and returns one configuration per valid branch.

```python
solutions = kin.inverse_kinematics(pose, q[6])
```

Use the `parameter` argument to fix joint 4, 5, or 6 instead. All four joint parameters yield up to eight solutions each. To specify elbow posture, use `parameter=kin.RedundancyParameter.Swivel` with an angle from `kin.swivel_angle(q)`. The swivel solver samples joint 7 and refines the roots it finds, yielding up to 16 solutions.

The default joint limits match the robots your franky installation can connect to: the FR3 with libfranka 0.10 or newer, the Panda otherwise. To use others, pass for example `options=kin.IKOptions(joint_limits=kin.PANDA_JOINT_LIMITS)`.

## Following a Cartesian path

`inverse_kinematics_nearest` chooses the solution that minimizes the largest absolute change in any joint from the seed. By default, it holds joint 7 at the seed's value. Use each solution as the next seed to follow a path.

This example moves the target 2 cm along the base x-axis in 1 mm steps. If no solution keeps every joint change within 0.05 rad, the loop stops and reports the failed step.

```python
path = [q]
for step in range(1, 21):
    target = pose.matrix.copy()
    target[0, 3] += step * 0.001
    joints = kin.inverse_kinematics_nearest(Affine(target), path[-1], max_distance=0.05)
    if joints is None:
        raise RuntimeError(f"No nearby IK solution at step {step}")
    path.append(joints)
```

For independent targets, `inverse_kinematics_nearest_batch` accepts one shared seed or a seed per target. It returns joint configurations and a validity mask.

On a connected robot, `robot.inverse_kinematics` and `robot.inverse_kinematics_nearest` use the current flange-to-end-effector transform. The latter also uses the current joint positions as its seed.

See the [Python API reference](../api/python.md#analytical-kinematics) for all solver options.
