# 🫨 Impedance Control

In addition to the [trajectory control modes](trajectory-control.md), franky also provides
client-side impedance controllers in torque mode.

If you want to command joint torques directly instead of using a spring-damper
law, see [Torque Control](torque-control.md).

There are two variants for both joint-space and Cartesian impedance:

- `JointImpedanceMotion` and `CartesianImpedanceMotion` are fixed-target motions.
  They interpret a target once at motion start and then regulate toward it.
- `JointImpedanceTrackingMotion` and `CartesianImpedanceTrackingMotion` keep the
  same controller alive while consuming updated references online.

The tracking variants are useful when the desired reference changes every
control cycle, for example for manual guidance, teleoperation, or virtual
fixtures. In Python, the recommended interface for these use cases is
`JointImpedanceTracker` or `CartesianImpedanceTracker`.

The Cartesian impedance controllers also implement the main features of the Cartesian controller of the
[CRISP controllers](https://github.com/learnsyslab/crisp_controllers), such as
operational space control and reference filtering; see
[Operational Space Control and CRISP Features](#operational-space-control-and-crisp-features)
and the [Deploying Learned Policies](policy-deployment.md) tutorial.

When using the tracking motions directly, references and gains are updated at
runtime through `set_reference()` and `set_gains()`, which validate their
inputs and forward them to the control loop. The corresponding
`get_reference()` and `get_gains()` methods return copies of the last
commanded values, so mutating a returned object has no effect until it is
passed back to the setter:

```python
gains = motion.get_gains()
gains.stiffness = [100.0] * 7
motion.set_gains(gains)
```

## Joint Impedance Control

Joint-space impedance can be used either as a fixed posture controller

```python
from franky import JointImpedanceMotion

motion = JointImpedanceMotion(
    target=[0.0, -0.6, 0.0, -2.2, 0.0, 1.7, 0.7],
    stiffness=[600.0] * 7,
    damping=[50.0] * 7,
)
```

or as a tracking controller with online reference updates:

```python
from franky import JointImpedanceTracker

with JointImpedanceTracker(
    robot,
    stiffness=[600.0] * 7,
    damping=[50.0] * 7,
    period=0.01,
) as tracker:
    while tracker.tick():
        tracker.set_target(
            [0.0, -0.6, 0.0, -2.2, 0.0, 1.7, 0.7],
            dq=[0.0] * 7,
        )
```

Joint tracking targets can optionally include feedforward torques `tau_ff`. This is
added on top of any `constant_torque_offset` configured on the tracker itself.

All joint-space impedance motions (`JointImpedanceMotion`, `JointImpedanceTrackingMotion`,
and `JointImpedanceTracker`) support optional friction compensation. Coulomb and viscous
terms are added as feedforward terms to the commanded torque each cycle and clamped per joint:

```python
from franky import FrictionCompensationParams

# Use friction compensation to get a smooth zero-g mode kinesthetic demonstrations
with JointImpedanceTracker(
    robot,
    stiffness=[0.0] * 7,
    damping=[0.0] * 7,
    friction=FrictionCompensationParams(
        coulomb=[0.5, 0.5, 0.4, 0.4, 0.3, 0.3, 0.2],   # [Nm]
        viscous=[0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05], # [Nms/rad]
        max_torque=[2.0] * 7,  # per-joint clamp [Nm]
    ),
    period=0.01,
) as tracker:
    ...
```

The Coulomb term uses a smooth sign approximation controlled by
`FrictionCompensationParams.velocity_epsilon` (default `0.03 rad/s`). Either or both
terms can be omitted; unset terms default to zero. `CartesianImpedanceTracker` accepts
the same `friction=` object.

Joint impedance can additionally be shaped in Cartesian space. Passing
`cartesian_stiffness` (a 6-vector `[x, y, z, rx, ry, rz]` at the end effector,
expressed in the base frame) adds `J^T diag(cartesian_stiffness) J` on top of
the joint-space stiffness each cycle, with `cartesian_damping` handled likewise
(critical damping when omitted). This is useful to stay compliant about a joint
posture while stiffening a specific Cartesian direction:

```python
with JointImpedanceTracker(
    robot,
    stiffness=[20.0] * 7,
    cartesian_stiffness=[800.0, 800.0, 0.0, 0.0, 0.0, 0.0],  # stiff in x/y only
    period=0.01,
) as tracker:
    ...
```

Both trackers support updating impedance gains at runtime via `set_gains()`.
Changes are smoothed in the RT loop using exponential interpolation, so abrupt
stiffness steps are avoided automatically.

All torque-mode motions accept a `max_delta_tau` parameter that limits the
commanded torque change per control cycle in Nm, which can help avoid
discontinuity errors from abrupt torque steps.

## Cartesian Impedance Control

Cartesian impedance follows the same split.

With `target_type=ReferenceType.Relative`, the offset starts from the measured end-effector
pose when the motion begins. `axes` selects the directions of the offset as
described in [Choosing the axes](trajectory-control.md#choosing-the-axes). It is independent
of `use_local_frame`, which controls the stiffness axes. `target_twist` always uses base
axes, like the references of the tracking controllers.

```python
from franky import Affine, CartesianImpedanceMotion, ReferenceType

motion = CartesianImpedanceMotion(
    target=Affine([0.45, 0.0, 0.35]),
    target_type=ReferenceType.Absolute,
    translational_stiffness=1200.0,
    rotational_stiffness=80.0,
)
```

```python
from franky import (
    Affine,
    CartesianImpedanceTracker,
    PostureTask,
    Twist,
)

with CartesianImpedanceTracker(
    robot,
    translational_stiffness=1200.0,
    rotational_stiffness=80.0,
    posture_task=PostureTask([0.0, -0.6, 0.0, -2.2, 0.0, 1.7, 0.7], stiffness=10.0),
    max_delta_tau=0.5,
    period=0.01,
) as tracker:
    while tracker.tick():
        tracker.set_target(
            Affine([0.45, 0.0, 0.35]),
            Twist([0.0, 0.0, 0.05], [0.0, 0.0, 0.0]),
        )
```

For Cartesian tracking, the twist argument to `set_target` is optional. When provided, it is
interpreted as the desired end-effector twist in the base frame, so the damping
term acts on twist error instead of damping all motion toward zero.

When a `period` is configured, `tracker.tick()` maintains that loop rate using
`time.perf_counter()` internally and compensates for the time spent in the loop
body. `tracker.elapsed_time` and `tracker.tick_count` are available for
time-based target generation.

By default, Cartesian damping is chosen internally as critically damped with
respect to the requested stiffness. When that is not enough — high-stiffness
configurations often need more — the damping can be set explicitly through
`CartesianImpedanceGains`, either isotropically or per axis:

```python
from franky import CartesianImpedanceGains

# Isotropic stiffness with explicit (over-)damping:
tracker.motion.set_gains(
    CartesianImpedanceGains.isotropic(
        1200.0, 80.0, translational_damping=140.0, rotational_damping=18.0
    )
)

# Or fully anisotropic diagonal gains, ordered [x, y, z, rx, ry, rz]:
tracker.motion.set_gains(
    CartesianImpedanceGains.diagonal(
        [1200, 1200, 1200, 80, 80, 80],
        [140, 140, 140, 18, 18, 18],
    )
)
```

The tracker also exposes damping directly: `tracker.set_gains(damping=[...])` pins a full
6-vector, and `tracker.set_gains(damping=franky.CRITICAL)` unpins it. Damping is all-or-nothing
and omitting it means critical. A stiffness change re-criticals damping unless `damping` is
passed in the same call. `JointImpedanceTracker.set_gains` follows the same rule with 7-vectors.

Cartesian impedance motions also support optional secondary objectives projected
into the Jacobian nullspace, so they bias the redundant arm posture without
changing the Cartesian task to first order. Pass a `posture_task` (a
`PostureTask`) to regulate toward a joint posture, and/or a `manipulability_task`
(a `ManipulabilityTask`) to maximize manipulability; at most one of each is
supported. A `PostureTask`'s per-joint stiffness can weight joints differently or
exclude them (zero stiffness). Keep in mind that the projection spreads the
resulting torque over all joints participating in the self-motion: pushing a
single joint biases the whole null-space posture rather than moving that joint
alone.

```python
from franky import ManipulabilityTask, PostureTask

with CartesianImpedanceTracker(
    robot,
    translational_stiffness=200.0,
    rotational_stiffness=10.0,
    posture_task=PostureTask(robot.current_joint_state.position, stiffness=2.0),
    manipulability_task=ManipulabilityTask(gain=5.0, max_torque=1.0),
    period=0.01,
) as tracker:
    ...
```

The task set is fixed at construction, but the gains can be retuned online:
`tracker.set_gains(posture_stiffness=...)` (scalar or 7-vector) nudges just the
posture stiffness, or `tracker.set_gains(nullspace_gains=NullspaceGains(...))`
replaces the full posture + manipulability gains. Retuning a gain for a task that
was not configured at construction raises.

`CartesianImpedanceTracker` also accepts `translational_error_clip` and
`rotational_error_clip` (each a 3-vector in m and rad respectively) to hard-clip
the pose error fed into the spring law, which can prevent large torque spikes
when the reference jumps.

## Operational Space Control and CRISP Features

The Cartesian impedance controller implements the main features of the Cartesian controller of the
[CRISP controllers](https://github.com/learnsyslab/crisp_controllers)
([San José Pro et al., 2025](https://arxiv.org/abs/2509.06819)) for deploying
learning-based policies and teleoperation; friction compensation and CRISP's other
controllers are not included. All of the following options are
available on `CartesianImpedanceMotion`, `CartesianImpedanceTrackingMotion`,
and `CartesianImpedanceTracker`.

To get CRISP's default configuration in one call, use `CRISPTracker` (Python only).
New to these features? The [Deploying Learned Policies](policy-deployment.md)
tutorial introduces them step by step, and
`crisp_tracker.py` in the [examples folder](https://github.com/TimSchneider42/franky/tree/master/examples)
is a runnable starting point (`python examples/crisp_tracker.py --sim` runs it in franky-sim).

### Reference and state filtering

Learned policies and teleoperation devices typically publish targets at a much
lower rate than the 1 kHz control loop, and each new target is a discontinuous
jump. Pass an `ImpedanceFilterParams` to smooth them (and, optionally, the
measured joint state and the commanded torque) with first-order exponential
filters. Each field is a time constant in seconds; unset filters are disabled:

```python
from franky import CartesianImpedanceTracker, ImpedanceFilterParams

with CartesianImpedanceTracker(
    robot,
    filters=ImpedanceFilterParams(
        target_pose_time_constant=0.05,     # smooth 20 Hz policy actions
        dq_time_constant=0.005,             # low-pass velocity noise out of the damping term
        output_torque_time_constant=0.002,  # low-pass the torque command
    ),
    period=0.05,
) as tracker:
    while tracker.tick():
        tracker.set_target(policy_action())
```

The target position is smoothed with an exponential moving average and the
target orientation via slerp, so a target jump becomes a smooth approach
trajectory. Filtering the measured joint positions (`q_time_constant`) makes
the controller recompute the end-effector pose and all model quantities from
the filtered positions, keeping everything consistent.

### Operational space control

By default, the stiffness and damping terms are applied directly as a wrench
(classical Cartesian impedance control). With `use_operational_space=True`,
they are treated as a desired task-space acceleration and shaped by the
task-space inertia `Lambda = (J M^-1 J^T)^-1` instead, which decouples the
apparent Cartesian dynamics from the arm configuration at the cost of
amplifying model errors. `task_inertia_regularization` (default `0.01`)
bounds `Lambda` near singularities via damped inversion; it also applies to
the acceleration feedforward and the dynamic nullspace projector.

### Nullspace projector selection

`nullspace_projector_type` selects how secondary-task torques are kept out of
the Cartesian task:

- `NullspaceProjectorType.Kinematic` (default): `I - J^+ J`; secondary tasks
  cause no end-effector velocity to first order.
- `NullspaceProjectorType.Dynamic`: the dynamically consistent projector
  `I - J^T Lambda J M^-1`; secondary tasks cause no end-effector acceleration.
- `NullspaceProjectorType.NoProjection`: no projection; the secondary tasks act
  as a soft joint-space objective in parallel with the Cartesian task.

### End-effector frame stiffness

With `use_local_frame=True`, the pose error, error clips, and stiffness axes
are expressed in the end-effector frame instead of the base frame, so
anisotropic gains act along the tool axes — for example, soft along the tool
z-axis for insertion tasks. References (`target_twist`, `target_acceleration`,
and `target_wrench`) remain specified in the base frame and are rotated
internally.

### Wrench feedforward

A Cartesian reference can carry a feedforward wrench the end effector should
exert on the environment (base frame, `[fx, fy, fz, tx, ty, tz]` in N and Nm).
It is added on top of the impedance wrench through `J^T`, so the controller
keeps tracking the target while pushing:

```python
tracker.set_target(pose, wrench=[0.0, 0.0, -5.0, 0.0, 0.0, 0.0])  # press down with 5 N
```

Unlike `force_constraints`, which replaces the impedance wrench on an axis
entirely, the feedforward wrench adds to it.

### Streaming the posture target

When a `PostureTask` is configured, its target posture can be streamed at
runtime alongside the gains, e.g. to follow a teleoperation leader arm's
configuration in the nullspace:

```python
tracker.set_gains(posture_target=leader_arm_configuration)
```

Like all gain updates, the new target is smoothed in the RT loop.

Finally, `compensate_coriolis=False` disables the model-based Coriolis
feedforward (enabled by default; gravity is always compensated by the robot
itself).

## Ending a Torque Motion

Unlike the trajectory-based motions, impedance (torque) motions never signal
completion on their own, and `Robot.stop()` preempts the control loop with a
`ControlException` rather than ramping down. To end a torque loop cleanly, use
`TorqueStopMotion`. It blends the last commanded torque into a zero-stiffness
joint-damping law — so it yields to the arm's current pose instead of snapping
to a target — brings the arm to rest, and then finishes. Enqueue it to preempt a
running impedance motion:

```python
from franky import TorqueStopMotion

robot.move(TorqueStopMotion())
```

or attach it as a reaction so the arm damps out automatically once a condition is
met (as with any reaction, the reaction motion must use the same control mode, so
it must itself be a torque motion):

```python
from franky import Measure, Reaction, TorqueStopMotion

motion.add_reaction(Reaction(Measure.FORCE_Z > 20.0, TorqueStopMotion()))
```

`TorqueStopMotion` also finishes after `max_duration` regardless of velocity, so
a sustained external push can never make the stop hang.
