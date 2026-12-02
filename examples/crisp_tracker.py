"""Track a low-rate "policy" with a CRISP-configured Cartesian impedance controller.

Run in simulation with ``--sim`` (requires ``pip install franky-sim``) or on a real robot with ``--host``.
See the "Deploying Learned Policies" chapter of the guide for a step-by-step walkthrough.
"""

import contextlib
import math
from argparse import ArgumentParser

import numpy as np

from franky import Affine, CRISPTracker, RealtimeConfig, Robot

POLICY_RATE = 20.0  # Hz, typical for learned policies


def circle_policy(center: np.ndarray, t: float, radius=0.05, period=4.0) -> np.ndarray:
    """Stand-in for a learned policy: a point on a horizontal circle starting at ``center``."""
    angle = 2.0 * math.pi * t / period
    return center + radius * np.array([math.cos(angle) - 1.0, math.sin(angle), 0.0])


@contextlib.contextmanager
def connect(args):
    if args.sim:
        from franky_sim import SimulationServer
        from franky_sim.mujoco_simulator import MujocoSimulator

        with MujocoSimulator(enable_visualization=not args.headless) as sim:
            robot_model = sim.add_robot()
            with SimulationServer(sim) as server:
                server.run_async()
                yield Robot(robot_model.hostname, realtime_config=RealtimeConfig.Ignore)
    else:
        robot = Robot(args.host)
        robot.recover_from_errors()
        yield robot


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--host", default="172.16.0.2", help="FCI IP of the robot")
    parser.add_argument("--sim", action="store_true", help="run in franky-sim instead")
    parser.add_argument("--headless", action="store_true", help="no simulator window")
    parser.add_argument("--duration", type=float, default=12.0, help="seconds to run")
    parser.add_argument(
        "--operational-space", action="store_true", help="use operational space control"
    )
    parser.add_argument(
        "--press", type=float, default=0.0, help="downward feedforward force in N"
    )
    args = parser.parse_args()

    with connect(args) as robot:
        start = robot.current_cartesian_state.pose.end_effector_pose
        center = np.array(start.translation).flatten()
        wrench = [0.0, 0.0, -args.press, 0.0, 0.0, 0.0] if args.press > 0.0 else None

        # CRISP's default Cartesian impedance configuration; keyword arguments override it.
        with CRISPTracker(
            robot,
            use_operational_space=args.operational_space,
            period=1.0 / POLICY_RATE,
        ) as tracker:
            while tracker.tick() and tracker.elapsed_time < args.duration:
                target = Affine(
                    circle_policy(center, tracker.elapsed_time), start.quaternion
                )
                tracker.set_target(target, wrench=wrench)

        end = np.array(
            robot.current_cartesian_state.pose.end_effector_pose.translation
        ).flatten()
        print(
            f"Done after {tracker.tick_count} policy steps, final offset from start: {end - center}"
        )
