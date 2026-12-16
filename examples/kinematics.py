"""Trace the same circle with joint 7 fixed and with the elbow swivel fixed.

The swivel angle describes how the elbow rotates about the shoulder-to-wrist
axis. This example runs entirely offline.
"""

import numpy as np

from franky import Affine, kinematics as kin
from franky.kinematics import RedundancyParameter


def follow_path(targets, start, **options):
    joints = [start]
    for i, target in enumerate(targets, start=1):
        # Seed each solve with the previous solution to stay on a nearby branch.
        q = kin.inverse_kinematics_nearest(
            target, joints[-1], max_distance=0.05, **options
        )
        if q is None:
            raise RuntimeError(f"No nearby solution at waypoint {i}")
        joints.append(q)
    return np.array(joints)


if __name__ == "__main__":
    start = np.array([0.2, -0.6, 0.3, -1.9, 0.4, 1.5, 0.7])
    pose = kin.forward_kinematics(start)

    # Trace a circle of radius 12 cm in the base XY plane at constant orientation.
    targets = []
    for angle in np.linspace(0, 2 * np.pi, 101)[1:]:
        matrix = pose.matrix.copy()
        matrix[:2, 3] += 0.12 * np.array([np.cos(angle) - 1, np.sin(angle)])
        targets.append(Affine(matrix))

    # By default, IK holds joint 7 at the seed's angle.
    fixed_q7 = follow_path(targets, start)
    fixed_swivel = follow_path(
        targets,
        start,
        parameter=RedundancyParameter.Swivel,
        redundancy_value=kin.swivel_angle(start),
    )

    print("Angle ranges along the circle (max - min) [degrees]")
    print("Fixed       Joint 7    Swivel    Largest joint range")
    for label, path in [("Joint 7", fixed_q7), ("Swivel", fixed_swivel)]:
        swivel = np.unwrap([kin.swivel_angle(q) for q in path])
        joint_ranges = np.degrees(np.ptp(path, axis=0))
        swivel_range = np.degrees(np.ptp(swivel))
        print(
            f"{label:<10}{joint_ranges[6]:9.2f}{swivel_range:10.2f}{joint_ranges.max():23.2f}"
        )
