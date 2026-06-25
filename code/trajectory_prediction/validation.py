from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from code.common.contracts import Trajectory


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    max_velocity_delta_mps: float
    max_angular_velocity_delta_radps: float
    max_relative_transform_error: float
    minimum_clearance_m: float
    errors: list[str]


def _world_points(transform: np.ndarray, local: np.ndarray) -> np.ndarray:
    return local @ transform[:3, :3].T + transform[:3, 3]


def validate_trajectory(trajectory: Trajectory) -> ValidationResult:
    fps = trajectory.fps
    positions = trajectory.hand_transforms[:, :3, 3]
    velocities = np.diff(positions, axis=0) * fps
    velocity_delta = np.linalg.norm(np.diff(velocities, axis=0), axis=1)
    max_velocity_delta = float(np.max(velocity_delta)) if velocity_delta.size else 0.0
    rotations = Rotation.from_matrix(trajectory.hand_transforms[:, :3, :3])
    relative_rotations = rotations[:-1].inv() * rotations[1:]
    angular_velocity = relative_rotations.as_rotvec() * fps
    angular_delta = np.linalg.norm(np.diff(angular_velocity, axis=0), axis=1)
    max_angular_delta = float(np.max(angular_delta)) if angular_delta.size else 0.0

    attached_indices = np.flatnonzero(trajectory.object_attached)
    relative_errors = []
    reference = None
    previous = None
    for index in attached_indices:
        relative = np.linalg.inv(trajectory.hand_transforms[index]) @ trajectory.object_transforms[index]
        if previous is None or index != previous + 1:
            reference = relative
        relative_errors.append(float(np.max(np.abs(relative - reference))))
        previous = index
    max_relative_error = max(relative_errors, default=0.0)

    normal, offset = trajectory.table_plane[:3], trajectory.table_plane[3]
    minimum = float("inf")
    for hand_transform, object_transform in zip(trajectory.hand_transforms, trajectory.object_transforms):
        minimum = min(
            minimum,
            float(np.min(_world_points(hand_transform, trajectory.hand_vertices_local) @ normal + offset)),
            float(np.min(_world_points(object_transform, trajectory.object_points_local) @ normal + offset)),
        )
    errors = []
    if max_velocity_delta >= 0.5:
        errors.append(f"adjacent velocity delta {max_velocity_delta:.6f} >= 0.5 m/s")
    if max_relative_error >= 1e-5:
        errors.append(f"attached relative transform error {max_relative_error:.3e} >= 1e-5")
    if minimum < -1e-6:
        errors.append(f"minimum table clearance {minimum:.3e} < -1e-6")
    return ValidationResult(not errors, max_velocity_delta, max_angular_delta, max_relative_error, minimum, errors)
