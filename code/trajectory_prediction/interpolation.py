from __future__ import annotations

import os
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from code.common.contracts import KeyframeSequence, Trajectory
from code.object_hand_estimation.mano import mano_forward


def _min_jerk(t: np.ndarray) -> np.ndarray:
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def _interp_transform(a: np.ndarray, b: np.ndarray, values: np.ndarray) -> np.ndarray:
    translations = a[:3, 3] + values[:, None] * (b[:3, 3] - a[:3, 3])
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack((a[:3, :3], b[:3, :3]))))
    rotations = slerp(values).as_matrix()
    transforms = np.repeat(np.eye(4)[None], len(values), axis=0)
    transforms[:, :3, :3] = rotations
    transforms[:, :3, 3] = translations
    return transforms


def _linear(t: np.ndarray) -> np.ndarray:
    return t


def _points(transform: np.ndarray, local: np.ndarray) -> np.ndarray:
    return local @ transform[:3, :3].T + transform[:3, 3]


def interpolate_keyframes(
    sequence: KeyframeSequence,
    fps: int = 30,
    profile: str = "min_jerk",
) -> Trajectory:
    if profile not in {"min_jerk", "linear"}:
        raise ValueError(f"unsupported interpolation profile: {profile}")
    duration = float(np.clip(sequence.primitive_count * 0.8, 3.0, 6.0))
    total_frames = int(round(duration * fps))
    segments = len(sequence.frames) - 1
    boundaries = np.rint(np.linspace(0, total_frames - 1, segments + 1)).astype(int)
    keyframe_positions = np.stack(
        [frame.hand_transform[:3, 3] for frame in sequence.frames]
    )
    if profile == "linear":
        wrist_positions = np.empty((total_frames, 3), dtype=np.float64)
        for index in range(segments):
            start, end = boundaries[index], boundaries[index + 1]
            values = np.linspace(0.0, 1.0, end - start + 1)
            wrist_positions[start:end + 1] = (
                keyframe_positions[index]
                + values[:, None] * (keyframe_positions[index + 1] - keyframe_positions[index])
            )
    else:
        wrist_positions = CubicSpline(
            boundaries, keyframe_positions, axis=0, bc_type="clamped"
        )(np.arange(total_frames))
    hand_parts, object_parts, pose_parts = [], [], []
    primitive_types: list[str] = []
    attached_parts = []
    for index, (left, right) in enumerate(zip(sequence.frames[:-1], sequence.frames[1:])):
        count = boundaries[index + 1] - boundaries[index] + 1
        tau = np.linspace(0.0, 1.0, count)
        values = _linear(tau) if profile == "linear" else _min_jerk(tau)
        hands = _interp_transform(left.hand_transform, right.hand_transform, values)
        hands[:, :3, 3] = wrist_positions[boundaries[index]:boundaries[index + 1] + 1]
        if left.object_attached and right.object_attached:
            relative = np.linalg.inv(left.hand_transform) @ left.object_transform
            objects = hands @ relative
        else:
            objects = _interp_transform(left.object_transform, right.object_transform, values)
        poses = left.hand_pose + values[:, None] * (right.hand_pose - left.hand_pose)
        attached = np.full(count, left.object_attached and right.object_attached, dtype=bool)
        if right.object_attached:
            attached[-1] = True
        normal, offset = sequence.table_plane[:3], sequence.table_plane[3]
        for frame_index in range(count):
            hand_min = np.min(_points(hands[frame_index], sequence.hand_vertices_local) @ normal + offset)
            object_min = np.min(_points(objects[frame_index], sequence.object_points_local) @ normal + offset)
            shift = max(0.0, -float(min(hand_min, object_min)))
            if shift:
                hands[frame_index, :3, 3] += normal * shift
                if attached[frame_index]:
                    relative = np.linalg.inv(left.hand_transform) @ left.object_transform
                    objects[frame_index] = hands[frame_index] @ relative
                else:
                    objects[frame_index, :3, 3] += normal * shift
        start = 0 if index == 0 else 1
        hand_parts.append(hands[start:])
        object_parts.append(objects[start:])
        pose_parts.append(poses[start:])
        primitive_types.extend([right.primitive] * (count - start))
        attached_parts.append(attached[start:])
    hand_transforms = np.concatenate(hand_parts)
    object_transforms = np.concatenate(object_parts)
    hand_poses = np.concatenate(pose_parts)
    mano_model_path = os.environ.get("MANO_MODEL_PATH")
    if not mano_model_path:
        raise RuntimeError("MANO_MODEL_PATH not set, cannot compute per-frame vertices")
    started = time.perf_counter()
    hand_vertices_per_frame = np.zeros(
        (len(hand_transforms), 778, 3), dtype=np.float32
    )
    for index, (hand_transform, hand_pose) in enumerate(
        zip(hand_transforms, hand_poses)
    ):
        vertices_local, joints_local, _ = mano_forward(
            mano_model_path,
            global_orient=np.zeros(3, dtype=np.float32),
            hand_pose=hand_pose,
            betas=sequence.betas,
            is_right=sequence.is_right,
        )
        # Match hand_estimation wrist alignment:
        # 1. MANO returns vertices and joints around its shaped rest wrist.
        # 2. The interpolated transform translation is the target wrist position.
        # 3. Remove joints_local[0] before applying the interpolated rotation.
        # 4. Adding the target translation then places joint 0 exactly at the wrist.
        hand_vertices_per_frame[index] = (
            (vertices_local - joints_local[0]) @ hand_transform[:3, :3].T
            + hand_transform[:3, 3]
        )
    elapsed = time.perf_counter() - started
    print(
        f"per-frame MANO: T={len(hand_transforms)} frames, vertices shape "
        f"{hand_vertices_per_frame.shape}, elapsed {elapsed:.2f}s"
    )
    return Trajectory(
        hand_transforms=hand_transforms, object_transforms=object_transforms,
        hand_poses=hand_poses, primitive_types=primitive_types,
        object_attached=np.concatenate(attached_parts), table_plane=sequence.table_plane,
        hand_vertices_local=sequence.hand_vertices_local,
        hand_vertices_per_frame=hand_vertices_per_frame,
        object_points_local=sequence.object_points_local,
        mano_faces=sequence.mano_faces,
        fps=fps,
    )
