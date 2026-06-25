from __future__ import annotations

import os

import numpy as np
from scipy.spatial.transform import Rotation

from code.common.contracts import GeometryEstimate, HandEstimate, KeyframeSequence, TrajectoryKeyframe
from code.object_hand_estimation.mano import mano_forward


GRASP_FLEXION_RAD = 0.45
GRASP_POSE = np.tile(np.asarray([0.0, 0.0, GRASP_FLEXION_RAD], dtype=np.float32), 15)
OPEN_POSE = np.zeros(45, dtype=np.float32)
# GRASP_POSE's z-axis fan shape is retained for future geometry-aware grasping.
# The current grasp uses the WiLoR hand pose because it looks naturally closed.


def _wrist_to_palm_offset_local(
    betas: np.ndarray, is_right: bool, hand_pose: np.ndarray, alpha: float = 0.8
) -> np.ndarray:
    """Return a partial wrist-to-palm offset for surface stand-off."""
    model_path = os.environ.get("MANO_MODEL_PATH")
    if not model_path:
        raise RuntimeError("MANO_MODEL_PATH not set, cannot compute palm offset")
    vertices, joints, _ = mano_forward(
        model_path, np.zeros(3, dtype=np.float32), hand_pose, betas, is_right
    )
    return alpha * (vertices.mean(axis=0) - joints[0])


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def _points_world(transform: np.ndarray, local: np.ndarray) -> np.ndarray:
    return local @ transform[:3, :3].T + transform[:3, 3]


def _clamp_frame(
    hand_transform: np.ndarray,
    object_transform: np.ndarray,
    hand_local: np.ndarray,
    object_local: np.ndarray,
    plane: np.ndarray,
    attached: bool,
    hand_object: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    normal, offset = plane[:3], float(plane[3])
    minima = [float(np.min(_points_world(hand_transform, hand_local) @ normal + offset))]
    minima.append(float(np.min(_points_world(object_transform, object_local) @ normal + offset)))
    shift = max(0.0, -min(minima))
    if shift:
        hand_transform = hand_transform.copy()
        hand_transform[:3, 3] += normal * shift
        if attached and hand_object is not None:
            object_transform = hand_transform @ hand_object
        else:
            object_transform = object_transform.copy()
            object_transform[:3, 3] += normal * shift
    return hand_transform, object_transform


def _table_axes(normal: np.ndarray) -> dict[str, np.ndarray]:
    normal = normal / np.linalg.norm(normal)
    camera_x = np.asarray([1.0, 0.0, 0.0])
    camera_y = np.asarray([0.0, 1.0, 0.0])
    x = camera_x - normal * np.dot(camera_x, normal)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(camera_y, normal)
    x /= np.linalg.norm(x)
    y = camera_y - normal * np.dot(camera_y, normal)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(normal, x)
    y /= np.linalg.norm(y)
    return {"x": x, "y": y, "z": normal}


def build_keyframes(
    primitives: list[dict[str, object]], geometry: GeometryEstimate, hand: HandEstimate
) -> KeyframeSequence:
    plane = np.asarray(geometry.table_plane.coefficients, dtype=np.float64)
    plane[:3] /= np.linalg.norm(plane[:3])
    normal = plane[:3]
    axes = _table_axes(normal)
    hand_rotation = Rotation.from_rotvec(np.asarray(hand.global_orient, dtype=np.float64)).as_matrix()
    grasp_pose = np.asarray(hand.hand_pose, dtype=np.float64).copy()
    wrist_to_palm = _wrist_to_palm_offset_local(hand.betas, hand.is_right, grasp_pose)
    wrist = np.asarray(hand.joints_camera[0], dtype=np.float64)
    hand_transform = _transform(hand_rotation, wrist)
    object_transform = _transform(np.eye(3), np.asarray(geometry.object_center, dtype=np.float64))
    hand_local = (np.asarray(hand.vertices_camera, dtype=np.float64) - wrist) @ hand_rotation
    object_local = np.asarray(geometry.object_points, dtype=np.float64) - geometry.object_center
    pose = np.asarray(hand.hand_pose, dtype=np.float64).copy()
    frames = [TrajectoryKeyframe(hand_transform, object_transform, pose, "start", False)]
    attached = False
    hand_object: np.ndarray | None = None

    def append(primitive: str, new_hand: np.ndarray, new_object: np.ndarray, new_pose: np.ndarray, is_attached: bool) -> None:
        clamped_hand, clamped_object = _clamp_frame(
            new_hand, new_object, hand_local, object_local, plane, is_attached, hand_object
        )
        frames.append(TrajectoryKeyframe(clamped_hand, clamped_object, new_pose.copy(), primitive, is_attached))

    for primitive in primitives:
        kind = str(primitive["type"])
        if kind == "approach":
            target = (
                np.asarray(geometry.object_center, dtype=np.float64)
                + normal * 0.03
                - hand_rotation @ wrist_to_palm
            )
            apex = np.asarray(geometry.object_center, dtype=np.float64) + normal * 0.15
            midpoint = hand_transform.copy()
            midpoint[:3, 3] = 0.5 * (hand_transform[:3, 3] + apex)
            pose = OPEN_POSE.astype(np.float64).copy()
            append(kind, midpoint, object_transform, pose, attached)
            hand_transform = hand_transform.copy()
            hand_transform[:3, 3] = target
            if attached and hand_object is not None:
                object_transform = hand_transform @ hand_object
            append(kind, hand_transform, object_transform, pose, attached)
        elif kind == "grasp":
            pose = grasp_pose.copy()
            append(kind, hand_transform, object_transform, pose, False)
            hand_object = np.linalg.inv(frames[-1].hand_transform) @ frames[-1].object_transform
            attached = True
            last = frames[-1]
            frames[-1] = TrajectoryKeyframe(last.hand_transform, last.object_transform, last.hand_pose, kind, True)
        elif kind in {"lift", "move", "pull", "retreat"}:
            if kind == "lift":
                delta = normal * float(primitive.get("height_m", 0.1))
            elif kind == "retreat":
                delta = normal * 0.15
            elif kind == "pull":
                direction = str(primitive["direction"])
                vector = {"out": np.asarray([0.0, 0.0, -1.0]), "up": normal, "down": -normal}[direction]
                delta = vector * float(primitive["distance_m"])
            else:
                direction = str(primitive["direction"])
                vector = {
                    "left": -axes["x"], "right": axes["x"], "forward": axes["y"],
                    "backward": -axes["y"], "up": normal, "down": -normal,
                }[direction]
                delta = vector * float(primitive["distance_m"])
            hand_transform = hand_transform.copy()
            hand_transform[:3, 3] += delta
            if attached and hand_object is not None:
                object_transform = hand_transform @ hand_object
            append(kind, hand_transform, object_transform, pose, attached)
        elif kind == "rotate":
            axis = axes[str(primitive["axis"])]
            signed_angle = -float(primitive["angle_deg"]) if bool(primitive["clockwise"]) else float(primitive["angle_deg"])
            rotation = Rotation.from_rotvec(axis * np.deg2rad(signed_angle)).as_matrix()
            hand_transform = hand_transform.copy()
            hand_transform[:3, :3] = rotation @ hand_transform[:3, :3]
            if attached and hand_object is not None:
                object_transform = hand_transform @ hand_object
            append(kind, hand_transform, object_transform, pose, attached)
        elif kind == "place":
            object_points = _points_world(object_transform, object_local)
            clearance = float(np.min(object_points @ normal + plane[3]))
            delta = normal * (0.01 - clearance)
            hand_transform = hand_transform.copy()
            hand_transform[:3, 3] += delta
            if attached and hand_object is not None:
                object_transform = hand_transform @ hand_object
            append(kind, hand_transform, object_transform, pose, attached)
            attached = False
            pose = np.asarray(hand.hand_pose, dtype=np.float64).copy()
            append(kind, hand_transform, object_transform, pose, False)
        else:
            raise ValueError(f"unsupported primitive: {kind}")
        hand_transform = frames[-1].hand_transform
        object_transform = frames[-1].object_transform

    return KeyframeSequence(
        frames=frames,
        table_plane=plane,
        hand_vertices_local=hand_local,
        betas=np.asarray(hand.betas, dtype=np.float32),
        is_right=bool(hand.is_right),
        object_points_local=object_local,
        mano_faces=np.asarray(hand.mano_faces, dtype=np.int32),
        hand_object_transform=hand_object,
        primitive_count=len(primitives),
    )
