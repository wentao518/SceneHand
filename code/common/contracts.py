from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def matrix(self) -> np.ndarray:
        return np.asarray(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class SampleData:
    """Validated RGB-D sample.

    Invalid depth pixels are represented by NaN in ``depth_m``. Geometry code
    must filter them with ``np.isfinite`` or ``valid_depth_mask``.
    """

    sample_id: str
    sample_dir: Path
    rgb: np.ndarray
    depth_mm: np.ndarray
    depth_m: np.ndarray
    valid_depth_mask: np.ndarray
    intrinsics: CameraIntrinsics
    instruction: str


@dataclass(frozen=True)
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def as_xyxy(self) -> list[float]:
        return [self.x_min, self.y_min, self.x_max, self.y_max]

    @property
    def area(self) -> float:
        return max(0.0, self.x_max - self.x_min) * max(0.0, self.y_max - self.y_min)


@dataclass(frozen=True)
class GroundingResult:
    target: str
    bbox: BoundingBox
    score: Optional[float]
    backend: str


@dataclass(frozen=True)
class SegmentationResult:
    mask: np.ndarray
    score: float


@dataclass(frozen=True)
class PlaneEstimate:
    coefficients: np.ndarray
    inlier_count: int
    normal: np.ndarray
    optical_axis_angle_deg: float


@dataclass(frozen=True)
class GeometryEstimate:
    object_center: np.ndarray
    object_points: np.ndarray
    object_colors: np.ndarray
    scene_points: np.ndarray
    scene_colors: np.ndarray
    table_plane: PlaneEstimate
    object_min_clearance_m: float
    used_bbox_depth_fallback: bool


@dataclass(frozen=True)
class HandEstimate:
    hand_bbox: BoundingBox
    detection_confidence: float
    is_right: bool
    global_orient: np.ndarray
    hand_pose: np.ndarray
    betas: np.ndarray
    weak_perspective_camera: np.ndarray
    weak_perspective_translation: np.ndarray
    global_translation: np.ndarray
    joints_camera: np.ndarray
    vertices_camera: np.ndarray
    joints_2d: np.ndarray
    wrist_depth_m: float
    depth_alignment_error_m: float
    object_distance_m: float
    elapsed_seconds: float
    mano_faces: np.ndarray


@dataclass(frozen=True)
class MotionPlan:
    target: str
    primitives: list[dict[str, Any]]
    backend: str
    raw_output: dict[str, Any]
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class TrajectoryKeyframe:
    hand_transform: np.ndarray
    object_transform: np.ndarray
    hand_pose: np.ndarray
    primitive: str
    object_attached: bool


@dataclass(frozen=True)
class KeyframeSequence:
    frames: list[TrajectoryKeyframe]
    table_plane: np.ndarray
    hand_vertices_local: np.ndarray
    betas: np.ndarray
    is_right: bool
    object_points_local: np.ndarray
    mano_faces: np.ndarray
    hand_object_transform: Optional[np.ndarray]
    primitive_count: int


@dataclass(frozen=True)
class Trajectory:
    hand_transforms: np.ndarray
    object_transforms: np.ndarray
    hand_poses: np.ndarray
    primitive_types: list[str]
    object_attached: np.ndarray
    table_plane: np.ndarray
    hand_vertices_local: np.ndarray
    hand_vertices_per_frame: np.ndarray
    object_points_local: np.ndarray
    mano_faces: np.ndarray
    fps: int
