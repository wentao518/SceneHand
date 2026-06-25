from __future__ import annotations

import math

import numpy as np

from code.common.contracts import (
    BoundingBox,
    CameraIntrinsics,
    GeometryEstimate,
    PlaneEstimate,
)


class GeometryError(RuntimeError):
    """Raised when valid RGB-D geometry cannot be reconstructed."""


def _bbox_mask(shape: tuple[int, int], bbox: BoundingBox) -> np.ndarray:
    height, width = shape
    x0 = max(0, int(math.floor(bbox.x_min)))
    y0 = max(0, int(math.floor(bbox.y_min)))
    x1 = min(width, int(math.ceil(bbox.x_max)) + 1)
    y1 = min(height, int(math.ceil(bbox.y_max)) + 1)
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def deproject_pixels(
    u: np.ndarray,
    v: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    z = np.asarray(depth_m, dtype=np.float32)
    x = (np.asarray(u, dtype=np.float32) - intrinsics.cx) * z / intrinsics.fx
    y = (np.asarray(v, dtype=np.float32) - intrinsics.cy) * z / intrinsics.fy
    return np.column_stack((x, y, z)).astype(np.float32, copy=False)


def masked_point_cloud(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if rgb.shape[:2] != depth_m.shape or mask.shape != depth_m.shape:
        raise GeometryError("RGB, depth, and mask dimensions must match")

    sampled_mask = np.zeros_like(mask, dtype=bool)
    sampled_mask[::stride, ::stride] = True
    valid = mask & sampled_mask & np.isfinite(depth_m) & (depth_m > 0)
    v, u = np.nonzero(valid)
    if len(u) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    points = deproject_pixels(u, v, depth_m[v, u], intrinsics)
    colors = rgb[v, u].astype(np.float32) / 255.0
    finite = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    return points[finite], colors[finite]


def object_center_from_depth(
    depth_m: np.ndarray,
    object_mask: np.ndarray,
    bbox: BoundingBox,
    intrinsics: CameraIntrinsics,
) -> tuple[np.ndarray, bool]:
    valid = object_mask & np.isfinite(depth_m)
    used_fallback = False
    if not valid.any():
        valid = _bbox_mask(depth_m.shape, bbox) & np.isfinite(depth_m)
        used_fallback = True
    v, u = np.nonzero(valid)
    if len(u) == 0:
        raise GeometryError("object mask and bbox contain no valid depth")
    median_u = np.median(u)
    median_v = np.median(v)
    median_depth = np.median(depth_m[v, u])
    center = deproject_pixels(
        np.asarray([median_u]),
        np.asarray([median_v]),
        np.asarray([median_depth]),
        intrinsics,
    )[0]
    return center, used_fallback


def _plane_angle_deg(normal: np.ndarray) -> float:
    cosine = float(np.clip(np.dot(normal, np.asarray([0.0, 0.0, 1.0])), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _fit_table_plane(
    scene_points: np.ndarray,
    object_points: np.ndarray,
    distance_threshold_m: float,
    ransac_iterations: int,
) -> PlaneEstimate:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise GeometryError("open3d is required for RANSAC table fitting") from exc

    if len(scene_points) < 100:
        raise GeometryError(f"not enough scene points for RANSAC: {len(scene_points)}")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(scene_points.astype(np.float64))
    remaining = np.arange(len(scene_points))
    candidates: list[tuple[float, np.ndarray, int]] = []

    for _ in range(3):
        if len(remaining) < 100:
            break
        subset = cloud.select_by_index(remaining.tolist())
        coefficients, local_inliers = subset.segment_plane(
            distance_threshold=distance_threshold_m,
            ransac_n=3,
            num_iterations=ransac_iterations,
        )
        if not local_inliers:
            break
        coefficients = np.asarray(coefficients, dtype=np.float64)
        normal = coefficients[:3]
        norm = np.linalg.norm(normal)
        if norm == 0:
            break
        coefficients /= norm
        normal = coefficients[:3]
        angle = _plane_angle_deg(normal)
        object_distance = float(
            np.median(np.abs(object_points @ normal + coefficients[3]))
        )
        orientation_weight = max(0.1, math.sin(math.radians(angle)))
        score = len(local_inliers) * orientation_weight / (1.0 + 10.0 * object_distance)
        candidates.append((score, coefficients, len(local_inliers)))
        keep = np.ones(len(remaining), dtype=bool)
        keep[np.asarray(local_inliers, dtype=np.int64)] = False
        remaining = remaining[keep]

    if not candidates:
        raise GeometryError("RANSAC did not find a table plane")
    _, coefficients, inlier_count = max(candidates, key=lambda item: item[0])
    normal = coefficients[:3]
    signed_object_distances = object_points @ normal + coefficients[3]
    if float(np.median(signed_object_distances)) < 0:
        coefficients = -coefficients
        normal = -normal
    return PlaneEstimate(
        coefficients=coefficients.astype(np.float32),
        inlier_count=inlier_count,
        normal=normal.astype(np.float32),
        optical_axis_angle_deg=_plane_angle_deg(normal),
    )


def build_geometry(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    object_mask: np.ndarray,
    bbox: BoundingBox,
    intrinsics: CameraIntrinsics,
    scene_stride: int = 2,
    plane_distance_threshold_m: float = 0.008,
    ransac_iterations: int = 1000,
) -> GeometryEstimate:
    object_points, object_colors = masked_point_cloud(
        rgb, depth_m, object_mask, intrinsics
    )
    if len(object_points) == 0:
        fallback_mask = _bbox_mask(depth_m.shape, bbox)
        object_points, object_colors = masked_point_cloud(
            rgb, depth_m, fallback_mask, intrinsics
        )
    if len(object_points) == 0:
        raise GeometryError("object region contains no finite 3D points")

    scene_mask = np.ones(depth_m.shape, dtype=bool)
    scene_points, scene_colors = masked_point_cloud(
        rgb, depth_m, scene_mask, intrinsics, stride=scene_stride
    )
    center, used_fallback = object_center_from_depth(
        depth_m, object_mask, bbox, intrinsics
    )

    non_object_mask = ~object_mask
    table_points, _ = masked_point_cloud(
        rgb, depth_m, non_object_mask, intrinsics, stride=scene_stride
    )
    plane = _fit_table_plane(
        table_points,
        object_points,
        distance_threshold_m=plane_distance_threshold_m,
        ransac_iterations=ransac_iterations,
    )
    signed_distances = object_points @ plane.normal + plane.coefficients[3]
    clearance = float(np.min(signed_distances))
    return GeometryEstimate(
        object_center=center,
        object_points=object_points,
        object_colors=object_colors,
        scene_points=scene_points,
        scene_colors=scene_colors,
        table_plane=plane,
        object_min_clearance_m=clearance,
        used_bbox_depth_fallback=used_fallback,
    )


def geometry_diagnostics(geometry: GeometryEstimate) -> str:
    normal = geometry.table_plane.normal
    return "\n".join(
        [
            f"object center (m): {geometry.object_center.tolist()}",
            f"object point count: {len(geometry.object_points)}",
            f"table inlier count: {geometry.table_plane.inlier_count}",
            f"table normal: {normal.tolist()}",
            "table normal / optical-axis angle (deg): "
            f"{geometry.table_plane.optical_axis_angle_deg:.3f}",
            f"object minimum table clearance (m): {geometry.object_min_clearance_m:.6f}",
        ]
    )
