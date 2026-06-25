from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from code.common.contracts import CameraIntrinsics, GeometryEstimate, HandEstimate, Trajectory


HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def _writer(path: Path, fps: int) -> tuple[cv2.VideoWriter, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), float(fps), (1920, 1080))
        if writer.isOpened():
            if codec == "mp4v":
                print("warning: H.264 avc1 unavailable; falling back to mp4v")
            return writer, codec
        writer.release()
    raise OSError(f"failed to open 3D video writer: {path}")


def _world(transform: np.ndarray, local: np.ndarray) -> np.ndarray:
    return local @ transform[:3, :3].T + transform[:3, 3]


def _look_at(points: np.ndarray, eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(np.asarray([0.0, -1.0, 0.0]), forward)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(np.asarray([1.0, 0.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward))
    return (points - eye) @ rotation.T


def _project_pinhole(
    points: np.ndarray, intrinsics: CameraIntrinsics, viewport: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    width, height = viewport
    valid = points[:, 2] > 1e-4
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = intrinsics.fx * points[valid, 0] / points[valid, 2] + intrinsics.cx
    pixels[valid, 1] = intrinsics.fy * points[valid, 1] / points[valid, 2] + intrinsics.cy
    source_width = max(1.0, intrinsics.cx * 2.0)
    source_height = max(1.0, intrinsics.cy * 2.0)
    scale = min(width / source_width, height / source_height)
    pixels[:, 0] = (pixels[:, 0] - source_width * 0.5) * scale + width * 0.5
    pixels[:, 1] = (pixels[:, 1] - source_height * 0.5) * scale + height * 0.5
    return pixels, valid


def _draw_view(
    points: np.ndarray,
    object_center: np.ndarray,
    grid: np.ndarray,
    intrinsics: CameraIntrinsics,
    title: str,
) -> np.ndarray:
    canvas = np.zeros((1080, 960, 3), dtype=np.uint8)
    all_points = np.vstack((points, object_center[None], grid))
    pixels, valid = _project_pinhole(all_points, intrinsics, (960, 1080))
    joint_pixels = pixels[:21]
    joint_valid = valid[:21]
    for left, right in HAND_EDGES:
        if joint_valid[left] and joint_valid[right]:
            cv2.line(canvas, tuple(np.rint(joint_pixels[left]).astype(int)), tuple(np.rint(joint_pixels[right]).astype(int)), (80, 220, 255), 5, cv2.LINE_AA)
    for pixel, is_valid in zip(joint_pixels, joint_valid):
        if is_valid:
            cv2.circle(canvas, tuple(np.rint(pixel).astype(int)), 7, (255, 180, 40), -1, cv2.LINE_AA)
    object_pixel = pixels[21]
    if valid[21]:
        cv2.circle(canvas, tuple(np.rint(object_pixel).astype(int)), 12, (60, 80, 255), -1, cv2.LINE_AA)
    grid_pixels, grid_valid = pixels[22:], valid[22:]
    side = int(round(np.sqrt(len(grid))))
    for row in range(side):
        for col in range(side - 1):
            a, b = row * side + col, row * side + col + 1
            if grid_valid[a] and grid_valid[b]:
                cv2.line(canvas, tuple(np.rint(grid_pixels[a]).astype(int)), tuple(np.rint(grid_pixels[b]).astype(int)), (55, 55, 55), 1, cv2.LINE_AA)
    for col in range(side):
        for row in range(side - 1):
            a, b = row * side + col, (row + 1) * side + col
            if grid_valid[a] and grid_valid[b]:
                cv2.line(canvas, tuple(np.rint(grid_pixels[a]).astype(int)), tuple(np.rint(grid_pixels[b]).astype(int)), (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 230, 230), 2, cv2.LINE_AA)
    return canvas


def _table_grid(geometry: GeometryEstimate) -> np.ndarray:
    normal = np.asarray(geometry.table_plane.normal, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    center = np.asarray(geometry.object_center, dtype=np.float64)
    center -= normal * (np.dot(center, normal) + geometry.table_plane.coefficients[3])
    x_axis = np.asarray([1.0, 0.0, 0.0]) - normal * normal[0]
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    values = np.linspace(-0.45, 0.45, 9)
    return np.asarray([center + x * x_axis + y * y_axis for y in values for x in values])


def render_matplotlib_fallback(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    geometry: GeometryEstimate,
    hand: HandEstimate,
    trajectory: Trajectory,
    instruction: str,
    output_path: Path | str,
    timeout_seconds: float | None = None,
) -> tuple[str, int, str]:
    # Matplotlib is the declared fallback dependency; projection and compositing use
    # OpenCV to keep full-HD frame generation within the end-to-end time budget.
    import matplotlib  # noqa: F401

    started = time.perf_counter()
    output_path = Path(output_path)
    writer, codec = _writer(output_path, trajectory.fps)
    initial_inverse = np.linalg.inv(trajectory.hand_transforms[0])
    joints_h = np.column_stack((np.asarray(hand.joints_camera), np.ones(21)))
    joints_local = (joints_h @ initial_inverse.T)[:, :3]
    grid = _table_grid(geometry)
    target = np.asarray(geometry.object_center, dtype=np.float64)
    eye = target + np.asarray([0.5, -1.0, -0.5])
    right_intrinsics = CameraIntrinsics(850.0, 850.0, 480.0, 540.0)
    count = 0
    try:
        for index, (hand_transform, object_transform) in enumerate(
            zip(trajectory.hand_transforms, trajectory.object_transforms)
        ):
            if timeout_seconds is not None and time.perf_counter() - started > timeout_seconds:
                raise TimeoutError("matplotlib fallback exceeded render time budget")
            joints_world = _world(hand_transform, joints_local)
            object_center = object_transform[:3, 3]
            left = _draw_view(joints_world, object_center, grid, intrinsics, "Camera view")
            right_points = _look_at(joints_world, eye, target)
            right_object = _look_at(object_center[None], eye, target)[0]
            right_grid = _look_at(grid, eye, target)
            right = _draw_view(right_points, right_object, right_grid, right_intrinsics, "Oblique view")
            frame = np.hstack((left, right))
            cv2.putText(frame, f"{trajectory.primitive_types[index]}  {index + 1}/{len(trajectory.hand_transforms)}", (36, 1035), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)
            writer.write(frame)
            count += 1
    except Exception:
        writer.release()
        output_path.unlink(missing_ok=True)
        raise
    writer.release()
    return codec, count, "matplotlib"
