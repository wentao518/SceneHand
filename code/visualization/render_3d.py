from __future__ import annotations

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import time
from pathlib import Path

import cv2
import numpy as np

from code.common.contracts import CameraIntrinsics, GeometryEstimate, HandEstimate, Trajectory
from code.visualization.render_fallback import render_matplotlib_fallback


_SELECTED_BACKEND: str | None = None
_PYRENDER_FAILURE: str | None = None


def backend_diagnostics() -> dict[str, str | None]:
    return {
        "selected_backend": _SELECTED_BACKEND,
        "pyrender_failure": _PYRENDER_FAILURE,
    }


def _video_writer(path: Path, fps: int) -> tuple[cv2.VideoWriter, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), float(fps), (1920, 1080)
        )
        if writer.isOpened():
            if codec == "mp4v":
                print("warning: H.264 avc1 unavailable; falling back to mp4v")
            return writer, codec
        writer.release()
    raise OSError(f"failed to open 3D video writer: {path}")


def _scene_cloud(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    stride: int = 4,
    table_plane: np.ndarray | None = None,
    object_center: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sampled_depth = depth_m[::stride, ::stride]
    sampled_rgb = rgb[::stride, ::stride]
    valid = np.isfinite(sampled_depth) & (sampled_depth > 0)
    rows, cols = np.nonzero(valid)
    z = sampled_depth[rows, cols].astype(np.float32)
    u = cols.astype(np.float32) * stride
    v = rows.astype(np.float32) * stride
    x = (u - intrinsics.cx) * z / intrinsics.fx
    y = (v - intrinsics.cy) * z / intrinsics.fy
    points = np.column_stack((x, y, z)).astype(np.float32)
    colors = sampled_rgb[rows, cols].astype(np.uint8)
    if table_plane is not None and object_center is not None:
        points, colors = _filter_roi(points, colors, table_plane, object_center)
    return points, colors


def _filter_roi(
    points: np.ndarray,
    colors: np.ndarray,
    plane: np.ndarray,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    coefficients = np.asarray(plane, dtype=np.float64).reshape(4)
    normal_norm = np.linalg.norm(coefficients[:3])
    if normal_norm < 1e-6:
        print("warning: table_plane invalid, skip ROI")
        return points, colors

    coefficients /= normal_norm
    normal = coefficients[:3]
    center = np.asarray(center, dtype=np.float64).reshape(3)
    signed_distance = points @ normal + coefficients[3]
    vectors = points - center
    horizontal = vectors - (vectors @ normal)[:, None] * normal
    mask = (np.abs(signed_distance) <= 0.20) & (
        np.linalg.norm(horizontal, axis=1) <= 1.0
    )
    kept = int(mask.sum())
    if kept < 1000:
        print(f"warning: ROI kept only {kept}/{len(points)} points, skip ROI")
        return points, colors
    print(
        f"ROI filter: kept {kept}/{len(points)} points ({kept / len(points):.1%}), "
        f"table_plane={coefficients.tolist()}, object_center={center.tolist()}"
    )
    return points[mask], colors[mask]


def _voxelize_scene_cloud(
    points: np.ndarray, colors: np.ndarray, voxel_size: float = 0.01
) -> object:
    import trimesh

    started = time.perf_counter()
    voxel_indices, inverse = np.unique(
        np.floor(points / voxel_size).astype(np.int32),
        axis=0,
        return_inverse=True,
    )
    counts = np.bincount(inverse)
    mean_colors = np.column_stack(
        [np.bincount(inverse, weights=colors[:, channel]) for channel in range(3)]
    ) / counts[:, None]
    centers = (voxel_indices.astype(np.float32) + 0.5) * voxel_size
    half = voxel_size * 0.5
    corners = np.asarray(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float32,
    ) * half
    cube_faces = np.asarray(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    voxel_count = len(voxel_indices)
    vertices = (centers[:, None, :] + corners[None, :, :]).reshape(-1, 3)
    faces = (
        cube_faces[None, :, :] + 8 * np.arange(voxel_count)[:, None, None]
    ).reshape(-1, 3)
    vertex_colors = np.repeat(
        np.clip(mean_colors, 0, 255).astype(np.uint8), 8, axis=0
    )
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False
    )
    elapsed = time.perf_counter() - started
    print(
        f"scene voxelize: input {len(points)} points -> {voxel_count} voxels "
        f"({voxel_count / max(1, len(points)):.1%}), vertices {len(vertices)}, "
        f"triangles {len(faces)}, elapsed {elapsed:.1f} seconds"
    )
    return mesh


def _as_rgb_u8(colors: np.ndarray) -> np.ndarray:
    values = np.asarray(colors)
    if np.issubdtype(values.dtype, np.floating) and values.size and values.max() <= 1.0:
        values = values * 255.0
    return np.clip(values, 0, 255).astype(np.uint8)


def _point_mesh(points: np.ndarray, colors: np.ndarray) -> object:
    import pyrender
    from pyrender.constants import GLTF

    rgb = _as_rgb_u8(colors)
    rgba = np.column_stack(
        (rgb, np.full(len(rgb), 255, dtype=np.uint8))
    )
    primitive = pyrender.Primitive(
        positions=np.asarray(points, dtype=np.float32),
        color_0=rgba,
        mode=GLTF.POINTS,
    )
    return pyrender.Mesh(primitives=[primitive])


def _print_left_projection_coverage(
    points: np.ndarray,
    intrinsics: CameraIntrinsics,
    source_shape: tuple[int, int],
    left_box: tuple[int, int, int, int],
) -> None:
    source_height, source_width = source_shape
    x0, y0, render_width, render_height = left_box
    positive = points[:, 2] > 1e-6
    u = intrinsics.fx * points[:, 0] / points[:, 2] + intrinsics.cx
    v = intrinsics.fy * points[:, 1] / points[:, 2] + intrinsics.cy
    source_visible = positive & (u >= 0) & (u < source_width) & (v >= 0) & (v < source_height)
    scale = render_width / source_width
    viewport_u = x0 + u * scale
    viewport_v = y0 + v * scale
    viewport_visible = (
        positive
        & (viewport_u >= x0) & (viewport_u < x0 + render_width)
        & (viewport_v >= y0) & (viewport_v < y0 + render_height)
    )
    total = max(1, len(points))
    print(
        "scene point projection coverage: "
        f"source={int(source_visible.sum())}/{len(points)} "
        f"({source_visible.sum() / total:.1%}), "
        f"letterbox={int(viewport_visible.sum())}/{len(points)} "
        f"({viewport_visible.sum() / total:.1%}), "
        f"active_box=({x0},{y0},{render_width},{render_height})"
    )


def _world(transform: np.ndarray, local_points: np.ndarray) -> np.ndarray:
    return local_points @ transform[:3, :3].T + transform[:3, 3]


def _look_at_pose(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = eye - target
    forward /= np.linalg.norm(forward)
    up = np.asarray([0.0, -1.0, 0.0])
    right = np.cross(up, forward)
    if np.linalg.norm(right) < 1e-8:
        right = np.asarray([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    new_up = np.cross(forward, right)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = right
    pose[:3, 1] = new_up
    pose[:3, 2] = forward
    pose[:3, 3] = eye
    return pose


def _left_camera(
    intrinsics: CameraIntrinsics, source_shape: tuple[int, int]
) -> tuple[object, np.ndarray, tuple[int, int, int, int]]:
    import pyrender

    source_height, source_width = source_shape
    scale = min(960.0 / source_width, 1080.0 / source_height)
    render_width = int(round(source_width * scale))
    render_height = int(round(source_height * scale))
    x0 = (960 - render_width) // 2
    y0 = (1080 - render_height) // 2
    camera = pyrender.IntrinsicsCamera(
        fx=intrinsics.fx * scale,
        fy=intrinsics.fy * scale,
        cx=x0 + intrinsics.cx * scale,
        cy=y0 + intrinsics.cy * scale,
        znear=0.05,
        zfar=10.0,
    )
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    return camera, pose, (x0, y0, render_width, render_height)


def _render_pyrender(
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
    import pyrender
    import trimesh

    started = time.perf_counter()
    output_path = Path(output_path)
    scene_points, scene_colors = _scene_cloud(
        rgb, depth_m, intrinsics, stride=4,
        table_plane=trajectory.table_plane,
        object_center=geometry.object_center,
    )
    scene = pyrender.Scene(
        bg_color=np.asarray([0.0, 0.0, 0.0, 1.0]),
        ambient_light=np.asarray([0.4, 0.4, 0.4]),
    )
    scene.add(_point_mesh(scene_points, scene_colors), name="scene_cloud")
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.5)
    scene.add(light, pose=np.diag([1.0, -1.0, -1.0, 1.0]), name="camera_light")

    left_camera, left_pose, left_box = _left_camera(intrinsics, rgb.shape[:2])
    _print_left_projection_coverage(scene_points, intrinsics, rgb.shape[:2], left_box)
    wrist_world_all = trajectory.hand_transforms[:, :3, 3]
    x0, y0, width, height = left_box
    scale = width / rgb.shape[1]
    wrist_z = np.maximum(wrist_world_all[:, 2], 1e-6)
    wrist_u = x0 + (intrinsics.fx * wrist_world_all[:, 0] / wrist_z + intrinsics.cx) * scale
    wrist_v = y0 + (intrinsics.fy * wrist_world_all[:, 1] / wrist_z + intrinsics.cy) * scale
    wrist_pixels = np.rint(np.column_stack((wrist_u, wrist_v))).astype(np.int32)
    wrist_pixels[:, 0] = np.clip(wrist_pixels[:, 0], x0, x0 + width - 1)
    wrist_pixels[:, 1] = np.clip(wrist_pixels[:, 1], y0, y0 + height - 1)
    target = np.asarray(geometry.object_center, dtype=np.float64)
    eye = target + np.asarray([0.5, -1.0, -0.5])
    right_camera = pyrender.PerspectiveCamera(
        yfov=np.pi / 3.0, aspectRatio=960.0 / 1080.0, znear=0.05, zfar=10.0
    )
    right_pose = _look_at_pose(eye, target)

    renderer = None
    writer = None
    codec = ""
    object_colors = _as_rgb_u8(geometry.object_colors)
    skin_color = np.tile(
        np.asarray([[219, 181, 150, 255]], dtype=np.uint8),
        (len(trajectory.hand_vertices_local), 1),
    )
    count = 0
    try:
        renderer = pyrender.OffscreenRenderer(960, 1080, point_size=4.0)
        writer, codec = _video_writer(output_path, trajectory.fps)
        for index, (hand_transform, object_transform) in enumerate(
            zip(trajectory.hand_transforms, trajectory.object_transforms)
        ):
            if timeout_seconds is not None and time.perf_counter() - started > timeout_seconds:
                raise TimeoutError("pyrender exceeded render time budget")

            hand_vertices = trajectory.hand_vertices_per_frame[index]
            hand_mesh = trimesh.Trimesh(
                vertices=hand_vertices,
                faces=np.asarray(trajectory.mano_faces, dtype=np.int32),
                vertex_colors=skin_color,
                process=False,
            )
            hand_node = scene.add(
                pyrender.Mesh.from_trimesh(hand_mesh, smooth=True), name="mano_hand"
            )
            object_points = _world(object_transform, trajectory.object_points_local)
            object_node = scene.add(
                pyrender.Mesh.from_points(object_points, colors=object_colors),
                name="object_cloud",
            )

            left_camera_node = scene.add(left_camera, pose=left_pose, name="camera_left")
            left_color, _ = renderer.render(scene)
            left_color = left_color.copy()
            scene.remove_node(left_camera_node)
            right_camera_node = scene.add(right_camera, pose=right_pose, name="camera_right")
            right_color, _ = renderer.render(scene)
            scene.remove_node(right_camera_node)

            x0, y0, width, height = left_box
            if y0 > 0:
                left_color[:y0] = 0
                left_color[y0 + height :] = 0
            if x0 > 0:
                left_color[:, :x0] = 0
                left_color[:, x0 + width :] = 0
            combined_rgb = np.hstack((left_color, right_color))
            combined_bgr = cv2.cvtColor(combined_rgb, cv2.COLOR_RGB2BGR)
            if index > 0:
                cv2.polylines(
                    combined_bgr, [wrist_pixels[: index + 1]], False,
                    (0, 200, 255), 2, cv2.LINE_AA,
                )
            cv2.circle(
                combined_bgr, tuple(wrist_pixels[index]), 6,
                (0, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                combined_bgr,
                f"{trajectory.primitive_types[index]}  {index + 1}/{len(trajectory.hand_transforms)}",
                (24, 1040), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA,
            )
            writer.write(combined_bgr)
            count += 1
            scene.remove_node(hand_node)
            scene.remove_node(object_node)
    except Exception:
        if writer is not None:
            writer.release()
        if renderer is not None:
            renderer.delete()
        output_path.unlink(missing_ok=True)
        raise
    assert writer is not None and renderer is not None
    writer.release()
    renderer.delete()
    return codec, count, "pyrender"


def render_3d_video(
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
    global _SELECTED_BACKEND, _PYRENDER_FAILURE
    try:
        result = _render_pyrender(
            rgb, depth_m, intrinsics, geometry, hand, trajectory,
            instruction, output_path, timeout_seconds=timeout_seconds,
        )
        _SELECTED_BACKEND = "pyrender"
        _PYRENDER_FAILURE = None
        return result
    except Exception as exc:
        _PYRENDER_FAILURE = f"{type(exc).__name__}: {exc}"
        _SELECTED_BACKEND = "matplotlib"
        print(f"warning: pyrender EGL failed; using matplotlib fallback: {_PYRENDER_FAILURE}")
        return render_matplotlib_fallback(
            rgb, depth_m, intrinsics, geometry, hand, trajectory,
            instruction, output_path, timeout_seconds=timeout_seconds,
        )
