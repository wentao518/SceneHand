from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pyrender
import trimesh
from scipy.spatial import cKDTree

from .inpainting import inpaint_rgb, warp_rgbd_frame
from .io import resample_frames


def _camera_pose(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    backward = np.asarray(eye, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    backward /= max(np.linalg.norm(backward), 1e-8)
    right = np.cross(np.asarray([0.0, -1.0, 0.0]), backward)
    if np.linalg.norm(right) < 1e-6:
        right = np.asarray([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.column_stack((right, up, backward))
    pose[:3, 3] = eye
    return pose


def _smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def _phase_camera(index: int, total: int, target: np.ndarray) -> tuple[np.ndarray, str]:
    """Small, confidence-bounded camera move that never reveals the scene rear."""
    t = index / max(total - 1, 1)
    if t < 0.42:
        phase = "APPROACH"
        local = _smoothstep(t / 0.42)
        eye = np.asarray([0.0, -0.006 * local, 0.018 * local])
    elif t < 0.62:
        phase = "GRASP"
        local = _smoothstep((t - 0.42) / 0.20)
        eye = np.asarray([0.018 * local, -0.012, 0.025])
    elif t < 0.82:
        phase = "LIFT"
        local = _smoothstep((t - 0.62) / 0.20)
        eye = np.asarray([0.018 + 0.045 * local, -0.012 - 0.018 * local, 0.025])
    else:
        phase = "RETREAT"
        local = _smoothstep((t - 0.82) / 0.18)
        eye = np.asarray([0.063 - 0.025 * local, -0.030 + 0.012 * local, -0.025 * local])
    look_target = np.asarray(target, dtype=np.float64).copy()
    look_target[1] -= 0.012
    return _camera_pose(eye, look_target), phase


def _cleanup_source(
    rgb: np.ndarray,
    hand_vertices: np.ndarray,
    hand_faces: np.ndarray,
    object_points: np.ndarray,
    object_bbox: list[float],
    intrinsics: object,
) -> tuple[np.ndarray, np.ndarray, str]:
    height, width = rgb.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    def project(points: np.ndarray) -> np.ndarray:
        points = np.asarray(points)
        return np.rint(np.column_stack((
            intrinsics.fx * points[:, 0] / points[:, 2] + intrinsics.cx,
            intrinsics.fy * points[:, 1] / points[:, 2] + intrinsics.cy,
        ))).astype(np.int32)

    hand_pixels = project(hand_vertices)
    triangles = hand_pixels[np.asarray(hand_faces, dtype=np.int32)]
    cv2.fillPoly(mask, list(triangles), 255)
    x0, y0, x1, y1 = (int(round(v)) for v in object_bbox)
    cv2.rectangle(
        mask,
        (max(0, x0 - 5), max(0, y0 - 5)),
        (min(width - 1, x1 + 5), min(height - 1, y1 + 5)),
        255,
        -1,
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)
    result = inpaint_rgb(rgb, mask, prefer_lama=True, telea_radius=7)
    return result.image, mask, result.backend


class RGBDWarper:
    def __init__(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: object,
        output_size: tuple[int, int],
        stride: int = 2,
        lama_stride: int = 8,
    ) -> None:
        self.width, self.height = output_size
        self.intrinsics = intrinsics
        self.lama_stride = max(1, int(lama_stride))
        self.frame_index = 0
        self.lama_keyframe_count = 0
        self.inpaint_seconds_total = 0.0
        self.inpaint_frame_count = 0
        self._key_rgb: np.ndarray | None = None
        self._key_depth: np.ndarray | None = None
        self._key_pose: np.ndarray | None = None
        source_h, source_w = depth_m.shape
        ys = np.arange(0, source_h, stride, dtype=np.int32)
        xs = np.arange(0, source_w, stride, dtype=np.int32)
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        z = depth_m[grid_y, grid_x]
        valid = np.isfinite(z) & (z > 0.25) & (z < 3.0)
        u, v, z = grid_x[valid], grid_y[valid], z[valid]
        self.points = np.column_stack((
            (u - intrinsics.cx) * z / intrinsics.fx,
            (v - intrinsics.cy) * z / intrinsics.fy,
            z,
        )).astype(np.float32)
        self.colors = np.asarray(rgb, dtype=np.uint8)[v, u]
        self.fx = intrinsics.fx * self.width / source_w
        self.fy = intrinsics.fy * self.height / source_h
        self.cx = intrinsics.cx * self.width / source_w
        self.cy = intrinsics.cy * self.height / source_h

    def render(self, camera_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        # camera_pose follows OpenGL convention (-Z forward, +Y up), while
        # RGB-D points use OpenCV camera convention (+Z forward, +Y down).
        gl_from_world = np.linalg.inv(camera_pose)
        cv_from_gl = np.diag([1.0, -1.0, -1.0, 1.0])
        cv_from_world = cv_from_gl @ gl_from_world
        camera = self.points @ cv_from_world[:3, :3].T + cv_from_world[:3, 3]
        valid = camera[:, 2] > 0.05
        camera = camera[valid]
        colors = self.colors[valid]
        px = np.rint(self.fx * camera[:, 0] / camera[:, 2] + self.cx).astype(np.int32)
        py = np.rint(self.fy * camera[:, 1] / camera[:, 2] + self.cy).astype(np.int32)
        valid = (px >= 0) & (px < self.width) & (py >= 0) & (py < self.height)
        px, py, depth, colors = px[valid], py[valid], camera[valid, 2], colors[valid]
        order = np.argsort(depth)[::-1]
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        depth_map = np.full((self.height, self.width), np.inf, dtype=np.float32)
        occupied = np.zeros((self.height, self.width), dtype=bool)
        # Two-pixel splats close sampling gaps while keeping depth edges sharp.
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx = np.clip(px[order] + dx, 0, self.width - 1)
            yy = np.clip(py[order] + dy, 0, self.height - 1)
            frame[yy, xx] = colors[order]
            depth_map[yy, xx] = depth[order]
            occupied[yy, xx] = True
        holes = (~occupied).astype(np.uint8) * 255
        hole_ratio = float(np.mean(holes > 0))
        if np.any(holes):
            started = time.perf_counter()
            use_lama = self._key_rgb is None or self.frame_index % self.lama_stride == 0
            update_keyframe = False
            if use_lama:
                result = inpaint_rgb(frame, holes, prefer_lama=True, telea_radius=3)
                frame = result.image
                if result.backend == "lama":
                    self.lama_keyframe_count += 1
                update_keyframe = True
            else:
                fill = np.zeros_like(holes, dtype=bool)
                if self._key_rgb is not None and self._key_depth is not None and self._key_pose is not None:
                    warped = warp_rgbd_frame(
                        self._key_rgb,
                        self._key_depth,
                        self._key_pose,
                        camera_pose,
                        self.fx,
                        self.fy,
                        self.cx,
                        self.cy,
                        (self.width, self.height),
                    )
                    fill = (holes > 0) & warped.valid_mask
                    frame[fill] = warped.image[fill]
                residual = ((holes > 0) & ~fill).astype(np.uint8) * 255
                if np.any(residual):
                    result = inpaint_rgb(frame, residual, prefer_lama=False, telea_radius=3)
                    frame = result.image
            self.inpaint_seconds_total += time.perf_counter() - started
            self.inpaint_frame_count += 1
            nearest = cv2.dilate(np.where(np.isfinite(depth_map), depth_map, 0.0), np.ones((5, 5), np.uint8))
            depth_map[~np.isfinite(depth_map)] = nearest[~np.isfinite(depth_map)]
            if update_keyframe:
                self._key_rgb = frame.copy()
                self._key_depth = depth_map.copy()
                self._key_pose = np.asarray(camera_pose, dtype=np.float32).copy()
        self.frame_index += 1
        return frame, depth_map, hole_ratio


class DynamicRenderer:
    def __init__(self, width: int, height: int, yfov: float) -> None:
        self.width = width
        self.height = height
        self.scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.72, 0.72, 0.72])
        self.camera = pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=width / height, znear=0.03, zfar=5.0)
        self.key = pyrender.DirectionalLight(color=np.asarray([1.0, 0.94, 0.88]), intensity=2.4)
        self.fill = pyrender.DirectionalLight(color=np.asarray([0.72, 0.82, 1.0]), intensity=1.1)
        self.renderer = pyrender.OffscreenRenderer(
            width,
            height,
            point_size=max(4.5, 4.5 * width / 960.0),
        )

    def close(self) -> None:
        self.renderer.delete()

    def render(
        self,
        hand_vertices: np.ndarray,
        hand_faces: np.ndarray,
        object_points: np.ndarray,
        object_colors: np.ndarray,
        object_mesh: trimesh.Trimesh | None,
        base_object_points: np.ndarray | None,
        camera_pose: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hand = trimesh.Trimesh(
            vertices=hand_vertices,
            faces=hand_faces,
            vertex_colors=np.tile(np.asarray([[205, 151, 116, 255]], np.uint8), (len(hand_vertices), 1)),
            process=False,
        )
        object_node_mesh: pyrender.Mesh
        if object_mesh is not None and base_object_points is not None:
            rotation, translation = _rigid_transform(base_object_points, object_points)
            moved = object_mesh.copy()
            moved.vertices = moved.vertices @ rotation.T + translation
            object_node_mesh = pyrender.Mesh.from_trimesh(moved, smooth=False)
        else:
            object_node_mesh = pyrender.Mesh.from_points(object_points, colors=object_colors)
        nodes = [
            self.scene.add(pyrender.Mesh.from_trimesh(hand, smooth=True), name="mano"),
            self.scene.add(object_node_mesh, name="object"),
            self.scene.add(self.camera, pose=camera_pose),
            self.scene.add(self.key, pose=camera_pose),
        ]
        fill_pose = camera_pose.copy()
        fill_pose[:3, 3] += np.asarray([-0.15, -0.10, 0.05])
        nodes.append(self.scene.add(self.fill, pose=fill_pose))
        color, depth = self.renderer.render(self.scene, flags=pyrender.RenderFlags.RGBA)
        for node in nodes:
            self.scene.remove_node(node)
        alpha = color[:, :, 3].astype(np.float32) / 255.0
        return color[:, :, :3], depth.astype(np.float32), alpha


def _contact_strength(hand: np.ndarray, object_points: np.ndarray) -> float:
    if len(object_points) == 0:
        return 0.0
    sample = object_points[:: max(1, len(object_points) // 1200)]
    distance = float(cKDTree(sample).query(hand, k=1)[0].min())
    return float(np.clip((0.035 - distance) / 0.025, 0.0, 1.0))


def _rigid_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_local = source - source_center
    target_local = target - target_center
    u, _, vt = np.linalg.svd(source_local.T @ target_local, full_matrices=False)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    translation = target_center - source_center @ rotation.T
    return rotation.astype(np.float32), translation.astype(np.float32)


def _boost_object_colors(colors: np.ndarray) -> np.ndarray:
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(colors, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.18, 0, 255)
    hsv[:, :, 2] = np.clip((hsv[:, :, 2] - 128.0) * 1.08 + 132.0, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).reshape(-1, 3)


def _build_textured_object_mesh(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: object,
    object_bbox: list[float],
    object_points: np.ndarray,
) -> trimesh.Trimesh | None:
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in object_bbox)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width - 1, x1), min(height - 1, y1)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None

    crop_depth = depth_m[y0:y1 + 1, x0:x1 + 1]
    valid_depth = crop_depth[np.isfinite(crop_depth) & (crop_depth > 0.25) & (crop_depth < 3.0)]
    if len(valid_depth) < 64:
        base_z = float(np.asarray(object_points)[:, 2].mean())
    else:
        base_z = float(np.percentile(valid_depth, 45.0))
    step = 2
    xs = np.arange(x0, x1 + 1, step, dtype=np.float32)
    ys = np.arange(y0, y1 + 1, step, dtype=np.float32)
    grid_h, grid_w = len(ys), len(xs)
    if grid_h < 3 or grid_w < 3:
        return None

    bbox_w = max(float(x1 - x0), 1.0)
    bbox_h = max(float(y1 - y0), 1.0)

    vertex_ids = -np.ones((grid_h, grid_w), dtype=np.int32)
    vertices: list[list[float]] = []
    colors: list[np.ndarray] = []
    for iy, py in enumerate(ys):
        yn = ((py - y0) / bbox_h) * 2.0 - 1.0
        # Sprite bottles/cans are visibly rounded: shrink the very top/bottom
        # a little so rectangular bbox background does not become object skin.
        half_width = 0.95 - 0.20 * max(abs(yn) - 0.74, 0.0) / 0.26
        half_width = float(np.clip(half_width, 0.72, 0.95))
        for ix, px in enumerate(xs):
            xn = ((px - x0) / bbox_w) * 2.0 - 1.0
            if abs(xn) > half_width:
                continue
            curve = (abs(xn) / max(half_width, 1e-6)) ** 2
            z = base_z + 0.018 * curve
            x = (px - intrinsics.cx) * z / intrinsics.fx
            y = (py - intrinsics.cy) * z / intrinsics.fy
            vertex_ids[iy, ix] = len(vertices)
            vertices.append([x, y, z])
            u = int(np.clip(round(px), 0, width - 1))
            v = int(np.clip(round(py), 0, height - 1))
            colors.append(rgb[v, u])

    if len(vertices) < 16:
        return None
    faces: list[list[int]] = []
    for iy in range(grid_h - 1):
        for ix in range(grid_w - 1):
            a, b = vertex_ids[iy, ix], vertex_ids[iy, ix + 1]
            c, d = vertex_ids[iy + 1, ix], vertex_ids[iy + 1, ix + 1]
            if min(a, b, c, d) >= 0:
                faces.append([int(a), int(c), int(b)])
                faces.append([int(b), int(c), int(d)])
    if len(faces) < 8:
        return None

    vertices_np = np.asarray(vertices, dtype=np.float32)
    object_center = np.asarray(object_points, dtype=np.float32).mean(axis=0)
    vertices_np += object_center - vertices_np.mean(axis=0)
    vertex_colors = np.column_stack((
        _boost_object_colors(np.asarray(colors, dtype=np.uint8)),
        np.full(len(vertices_np), 255, dtype=np.uint8),
    ))
    mesh = trimesh.Trimesh(vertices=vertices_np, faces=np.asarray(faces, dtype=np.int32), vertex_colors=vertex_colors, process=False)
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
    except Exception:
        pass
    mesh.remove_unreferenced_vertices()
    return mesh


def _build_object_mesh(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: object,
    object_bbox: list[float],
    object_points: np.ndarray,
    object_colors: np.ndarray,
) -> trimesh.Trimesh:
    textured = _build_textured_object_mesh(rgb, depth_m, intrinsics, object_bbox, object_points)
    if textured is not None:
        return textured
    points = np.asarray(object_points, dtype=np.float32)
    colors = np.asarray(object_colors, dtype=np.uint8)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.035, max_nn=30))
    try:
        mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=7)
        densities = np.asarray(densities)
        if len(densities):
            mesh_o3d.remove_vertices_by_mask(densities < np.quantile(densities, 0.04))
        mesh_o3d = mesh_o3d.crop(cloud.get_axis_aligned_bounding_box().scale(1.08, cloud.get_center()))
    except Exception:
        mesh_o3d, _ = cloud.compute_convex_hull()
    mesh_o3d.remove_degenerate_triangles()
    mesh_o3d.remove_duplicated_triangles()
    mesh_o3d.remove_duplicated_vertices()
    mesh_o3d.remove_non_manifold_edges()
    mesh_o3d.compute_vertex_normals()
    vertices = np.asarray(mesh_o3d.vertices, dtype=np.float32)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.int32)
    if len(vertices) < 4 or len(faces) < 4:
        hull = trimesh.points.PointCloud(points, colors=colors).convex_hull
        vertices = np.asarray(hull.vertices, dtype=np.float32)
        faces = np.asarray(hull.faces, dtype=np.int32)
    nearest = cKDTree(points).query(vertices, k=1)[1]
    vertex_colors = np.column_stack((colors[nearest], np.full(len(vertices), 255, dtype=np.uint8)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=True)
    mesh.fix_normals()
    return mesh


def render_cinematic_video(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: object,
    trajectory: dict[str, object],
    object_bbox: list[float],
    hand_bbox: list[float],
    output_path: Path | str,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    frame_count: int = 96,
    lama_stride: int | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    if lama_stride is None:
        lama_stride = int(os.environ.get("CINEMATIC_LAMA_STRIDE", "8"))
    hand_frames = resample_frames(np.asarray(trajectory["handFrames"]), frame_count)
    object_frames = resample_frames(np.asarray(trajectory["objectFrames"]), frame_count)
    hand_faces = np.asarray(trajectory["handFaces"], dtype=np.int32)
    object_colors = np.asarray(trajectory["objectColors"], dtype=np.uint8)
    target = np.asarray(trajectory["target"], dtype=np.float64)
    object_mesh: trimesh.Trimesh | None = None
    try:
        object_mesh = _build_object_mesh(rgb, depth_m, intrinsics, object_bbox, object_frames[0], object_colors)
        mesh_path = Path(output_path).parent / "object_mesh.glb"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        object_mesh.export(mesh_path)
    except Exception:
        object_mesh = None
    cleaned_rgb, cleanup_mask, cleanup_backend = _cleanup_source(
        rgb,
        hand_frames[0],
        hand_faces,
        object_frames[0],
        object_bbox,
        intrinsics,
    )
    warper = RGBDWarper(cleaned_rgb, depth_m, intrinsics, (width, height), lama_stride=lama_stride)
    yfov = 2.0 * math.atan(rgb.shape[0] / (2.0 * intrinsics.fy))
    dynamic = DynamicRenderer(width, height, yfov)
    temp_dir = Path(tempfile.mkdtemp(prefix="cinematic_frames_"))
    hole_ratios: list[float] = []
    contacts: list[float] = []
    try:
        for index in range(frame_count):
            progress = index / max(frame_count - 1, 1)
            follow = _smoothstep((progress - 0.50) / 0.28)
            action_center = 0.65 * object_frames[index].mean(axis=0) + 0.35 * hand_frames[index].mean(axis=0)
            camera_target = target * (1.0 - 0.48 * follow) + action_center * (0.48 * follow)
            camera_pose, phase = _phase_camera(index, frame_count, camera_target)
            background, background_depth, hole_ratio = warper.render(camera_pose)
            dynamic_rgb, dynamic_depth, alpha = dynamic.render(
                hand_frames[index],
                hand_faces,
                object_frames[index],
                object_colors,
                object_mesh,
                object_frames[0],
                camera_pose,
            )
            visible = (alpha > 0.01) & (
                (background_depth <= 0.0)
                | (dynamic_depth <= background_depth + 0.012)
            )
            alpha *= visible.astype(np.float32)
            contact = _contact_strength(hand_frames[index], object_frames[index])
            shadow_mask = cv2.GaussianBlur((alpha * 255).astype(np.uint8), (0, 0), 8.0).astype(np.float32) / 255.0
            shadow_mask = np.roll(shadow_mask, shift=(5, 4), axis=(0, 1))
            shadow_opacity = (0.10 + 0.12 * contact) * shadow_mask
            frame = background.astype(np.float32) * (1.0 - shadow_opacity[:, :, None])
            feather = cv2.GaussianBlur(alpha, (0, 0), 0.7)
            frame = frame * (1.0 - feather[:, :, None]) + dynamic_rgb.astype(np.float32) * feather[:, :, None]
            frame = np.clip(frame, 0, 255).astype(np.uint8)
            # Subtle cinematic grade and readable phase marker.
            lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8)).apply(lab[:, :, 0])
            frame = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            cv2.putText(frame, trajectory.get("instruction", "Hand trajectory"), (34, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.putText(frame, trajectory.get("instruction", "Hand trajectory"), (34, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
            label = f"{phase}  {index + 1:02d}/{frame_count}"
            size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            x, y = width - size[0] - 34, height - 30
            cv2.rectangle(frame, (x - 12, y - size[1] - 10), (width - 20, y + 9), (232, 184, 72), -1)
            cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.imwrite(str(temp_dir / f"{index:04d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            hole_ratios.append(hole_ratio)
            contacts.append(contact)
    finally:
        dynamic.close()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-framerate", str(fps), "-i", str(temp_dir / "%04d.png"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])
    for path in temp_dir.glob("*.png"):
        path.unlink()
    temp_dir.rmdir()
    return {
        "frames": frame_count,
        "fps": fps,
        "resolution": [width, height],
        "seconds": time.perf_counter() - started,
        "mean_reprojection_hole_ratio": float(np.mean(hole_ratios)),
        "max_reprojection_hole_ratio": float(np.max(hole_ratios)),
        "max_contact_strength": float(np.max(contacts)),
        "cleanup_mask_ratio": float(np.mean(cleanup_mask > 0)),
        "cleanup_inpaint_backend": cleanup_backend,
        "lama_keyframe_count": int(warper.lama_keyframe_count),
        "mean_inpaint_seconds_per_frame": float(warper.inpaint_seconds_total / max(warper.inpaint_frame_count, 1)),
        "lama_stride": int(lama_stride),
        "object_render_backend": "mesh" if object_mesh is not None else "points",
        "object_mesh_vertices": int(len(object_mesh.vertices)) if object_mesh is not None else 0,
        "object_mesh_faces": int(len(object_mesh.faces)) if object_mesh is not None else 0,
        "camera_policy": "phase-aware bounded 2.5D",
    }
