from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def _mask_bbox(mask: np.ndarray, bbox: list[float] | None, margin: int = 5) -> None:
    if bbox is None:
        return
    height, width = mask.shape
    x0, y0, x1, y1 = (int(round(value)) for value in bbox)
    x0, x1 = max(0, x0 - margin), min(width, x1 + margin)
    y0, y1 = max(0, y0 - margin), min(height, y1 + margin)
    mask[y0:y1, x0:x1] = False


def _colored_box(extents: tuple[float, float, float], transform: np.ndarray, color: list[int]) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents, transform=transform)
    mesh.visual.vertex_colors = np.tile(np.asarray(color, dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def build_rgbd_scene_mesh(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: object,
    output_path: Path | str,
    hand_bbox: list[float] | None = None,
    object_bbox: list[float] | None = None,
    stride: int = 3,
    min_depth: float = 0.3,
    max_depth: float = 3.0,
    max_depth_jump: float = 0.06,
) -> dict[str, object]:
    """Build a color-preserving organized mesh from one RGB-D camera frame."""
    depth = np.asarray(depth_m, dtype=np.float32)
    height, width = depth.shape
    valid = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    _mask_bbox(valid, hand_bbox)
    _mask_bbox(valid, object_bbox)

    ys = np.arange(0, height, stride, dtype=np.int32)
    xs = np.arange(0, width, stride, dtype=np.int32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    z = depth[grid_y, grid_x]
    grid_valid = valid[grid_y, grid_x]
    vertices = np.column_stack((
        (grid_x.ravel() - intrinsics.cx) * z.ravel() / intrinsics.fx,
        (grid_y.ravel() - intrinsics.cy) * z.ravel() / intrinsics.fy,
        z.ravel(),
    )).astype(np.float32)
    colors = np.asarray(rgb, dtype=np.uint8)[grid_y, grid_x].reshape(-1, 3)
    rows, cols = grid_y.shape
    ids = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    faces: list[np.ndarray] = []
    for corners in (
        (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1]),
        (ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]),
    ):
        tri = np.stack(corners, axis=-1).reshape(-1, 3)
        ok = grid_valid.ravel()[tri].all(axis=1)
        tri_z = vertices[tri, 2]
        ok &= (tri_z.max(axis=1) - tri_z.min(axis=1)) <= max_depth_jump
        faces.append(tri[ok])
    faces_array = np.concatenate(faces, axis=0)
    used = np.unique(faces_array)
    remap = np.full(len(vertices), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    mesh = trimesh.Trimesh(
        vertices=vertices[used],
        faces=remap[faces_array],
        vertex_colors=np.column_stack((colors[used], np.full(len(used), 255, dtype=np.uint8))),
        process=False,
    )

    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="rgbd_near_scene")
    valid_vertices = vertices[np.isfinite(vertices).all(axis=1) & (vertices[:, 2] >= min_depth) & (vertices[:, 2] <= max_depth)]
    x_min, y_min, z_min = np.percentile(valid_vertices, 2, axis=0)
    x_max, y_max, z_max = np.percentile(valid_vertices, 98, axis=0)
    center_x = float((x_min + x_max) * 0.5)
    floor_y = float(y_max + 0.03)
    wall_z = float(z_max + 0.5)
    floor_pose = np.eye(4)
    floor_pose[:3, 3] = [center_x, floor_y, float((z_min + wall_z) * 0.5)]
    floor = _colored_box((max(2.0, x_max - x_min + 1.0), 0.02, max(2.0, wall_z - z_min + 1.0)), floor_pose, [80, 82, 86, 255])
    wall_pose = np.eye(4)
    wall_pose[:3, 3] = [center_x, float((y_min + y_max) * 0.5), wall_z]
    wall = _colored_box((max(2.0, x_max - x_min + 1.0), max(2.0, y_max - y_min + 1.0), 0.02), wall_pose, [55, 58, 64, 255])
    scene.add_geometry(floor, node_name="floor_extension")
    scene.add_geometry(wall, node_name="back_wall")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(output_path)
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "stride": int(stride),
        "hand_bbox_masked": hand_bbox,
        "object_bbox_masked": object_bbox,
        "floor_y_m": floor_y,
        "back_wall_z_m": wall_z,
    }
