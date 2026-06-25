from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class InpaintResult:
    image: np.ndarray
    backend: str


@dataclass(frozen=True)
class WarpedRGBD:
    image: np.ndarray
    depth: np.ndarray
    valid_mask: np.ndarray


_LAMA_MODEL = None
_LAMA_FAILURE: str | None = None


def _telea(rgb: np.ndarray, mask: np.ndarray, radius: int = 7) -> InpaintResult:
    cleaned = cv2.inpaint(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, radius, cv2.INPAINT_TELEA)
    return InpaintResult(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB), "telea")


def _lama(rgb: np.ndarray, mask: np.ndarray) -> InpaintResult:
    global _LAMA_MODEL, _LAMA_FAILURE
    if _LAMA_FAILURE is not None:
        raise RuntimeError(_LAMA_FAILURE)
    try:
        if _LAMA_MODEL is None:
            from simple_lama_inpainting import SimpleLama

            _LAMA_MODEL = SimpleLama()
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
        lama_mask = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
        output = _LAMA_MODEL(image, lama_mask)
        output_rgb = np.asarray(output.convert("RGB"), dtype=np.uint8)
        height, width = rgb.shape[:2]
        output_rgb = output_rgb[:height, :width]
        if output_rgb.shape[:2] != (height, width):
            output_rgb = cv2.resize(output_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        return InpaintResult(output_rgb, "lama")
    except Exception as exc:
        _LAMA_FAILURE = f"{type(exc).__name__}: {exc}"
        raise


def inpaint_rgb(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    prefer_lama: bool = True,
    telea_radius: int = 7,
) -> InpaintResult:
    if not np.any(mask):
        return InpaintResult(np.asarray(rgb, dtype=np.uint8).copy(), "none")
    if prefer_lama:
        try:
            return _lama(rgb, mask)
        except Exception:
            pass
    result = _telea(rgb, mask, telea_radius)
    if prefer_lama and _LAMA_FAILURE:
        return InpaintResult(result.image, f"telea_after_lama_failure:{_LAMA_FAILURE}")
    return result


def warp_rgbd_frame(
    source_rgb: np.ndarray,
    source_depth: np.ndarray,
    source_camera_pose: np.ndarray,
    target_camera_pose: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    output_size: tuple[int, int],
) -> WarpedRGBD:
    """Reproject an RGB-D frame between nearby camera poses with z-buffering."""
    width, height = output_size
    source_rgb = np.asarray(source_rgb, dtype=np.uint8)
    source_depth = np.asarray(source_depth, dtype=np.float32)
    ys, xs = np.indices(source_depth.shape, dtype=np.float32)
    z = source_depth
    source_valid = np.isfinite(z) & (z > 0.05)
    if not np.any(source_valid):
        return WarpedRGBD(
            np.zeros((height, width, 3), dtype=np.uint8),
            np.full((height, width), np.inf, dtype=np.float32),
            np.zeros((height, width), dtype=bool),
        )

    source_v, source_u = np.where(source_valid)
    source_z = z[source_valid]
    x = (xs[source_valid] - cx) * source_z / fx
    y = (ys[source_valid] - cy) * source_z / fy
    points_cv = np.column_stack((x, y, source_z, np.ones_like(source_z, dtype=np.float32)))

    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    source_from_cv = np.asarray(source_camera_pose, dtype=np.float32) @ cv_to_gl
    target_cv_from_world = cv_to_gl @ np.linalg.inv(np.asarray(target_camera_pose, dtype=np.float32))
    world = points_cv @ source_from_cv.T
    target = world @ target_cv_from_world.T

    zt = target[:, 2]
    front = zt > 0.05
    if not np.any(front):
        return WarpedRGBD(
            np.zeros((height, width, 3), dtype=np.uint8),
            np.full((height, width), np.inf, dtype=np.float32),
            np.zeros((height, width), dtype=bool),
        )

    target = target[front]
    zt = zt[front]
    source_u = source_u[front]
    source_v = source_v[front]
    px = np.rint(fx * target[:, 0] / zt + cx).astype(np.int32)
    py = np.rint(fy * target[:, 1] / zt + cy).astype(np.int32)
    in_bounds = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    if not np.any(in_bounds):
        return WarpedRGBD(
            np.zeros((height, width, 3), dtype=np.uint8),
            np.full((height, width), np.inf, dtype=np.float32),
            np.zeros((height, width), dtype=bool),
        )

    px = px[in_bounds]
    py = py[in_bounds]
    zt = zt[in_bounds]
    colors = source_rgb[source_v[in_bounds], source_u[in_bounds]]

    order = np.argsort(zt)[::-1]
    image = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    valid_mask = np.zeros((height, width), dtype=bool)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xx = np.clip(px[order] + dx, 0, width - 1)
        yy = np.clip(py[order] + dy, 0, height - 1)
        image[yy, xx] = colors[order]
        depth[yy, xx] = zt[order]
        valid_mask[yy, xx] = True
    return WarpedRGBD(image, depth, valid_mask)
