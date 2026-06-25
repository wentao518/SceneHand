from __future__ import annotations

import cv2
import numpy as np


def skin_color_ratio(rgb_patch: np.ndarray) -> float:
    patch = np.asarray(rgb_patch, dtype=np.uint8)
    if patch.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]
    skin = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    return float(np.mean(skin))


def is_skin_at_point(rgb: np.ndarray, x: int, y: int, radius: int = 7) -> float:
    height, width = rgb.shape[:2]
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    return skin_color_ratio(rgb[y0:y1, x0:x1])


def find_largest_skin_blob_centroid(rgb: np.ndarray) -> np.ndarray | None:
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return None

    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(
        ycrcb,
        np.asarray((0, 133, 77), dtype=np.uint8),
        np.asarray((255, 173, 127), dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.asarray(centroids[largest_label], dtype=np.float64)
