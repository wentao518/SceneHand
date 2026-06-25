from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


def load_embedded_trajectory(path: Path | str) -> dict[str, object]:
    """Read trajectory arrays already embedded by the existing HTML renderer."""
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"const data=(\{.*?\});\s*\nif\(window\.THREE\)", text, re.DOTALL)
    if match is None:
        raise ValueError(f"embedded trajectory payload not found in {path}")
    data = json.loads(match.group(1))
    for key in ("scenePoints", "handFrames", "objectFrames", "target"):
        values = np.asarray(data[key], dtype=np.float32)
        # Existing HTML stores Three.js coordinates: camera Y and Z are negated.
        values[..., 1:] *= -1.0
        data[key] = values
    data["handFaces"] = np.asarray(data["handFaces"], dtype=np.int32).reshape(-1, 3)
    data["sceneColors"] = np.asarray(data["sceneColors"], dtype=np.uint8).reshape(-1, 3)
    data["objectColors"] = np.asarray(data["objectColors"], dtype=np.uint8).reshape(-1, 3)
    return data


def resample_frames(values: np.ndarray, frame_count: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if len(values) == frame_count:
        return values.copy()
    positions = np.linspace(0.0, len(values) - 1, frame_count)
    left = np.floor(positions).astype(np.int32)
    right = np.minimum(left + 1, len(values) - 1)
    alpha = (positions - left).astype(np.float32)
    shape = (frame_count,) + (1,) * (values.ndim - 1)
    alpha = alpha.reshape(shape)
    return values[left] * (1.0 - alpha) + values[right] * alpha


def projected_bbox(points: np.ndarray, intrinsics: object) -> list[float]:
    points = np.asarray(points)
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-4)
    points = points[valid]
    x = intrinsics.fx * points[:, 0] / points[:, 2] + intrinsics.cx
    y = intrinsics.fy * points[:, 1] / points[:, 2] + intrinsics.cy
    return [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
