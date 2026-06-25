from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

from .contracts import CameraIntrinsics, SampleData


# Real competition filenames are not available yet. Update only this mapping
# when the dataset naming convention is confirmed.
FILE_PATTERNS: Dict[str, str] = {
    "rgb": "rgb.jpg",
    "depth": "depth.png",
    "intrinsics": "intrinsics.json",
    "instruction": "instruction.txt",
}

SUPPORTED_RESOLUTIONS = {(640, 480), (1280, 720), (1920, 1080)}
REQUIRED_INTRINSICS = ("fx", "fy", "cx", "cy")
MAX_VALID_DEPTH_MM = 10000  # 10 meters; larger values are invalid sentinels.


class SampleValidationError(ValueError):
    """Raised when a sample does not satisfy the input contract."""


def _required_path(sample_dir: Path, kind: str) -> Path:
    path = sample_dir / FILE_PATTERNS[kind]
    if not path.is_file():
        raise SampleValidationError(f"missing {kind} file: {path}")
    return path


def _load_intrinsics(path: Path) -> CameraIntrinsics:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SampleValidationError(f"invalid intrinsics JSON: {path}: {exc}") from exc

    payload_for_camera = payload.get("color") if isinstance(payload.get("color"), dict) else payload
    missing = [key for key in REQUIRED_INTRINSICS if key not in payload_for_camera]
    if missing:
        raise SampleValidationError(f"intrinsics missing fields {missing}: {path}")

    try:
        values = {key: float(payload_for_camera[key]) for key in REQUIRED_INTRINSICS}
    except (TypeError, ValueError) as exc:
        raise SampleValidationError(f"intrinsics values must be numeric: {path}") from exc
    if values["fx"] <= 0 or values["fy"] <= 0:
        raise SampleValidationError(f"fx and fy must be positive: {path}")
    return CameraIntrinsics(**values)


def load_sample(sample_dir: Path | str) -> SampleData:
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise SampleValidationError(f"sample directory does not exist: {sample_dir}")

    rgb_path = _required_path(sample_dir, "rgb")
    depth_path = _required_path(sample_dir, "depth")
    intrinsics_path = _required_path(sample_dir, "intrinsics")
    instruction_path = _required_path(sample_dir, "instruction")

    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise SampleValidationError(f"failed to read RGB image: {rgb_path}")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    depth_mm = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_mm is None:
        raise SampleValidationError(f"failed to read depth image: {depth_path}")
    if depth_mm.ndim != 2 or depth_mm.dtype != np.uint16:
        raise SampleValidationError(
            f"depth must be single-channel uint16, got shape={depth_mm.shape} "
            f"dtype={depth_mm.dtype}: {depth_path}"
        )
    if rgb.shape[:2] != depth_mm.shape:
        raise SampleValidationError(
            f"RGB/depth size mismatch: rgb={rgb.shape[:2]} depth={depth_mm.shape}"
        )

    height, width = depth_mm.shape
    if (width, height) not in SUPPORTED_RESOLUTIONS:
        raise SampleValidationError(
            f"unsupported resolution {width}x{height}; expected one of "
            f"{sorted(SUPPORTED_RESOLUTIONS)}"
        )

    instruction = instruction_path.read_text(encoding="utf-8").strip()
    if not instruction:
        raise SampleValidationError(f"instruction is empty: {instruction_path}")

    valid_depth_mask = (depth_mm > 0) & (depth_mm < MAX_VALID_DEPTH_MM)
    depth_m = depth_mm.astype(np.float32) / 1000.0
    depth_m[~valid_depth_mask] = np.float32(np.nan)
    return SampleData(
        sample_id=sample_dir.name,
        sample_dir=sample_dir,
        rgb=rgb,
        depth_mm=depth_mm,
        depth_m=depth_m,
        valid_depth_mask=valid_depth_mask,
        intrinsics=_load_intrinsics(intrinsics_path),
        instruction=instruction,
    )


def discover_sample_dirs(input_dir: Path | str) -> list[Path]:
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")

    required_names = tuple(FILE_PATTERNS.values())

    def is_sample_dir(path: Path) -> bool:
        if not path.is_dir():
            return False
        visible_entries = {
            entry.name for entry in path.iterdir() if not entry.name.startswith("_")
        }
        return all(name in visible_entries and (path / name).is_file() for name in required_names)

    if is_sample_dir(input_dir):
        return [input_dir]

    return sorted(
        (
            path
            for path in input_dir.iterdir()
            if not path.name.startswith("_") and is_sample_dir(path)
        ),
        key=lambda path: path.name,
    )
