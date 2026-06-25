from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def jsonable(value: Any) -> Any:
    if hasattr(value, "as_xyxy"):
        return value.as_xyxy()
    if isinstance(value, np.ndarray):
        if value.size > 128:
            return {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "min": float(np.nanmin(value)) if value.size else None,
                "max": float(np.nanmax(value)) if value.size else None,
            }
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class StageContext:
    """Observation-only stage logger.

    The context records summaries and exceptions, then re-raises exceptions so
    the caller's original control flow remains unchanged.
    """

    def __init__(
        self,
        root: Path,
        sample_id: str,
        stage_index: int,
        stage_name: str,
        inputs: dict[str, Any] | None = None,
    ) -> None:
        self.dir = root / sample_id / f"stage_{stage_index:02d}_{stage_name}"
        self.stage_index = stage_index
        self.stage_name = stage_name
        self.inputs = inputs or {}
        self.outputs: dict[str, Any] = {}
        self.started = 0.0

    def __enter__(self) -> "StageContext":
        self.started = time.perf_counter()
        self.dir.mkdir(parents=True, exist_ok=True)
        return self

    def record(self, **outputs: Any) -> None:
        self.outputs.update(outputs)

    def save_mask(self, name: str, mask: np.ndarray) -> str:
        array = np.asarray(mask)
        npy_path = self.dir / f"{name}.npy"
        np.save(npy_path, array)
        if array.ndim == 2:
            png_path = self.dir / f"{name}.png"
            cv2.imwrite(str(png_path), (array.astype(bool).astype(np.uint8) * 255))
        return str(npy_path)

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        elapsed = time.perf_counter() - self.started
        summary = {
            "stage_index": self.stage_index,
            "stage_name": self.stage_name,
            "elapsed_seconds": elapsed,
            "status": "failed" if exc is not None else "success",
            "inputs": jsonable(self.inputs),
            "outputs": jsonable(self.outputs),
        }
        if exc is not None:
            summary["exception"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": "".join(traceback.format_exception(exc_type, exc, tb)),
            }
        (self.dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return False


def write_stage_summary(
    root: Path,
    sample_id: str,
    stage_index: int,
    stage_name: str,
    inputs: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    status: str = "success",
    elapsed_seconds: float = 0.0,
) -> Path:
    stage_dir = root / sample_id / f"stage_{stage_index:02d}_{stage_name}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage_index": stage_index,
        "stage_name": stage_name,
        "elapsed_seconds": elapsed_seconds,
        "status": status,
        "inputs": jsonable(inputs or {}),
        "outputs": jsonable(outputs or {}),
    }
    path = stage_dir / "summary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path

