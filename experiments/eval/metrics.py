from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def instruction_following_accuracy(
    predicted_target_label: str | None,
    gt_target_label: str | None,
) -> bool:
    """Return whether the predicted manipulated object label matches GT."""
    if predicted_target_label is None or gt_target_label is None:
        return False
    predicted = str(predicted_target_label).strip().casefold()
    target = str(gt_target_label).strip().casefold()
    return bool(predicted and target and predicted == target)


def _bbox_from_any(value: Any) -> np.ndarray:
    if isinstance(value, Mapping):
        if "bbox" in value:
            value = value["bbox"]
        else:
            value = [
                value.get("x_min"),
                value.get("y_min"),
                value.get("x_max"),
                value.get("y_max"),
            ]
    box = np.asarray(value, dtype=np.float64).reshape(-1)
    if box.size != 4 or not np.isfinite(box).all():
        raise ValueError(f"expected finite xyxy bbox, got {value!r}")
    x0, y0, x1, y1 = box.tolist()
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return np.asarray([x0, y0, x1, y1], dtype=np.float64)


def _bbox_iou(a: Any, b: Any) -> float:
    ax0, ay0, ax1, ay1 = _bbox_from_any(a)
    bx0, by0, bx1, by1 = _bbox_from_any(b)
    inter_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    inter_h = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = inter_w * inter_h
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def _mask_iou(a: Any, b: Any) -> float:
    mask_a = np.asarray(a).astype(bool)
    mask_b = np.asarray(b).astype(bool)
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"mask shape mismatch: {mask_a.shape} vs {mask_b.shape}")
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(mask_a, mask_b).sum() / union)


def grounding_accuracy(
    predicted_bbox_or_mask: Any,
    gt_bbox_or_mask: Any,
    iou_threshold: float = 0.5,
) -> bool:
    """Return whether predicted grounding overlaps GT above the IoU threshold."""
    if predicted_bbox_or_mask is None or gt_bbox_or_mask is None:
        return False
    predicted = np.asarray(predicted_bbox_or_mask)
    gt = np.asarray(gt_bbox_or_mask)
    if predicted.ndim >= 2 and gt.ndim >= 2:
        iou = _mask_iou(predicted_bbox_or_mask, gt_bbox_or_mask)
    else:
        iou = _bbox_iou(predicted_bbox_or_mask, gt_bbox_or_mask)
    return bool(iou >= float(iou_threshold))


def per_stage_success_rate(stage_outputs: Mapping[str, Any]) -> dict[str, bool]:
    """Map stage names to success booleans using deterministic status rules."""
    result: dict[str, bool] = {}
    for stage, output in stage_outputs.items():
        if isinstance(output, Mapping):
            if "success" in output:
                result[str(stage)] = bool(output["success"])
            elif "status" in output:
                result[str(stage)] = str(output["status"]).lower() in {
                    "ok",
                    "pass",
                    "passed",
                    "success",
                }
            elif "error" in output:
                result[str(stage)] = False
            else:
                result[str(stage)] = output is not None
        else:
            result[str(stage)] = output is not None
    return result


def inference_time_breakdown(stage_timings: Mapping[str, Any]) -> dict[str, float]:
    """Return finite non-negative per-stage timings in seconds."""
    timings: dict[str, float] = {}
    for stage, value in stage_timings.items():
        seconds = float(value)
        if not np.isfinite(seconds) or seconds < 0.0:
            raise ValueError(f"invalid timing for {stage}: {value!r}")
        timings[str(stage)] = seconds
    return timings


def gpu_memory_peak() -> float:
    """Return peak CUDA memory allocated in GB, or 0.0 when CUDA is unavailable."""
    try:
        import torch
    except ImportError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024.0**3))


def wrist_translation_error(pred_traj: Any, gt_traj: Any) -> float:
    """Mean L2 wrist translation error over frames, for trajectory GT datasets."""
    pred = np.asarray(pred_traj, dtype=np.float64)
    gt = np.asarray(gt_traj, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"trajectory shape mismatch: {pred.shape} vs {gt.shape}")
    if pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError(f"expected trajectory shape (T, 3), got {pred.shape}")
    distances = np.linalg.norm(pred - gt, axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("trajectory contains non-finite values")
    return float(np.mean(distances))


def bbox_iou(predicted_bbox: Any, gt_bbox: Any) -> float:
    """Expose bbox IoU for reports while keeping GA as the canonical boolean."""
    return _bbox_iou(predicted_bbox, gt_bbox)

