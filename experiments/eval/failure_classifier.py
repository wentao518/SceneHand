from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _stage(stage_outputs: dict[str, Any], name: str) -> dict[str, Any]:
    for key, value in stage_outputs.items():
        if key.endswith(name) or value.get("stage_name") == name:
            return value
    return {}


def classify_failure(
    per_stage_outputs: dict[str, dict[str, Any]],
    final_output: dict[str, Any] | None,
    gt_info: dict[str, Any] | None,
) -> str:
    """Return F1-F7 or OK using deterministic rules."""
    del gt_info
    final_output = final_output or {}

    grounding = _stage(per_stage_outputs, "grounding")
    if grounding.get("status") == "failed" or not grounding.get("outputs", {}).get("final_bbox"):
        return "F1"

    segmentation = _stage(per_stage_outputs, "segmentation")
    seg_outputs = segmentation.get("outputs", {})
    area_ratio = seg_outputs.get("mask_area_ratio")
    if segmentation.get("status") == "failed" or area_ratio is None or float(area_ratio) <= 0.0 or float(area_ratio) > 0.5:
        return "F2"

    hand = _stage(per_stage_outputs, "hand")
    hand_outputs = hand.get("outputs", {})
    confidence = hand_outputs.get("wilor_confidence")
    refine = hand_outputs.get("mano_refine")
    if hand.get("status") == "failed":
        return "F3"
    if confidence is not None and float(confidence) < 0.3:
        return "F3"
    if isinstance(refine, dict) and refine.get("optimizer_success") is False:
        return "F3"

    trajectory = _stage(per_stage_outputs, "trajectory")
    traj_outputs = trajectory.get("outputs", {})
    if trajectory.get("status") == "failed" or traj_outputs.get("validation_passed") is False:
        return "F5"
    if traj_outputs.get("attached_after_grasp") is False:
        return "F4"

    parser = _stage(per_stage_outputs, "parse")
    if parser.get("status") == "failed" or parser.get("outputs", {}).get("schema_valid") is False:
        return "F7"

    render = _stage(per_stage_outputs, "render")
    render_outputs = render.get("outputs", {})
    final_frame = render_outputs.get("final_frame_png")
    if render.get("status") == "failed":
        return "F6"
    if final_frame:
        image = cv2.imread(str(final_frame), cv2.IMREAD_UNCHANGED)
        if image is None:
            return "F6"
        if not np.isfinite(image).all() or float(np.mean(image)) <= 1.0:
            return "F6"
    elif render_outputs.get("final_frame_exists") is False:
        return "F6"

    return "OK"

