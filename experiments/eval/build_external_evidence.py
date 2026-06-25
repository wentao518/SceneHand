#!/usr/bin/env python3
"""Aggregate external RGB-D benchmark logs against canonical GT annotations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


STAGES = {
    1: "load",
    2: "grounding",
    3: "segmentation",
    4: "geometry",
    5: "hand",
    6: "parse",
    7: "trajectory",
    8: "render",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--samples-root", type=Path, required=True)
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def bbox_iou(left: list[float], right: list[float]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(bool)
    right = right.astype(bool)
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 0.0


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def failure_from_stages(stages: dict[int, dict[str, Any]]) -> str:
    mapping = {2: "F1", 3: "F2", 5: "F3", 4: "F4", 7: "F5", 8: "F6", 6: "F7"}
    for index in range(1, 9):
        if stages[index].get("status") == "failed":
            return mapping.get(index, "F7")
    return "OK" if stages[8].get("status") == "success" else "missing"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = load_json(args.logs_root / "inference_20_summary.json", {"samples": {}})
    rows: list[dict[str, Any]] = []
    stage_times: dict[str, list[float]] = defaultdict(list)
    for sample_dir in sorted(args.samples_root.glob("sample_*")):
        sample_id = sample_dir.name
        metadata = load_json(sample_dir / "metadata.json", {})
        stages = {
            index: load_json(
                args.logs_root
                / sample_id
                / f"stage_{index:02d}_{name}"
                / "summary.json",
                {},
            )
            for index, name in STAGES.items()
        }
        for index, name in STAGES.items():
            elapsed = stages[index].get("elapsed_seconds")
            if isinstance(elapsed, (int, float)):
                stage_times[name].append(float(elapsed))
        predicted_bbox = (
            stages[2].get("outputs", {}).get("final_bbox")
            or load_json(
                args.logs_root / sample_id / "grounding_diagnostics.json", {}
            ).get("final_bbox")
        )
        gt_bbox = metadata.get("target_bbox_xyxy")
        box_iou = (
            bbox_iou([float(v) for v in predicted_bbox], [float(v) for v in gt_bbox])
            if predicted_bbox and gt_bbox
            else None
        )
        pred_mask_path = args.logs_root / sample_id / "stage_03_segmentation" / "mask.png"
        gt_mask_path = sample_dir / "gt_target_mask.png"
        pred_mask = cv2.imread(str(pred_mask_path), cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
        segmentation_iou = (
            mask_iou(pred_mask, gt_mask)
            if pred_mask is not None
            and gt_mask is not None
            and pred_mask.shape == gt_mask.shape
            else None
        )
        hand_outputs = stages[5].get("outputs", {})
        trajectory_outputs = stages[7].get("outputs", {})
        sample_run = run.get("samples", {}).get(sample_id, {})
        rows.append(
            {
                "sample_id": sample_id,
                "dataset": metadata.get("dataset"),
                "target_name": metadata.get("target_name"),
                "visible_fraction": metadata.get("target_visible_fraction"),
                "status": sample_run.get("status", "missing"),
                "failure_type": failure_from_stages(stages),
                "bbox_iou": box_iou,
                "bbox_iou_50": bool(box_iou is not None and box_iou >= 0.5),
                "mask_iou": segmentation_iou,
                "mask_iou_50": bool(
                    segmentation_iou is not None and segmentation_iou >= 0.5
                ),
                "hand_success": stages[5].get("status") == "success",
                "keypoint_error_before_px": (
                    hand_outputs.get("keypoint_error_before") or {}
                ).get("mean_px"),
                "keypoint_error_after_px": (
                    hand_outputs.get("keypoint_error_after") or {}
                ).get("mean_px"),
                "trajectory_reached": bool(stages[7]),
                "trajectory_pass": trajectory_outputs.get(
                    "validation_passed", False
                ),
                "max_velocity_delta_mps": trajectory_outputs.get(
                    "max_velocity_delta_mps"
                ),
                "render_success": stages[8].get("status") == "success",
                "seconds": sample_run.get("seconds"),
            }
        )

    numeric = lambda key: [
        float(row[key]) for row in rows if isinstance(row.get(key), (int, float))
    ]
    reached = [row for row in rows if row["trajectory_reached"]]
    summary = {
        "experiment": args.experiment,
        "sample_count": len(rows),
        "success_count": sum(row["status"] == "success" for row in rows),
        "failure_distribution": dict(Counter(row["failure_type"] for row in rows)),
        "bbox_ga_iou50": sum(row["bbox_iou_50"] for row in rows) / len(rows),
        "mean_bbox_iou": mean(numeric("bbox_iou")),
        "mask_ga_iou50": sum(row["mask_iou_50"] for row in rows) / len(rows),
        "mean_mask_iou": mean(numeric("mask_iou")),
        "hand_success_rate": sum(row["hand_success"] for row in rows) / len(rows),
        "trajectory_reached_count": len(reached),
        "trajectory_pass_count": sum(row["trajectory_pass"] for row in reached),
        "trajectory_pass_rate_reached": (
            sum(row["trajectory_pass"] for row in reached) / len(reached)
            if reached
            else None
        ),
        "mean_velocity_delta_mps": mean(numeric("max_velocity_delta_mps")),
        "mean_keypoint_error_before_px": mean(numeric("keypoint_error_before_px")),
        "mean_keypoint_error_after_px": mean(numeric("keypoint_error_after_px")),
        "mean_inference_time_seconds": mean(numeric("seconds")),
        "mean_stage_time_seconds": {
            name: mean(values) for name, values in sorted(stage_times.items())
        },
        "ifa_status": "not independently defined: local detector query is derived from the instruction target",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "per_sample.csv", rows)
    write_csv(
        args.output_dir / "summary.csv",
        [{key: value for key, value in summary.items() if not isinstance(value, dict)}],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
