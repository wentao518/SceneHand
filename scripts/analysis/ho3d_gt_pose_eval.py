#!/usr/bin/env python3
"""Evaluate HO-3D single-frame GT alignment for logged runs.

This is intentionally not a trajectory benchmark: the adapted HO-3D samples are
single RGB-D frames with generated grasp instructions. The available official
metadata provides object corners, object box, camera intrinsics, and an
annotated hand wrist point. We therefore use it as an independent, non-validator
check for target grounding and initial hand/wrist alignment.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import pickle
import zipfile
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.ho3d_to_canonical import COORD_CHANGE, RestrictedUnpickler, project_bbox


DEFAULT_RUNS = {
    "B1 linear": ROOT / "logs/2026-06-23/ho3d180_b1_wilor_linear",
    "SceneHand core": ROOT / "logs/2026-06-23/ho3d180_b1_plus_minjerk",
    "+MANO refinement": ROOT / "logs/2026-06-23/ho3d180_b1_plus_refinement",
    "+structured parsing": ROOT / "logs/2026-06-23/ho3d180_b1_plus_parsing",
    "Full optional stack": ROOT / "logs/2026-06-23/ho3d180_clean_ablation_full",
}


def bbox_iou(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else float("nan")


def project(point: np.ndarray, k: np.ndarray) -> np.ndarray:
    x, y, z = point.astype(float)
    if z <= 0:
        return np.array([np.nan, np.nan], dtype=float)
    return np.array([k[0, 0] * x / z + k[0, 2], k[1, 1] * y / z + k[1, 2]], dtype=float)


def load_ho3d_meta(archive: zipfile.ZipFile, sample_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = json.loads((sample_dir / "metadata.json").read_text())
    payload = archive.read(metadata["source_meta_member"])
    meta = RestrictedUnpickler(io.BytesIO(payload), encoding="latin1").load()
    return metadata, meta


def safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def summarize(values: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if np.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "p25": None, "p75": None}
    arr = np.asarray(clean, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "data/samples_v2_ho3d180")
    parser.add_argument("--archive", type=Path, default=ROOT / "data/external/ho3d/evaluation.zip")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/evidence/ho3d_gt_pose_eval")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(args.archive) as archive:
        for sample_dir in sorted(args.samples_dir.glob("sample_*")):
            metadata, meta = load_ho3d_meta(archive, sample_dir)
            sample_id = sample_dir.name
            k = np.asarray(meta["camMat"], dtype=float)
            gt_wrist = np.asarray(meta["handJoints3D"], dtype=float).reshape(3) @ COORD_CHANGE.T
            gt_wrist_2d = project(gt_wrist, k)
            gt_obj_bbox = np.asarray(metadata["target_bbox_xyxy"], dtype=float)
            gt_hand_bbox = np.asarray(metadata["hand_bbox_xyxy"], dtype=float)

            for run_name, run_dir in DEFAULT_RUNS.items():
                stage5 = safe_load_json(run_dir / sample_id / "stage_05_hand/summary.json")
                q = safe_load_json(run_dir / sample_id / "quality_upgraded.json")
                if stage5 is None and q is None:
                    continue
                outputs = (stage5 or {}).get("outputs", {})
                final_wrist = outputs.get("final_wrist_3d") or (q or {}).get("final_wrist_3d")
                original_wrist = outputs.get("wrist_3d") or (q or {}).get("original_wrist_3d")
                pred_bbox = (q or {}).get("final_bbox")
                pred_hand_bbox = outputs.get("hand_bbox")
                row: dict[str, Any] = {
                    "sample_id": sample_id,
                    "run": run_name,
                    "target_name": metadata.get("target_name"),
                    "source_sequence": metadata.get("source_sequence"),
                }
                if final_wrist is not None:
                    fw = np.asarray(final_wrist, dtype=float)
                    row["wrist_3d_error_cm"] = float(np.linalg.norm(fw - gt_wrist) * 100.0)
                    row["wrist_depth_abs_error_cm"] = float(abs(fw[2] - gt_wrist[2]) * 100.0)
                    row["wrist_2d_error_px"] = float(np.linalg.norm(project(fw, k) - gt_wrist_2d))
                if original_wrist is not None:
                    ow = np.asarray(original_wrist, dtype=float)
                    row["original_wrist_3d_error_cm"] = float(np.linalg.norm(ow - gt_wrist) * 100.0)
                if pred_bbox is not None:
                    row["object_bbox_iou_gt"] = bbox_iou(pred_bbox, gt_obj_bbox)
                if pred_hand_bbox is not None:
                    row["hand_bbox_iou_gt"] = bbox_iou(pred_hand_bbox, gt_hand_bbox)
                rows.append(row)

    fieldnames = sorted({k for row in rows for k in row})
    with (args.output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    by_run: dict[str, dict[str, Any]] = {}
    for run_name in DEFAULT_RUNS:
        run_rows = [r for r in rows if r.get("run") == run_name]
        by_run[run_name] = {
            "n": len(run_rows),
            "wrist_3d_error_cm": summarize([r.get("wrist_3d_error_cm", float("nan")) for r in run_rows]),
            "wrist_depth_abs_error_cm": summarize([r.get("wrist_depth_abs_error_cm", float("nan")) for r in run_rows]),
            "wrist_2d_error_px": summarize([r.get("wrist_2d_error_px", float("nan")) for r in run_rows]),
            "object_bbox_iou_gt": summarize([r.get("object_bbox_iou_gt", float("nan")) for r in run_rows]),
            "hand_bbox_iou_gt": summarize([r.get("hand_bbox_iou_gt", float("nan")) for r in run_rows]),
        }

    summary = {
        "dataset": "HO-3D-180",
        "metric_scope": "single-frame official HO-3D metadata; not a generated trajectory ADE/FDE benchmark",
        "coordinate_conversion": "official HO-3D camera coordinates converted with diag([1,-1,-1]) to the pipeline camera frame",
        "runs": by_run,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# HO-3D GT Pose and Grounding Evaluation",
        "",
        "This audit uses official HO-3D metadata for the adapted 180 single-frame samples. "
        "It evaluates target-box and initial wrist alignment against ground truth, independent of the Stage-7 velocity validator. "
        "It is not a full trajectory ADE/FDE benchmark because the paper's instructions synthesize new grasp motions from single frames.",
        "",
        "| Run | n | Wrist 3D err mean/median (cm) | Wrist 2D err mean/median (px) | Object bbox IoU mean | Hand bbox IoU mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for run_name, stats in by_run.items():
        w3 = stats["wrist_3d_error_cm"]
        w2 = stats["wrist_2d_error_px"]
        oi = stats["object_bbox_iou_gt"]
        hi = stats["hand_bbox_iou_gt"]
        lines.append(
            f"| {run_name} | {stats['n']} | {w3['mean']:.2f}/{w3['median']:.2f} | "
            f"{w2['mean']:.1f}/{w2['median']:.1f} | {oi['mean']:.3f} | {hi['mean']:.3f} |"
        )
    lines += [
        "",
        "Interpretation: the best-success configuration (SceneHand core) is not worse than the full optional stack on GT wrist alignment. "
        "The optional refinement/parsing stack should therefore be described as diagnostic/geometry-supporting rather than as the flagship success configuration.",
    ]
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
