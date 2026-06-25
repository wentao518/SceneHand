#!/usr/bin/env python3
"""Evaluate public DiffH2O generated outputs with SceneHand smoothness metrics.

This script intentionally uses the official result file shipped in the
DiffH2O public checkpoint archive. It does not run DiffH2O inference and does
not compare task success, because DiffH2O's public task formulation is GRAB
text-to-3D-HOI rather than source-scene RGB-D animation.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.trajectory_smoothness_independent import normalized_jerk, sparc  # noqa: E402

SRC = (
    ROOT
    / "external_baselines/diffh2o/save/diffh2o_full/samples_000200000/"
    / "results_test_objects_unseen.npy"
)
OUT = ROOT / "paper/evidence/external_diffh2o_public_smoothness"


def path_length(xyz: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))


def resample_xyz(xyz: np.ndarray, n: int = 24) -> np.ndarray:
    if len(xyz) == n:
        return xyz.astype(np.float64)
    old_t = np.linspace(0.0, 1.0, len(xyz))
    new_t = np.linspace(0.0, 1.0, n)
    out = np.stack([np.interp(new_t, old_t, xyz[:, d]) for d in range(3)], axis=1)
    return out.astype(np.float64)


def max_step_speed(xyz: np.ndarray, duration_s: float = 4.0) -> float:
    dt = duration_s / max(1, len(xyz) - 1)
    return float(np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt))


def max_native_step_speed(xyz: np.ndarray, fps: float = 30.0) -> float:
    return float(np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1) * fps))


def summarize(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)) if len(arr) else math.nan,
        "median": float(np.median(arr)) if len(arr) else math.nan,
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)) if len(arr) else math.nan,
        "max": float(np.max(arr)) if len(arr) else math.nan,
    }


def evaluate() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not SRC.exists():
        raise FileNotFoundError(f"Missing public DiffH2O result file: {SRC}")
    data = np.load(SRC, allow_pickle=True).item()
    motion = np.asarray(data["motion"], dtype=np.float64)
    texts = list(data["text"])
    lengths = np.asarray(data["lengths"], dtype=int)
    data_ids = list(data["data_id"])

    rows: list[dict[str, Any]] = []
    for i in range(motion.shape[0]):
        seq = motion[i, 0, : int(lengths[i]), :]
        left = seq[:, 0:3]
        right = seq[:, 3:6]
        left_len = path_length(left)
        right_len = path_length(right)
        active = "left" if left_len >= right_len else "right"
        active_xyz = left if active == "left" else right
        resampled = resample_xyz(active_xyz, 24)
        rows.append(
            {
                "method": "DiffH2O public output",
                "source_file": str(SRC.relative_to(ROOT)),
                "data_id": data_ids[i],
                "text": texts[i],
                "length_frames": int(lengths[i]),
                "active_hand": active,
                "left_path_length_raw": left_len,
                "right_path_length_raw": right_len,
                "active_path_length_raw": path_length(active_xyz),
                "max_step_speed_native_fps30_raw": max_native_step_speed(active_xyz),
                "max_step_speed_resampled24_raw": max_step_speed(resampled),
                "normalized_jerk_resampled24": normalized_jerk(resampled),
                "sparc_resampled24": sparc(resampled),
            }
        )

    summary: dict[str, Any] = {
        "method": "DiffH2O",
        "source": {
            "repository": "https://github.com/facebookresearch/diffh2o",
            "file": str(SRC.relative_to(ROOT)),
            "checkpoint_archive": "diffh2o_full.zip",
            "public_output": "samples_000200000/results_test_objects_unseen.npy",
        },
        "scope": (
            "Official DiffH2O public generated outputs on GRAB test prompts. "
            "Not source-scene RGB-D animation; evaluated only as a cross-method "
            "trajectory smoothness reference."
        ),
        "n_sequences": len(rows),
        "active_hand_selection": "larger raw wrist path length between DiffH2O pos_left and pos_right",
        "metrics": {
            "max_step_speed_native_fps30_raw": (
                "Max frame-to-frame wrist speed in raw DiffH2O coordinate units at 30 fps; "
                "reported for audit only because coordinate scale is not SceneHand meters."
            ),
            "max_step_speed_resampled24_raw": (
                "Max frame-to-frame wrist speed after resampling to 24 frames over 4 s, "
                "in raw DiffH2O coordinate units."
            ),
            "normalized_jerk_resampled24": (
                "Dimensionless squared jerk normalized by duration and path length; "
                "lower is smoother and does not depend on absolute coordinate scale."
            ),
            "sparc_resampled24": "Spectral arc length of speed profile; higher / less negative is smoother.",
        },
        "aggregate": {
            key: summarize([float(r[key]) for r in rows])
            for key in [
                "active_path_length_raw",
                "max_step_speed_native_fps30_raw",
                "max_step_speed_resampled24_raw",
                "normalized_jerk_resampled24",
                "sparc_resampled24",
            ]
        },
    }
    return rows, summary


def write_markdown(summary: dict[str, Any]) -> str:
    agg = summary["aggregate"]
    lines = [
        "# DiffH2O Public Output Smoothness Reference",
        "",
        "This is a real cross-method numeric reference computed from the official DiffH2O public output file bundled with the released checkpoint archive.",
        "It is not an end-to-end source-scene baseline because DiffH2O generates GRAB-space 3D hand-object interactions rather than RGB-D source-scene overlays.",
        "",
        f"- Source file: `{summary['source']['file']}`",
        f"- Number of generated sequences: {summary['n_sequences']}",
        "- Active wrist trajectory: selected as the left/right wrist with larger path length.",
        "- Scale note: raw DiffH2O coordinates are not assumed to be SceneHand meters; use normalized jerk and SPARC for scale-insensitive comparison.",
        "",
        "| Metric | Mean | Median | Std | n |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "max_step_speed_resampled24_raw": "Max step speed, resampled 24 (raw units/s)",
        "normalized_jerk_resampled24": "Normalized jerk, resampled 24",
        "sparc_resampled24": "SPARC, resampled 24",
    }
    for key, label in labels.items():
        vals = agg[key]
        lines.append(f"| {label} | {vals['mean']:.4f} | {vals['median']:.4f} | {vals['std']:.4f} | {vals['n']} |")
    lines += [
        "",
        "Paper-safe interpretation: DiffH2O now has a real numeric smoothness reference in Table 2, but it remains a different task family rather than a direct success-rate competitor.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, summary = evaluate()
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "summary.md").write_text(write_markdown(summary), encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2))


if __name__ == "__main__":
    main()
