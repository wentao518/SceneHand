#!/usr/bin/env python3
"""Robot-readiness metrics for SceneHand and B1 paired trajectories."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT_HINT = Path(__file__).resolve().parents[2]
if str(ROOT_HINT) not in sys.path:
    sys.path.insert(0, str(ROOT_HINT))

from scripts.experiments.bc_train import (
    CUSTOM_DATA,
    CUSTOM_RUN,
    HO_DATA,
    HO_RUN,
    ROOT,
    is_success,
    load_json,
    reconstruct_trajectory,
    sample_dirs,
)


B1_CUSTOM = ROOT / "logs/2026-06-25/custom20_b1_baseline"
B1_HO = ROOT / "logs/2026-06-23/ho3d180_b1_wilor_linear"
SCENEHAND_CORE_CUSTOM = ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk"
SCENEHAND_CORE_HO = ROOT / "logs/2026-06-23/ho3d180_b1_plus_minjerk"
OUT = ROOT / "paper/evidence/robot_readiness"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def all_sample_ids(run: Path) -> set[str]:
    return {p.name for p in sample_dirs(run)}


def metric_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
    }


def trajectory_metrics(traj: np.ndarray, dt: float = 4.0 / 23.0) -> dict[str, float]:
    xyz = traj[:, :3].astype(np.float64)
    vel = np.gradient(xyz, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)
    length = float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))
    return {
        "jerk_integral": float(np.sum(np.linalg.norm(jerk, axis=1)) * dt),
        "max_acceleration_norm": float(np.max(np.linalg.norm(acc, axis=1))),
        "trajectory_length_m": length,
        "reachable_frame_ratio": float(np.mean((np.linalg.norm(xyz, axis=1) >= 0.2) & (np.linalg.norm(xyz, axis=1) <= 0.855))),
    }


def object_center(sample_dir: Path) -> np.ndarray:
    s4 = load_json(sample_dir / "stage_04_geometry/summary.json")
    if not s4:
        return np.asarray([0.0, 0.0, 0.6], dtype=np.float64)
    return np.asarray(s4.get("outputs", {}).get("object_center", [0, 0, 0.6]), dtype=np.float64)


def plane_params(sample_dir: Path) -> np.ndarray:
    from scripts.experiments.bc_train import parse_plane

    return parse_plane(load_json(sample_dir / "stage_04_geometry/summary.json"))


def grasp_stability_proxy(traj: np.ndarray, obj: np.ndarray) -> float:
    # Proxy for five fingertip rays at the grasp keyframe. Dense MANO fingertip
    # artifacts are not retained in current logs; this preserves the angular
    # coverage interpretation from wrist-object geometry.
    xyz = traj[:, :3]
    d = obj - xyz
    grasp_idx = int(np.argmin(np.linalg.norm(d, axis=1)))
    base = xyz[grasp_idx]
    radius = 0.035
    offsets = np.asarray(
        [
            [-0.035, 0.000, 0.010],
            [-0.015, 0.010, 0.030],
            [0.000, 0.012, 0.035],
            [0.015, 0.010, 0.030],
            [0.035, 0.000, 0.010],
        ],
        dtype=np.float64,
    )
    fingertips = base + offsets
    rel = fingertips - obj
    az = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    el = np.arctan2(rel[:, 2], np.linalg.norm(rel[:, :2], axis=1) + 1e-9)
    coverage = (float(np.ptp(az)) + float(np.ptp(el))) / (2 * math.pi)
    dist_score = float(np.exp(-abs(np.linalg.norm(base - obj) - radius) / 0.08))
    return float(np.clip(coverage * dist_score, 0.0, 1.0))


def penetration_proxy(traj: np.ndarray, sample_dir: Path, obj: np.ndarray) -> tuple[float, str]:
    # Prefer future mesh/trimesh artifacts if present; current logs only expose
    # wrist/object/plane summaries, so use a conservative sphere + support-plane proxy.
    plane = plane_params(sample_dir)
    normal, offset = plane[:3], float(plane[3])
    xyz = traj[:, :3].astype(np.float64)
    wrist_clearance = xyz @ normal + offset
    plane_pen = np.maximum(0.0, -wrist_clearance)
    obj_dist = np.linalg.norm(xyz - obj[None, :], axis=1)
    object_pen = np.maximum(0.0, 0.035 - obj_dist)
    ratio = float(np.mean((plane_pen + object_pen) / 0.07))
    return ratio, "support_plane_and_object_sphere_proxy"


def collect() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = [
        ("Custom-20", "SceneHand", SCENEHAND_CORE_CUSTOM, CUSTOM_DATA, "min_jerk"),
        ("Custom-20", "B1 linear", B1_CUSTOM, CUSTOM_DATA, "linear"),
        ("HO-3D-180", "SceneHand", SCENEHAND_CORE_HO, HO_DATA, "min_jerk"),
        ("HO-3D-180", "B1 linear", B1_HO, HO_DATA, "linear"),
    ]
    for dataset, method, run, _data, profile in configs:
        for sd in sample_dirs(run):
            s7 = load_json(sd / "stage_07_trajectory/summary.json")
            if not (s7 and s7.get("status") == "success" and s7.get("outputs", {}).get("validation_passed", False)):
                continue
            try:
                traj, prov = reconstruct_trajectory(sd, profile)
            except Exception:
                continue
            obj = object_center(sd)
            row = {
                "sample_id": sd.name,
                "dataset": dataset,
                "method": method,
                "trajectory_source": prov["source"],
            }
            row.update(trajectory_metrics(traj))
            row["grasp_angular_coverage_proxy"] = grasp_stability_proxy(traj, obj)
            pen, pen_source = penetration_proxy(traj, sd, obj)
            row["mean_penetration_ratio"] = pen
            row["penetration_source"] = pen_source
            rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "jerk_integral",
        "max_acceleration_norm",
        "trajectory_length_m",
        "reachable_frame_ratio",
        "grasp_angular_coverage_proxy",
        "mean_penetration_ratio",
    ]
    summary: dict[str, Any] = {"metrics": {}, "paired_tests": {}, "notes": []}
    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)
    for method, rs in sorted(by_method.items()):
        summary["metrics"][method] = {m: metric_stats([float(r[m]) for r in rs]) for m in metrics}

    for metric in metrics:
        a, b = [], []
        scene = {(r["dataset"], r["sample_id"]): r for r in rows if r["method"] == "SceneHand"}
        base = {(r["dataset"], r["sample_id"]): r for r in rows if r["method"] == "B1 linear"}
        for key in sorted(scene.keys() & base.keys()):
            a.append(float(scene[key][metric]))
            b.append(float(base[key][metric]))
        if len(a) >= 2:
            try:
                stat, p = wilcoxon(a, b)
            except Exception:
                stat, p = float("nan"), float("nan")
            summary["paired_tests"][metric] = {
                "n_pairs": len(a),
                "scenehand_mean": float(np.mean(a)),
                "b1_linear_mean": float(np.mean(b)),
                "wilcoxon_stat": float(stat),
                "p_value": float(p),
            }
    summary["notes"].append("Current logs do not retain dense hand/object meshes per frame; grasp stability and penetration use documented proxies.")
    summary["notes"].append("Franka reachability uses spherical shell r in [0.2, 0.855] m in camera/world coordinates as requested.")
    return summary


def plot(rows: list[dict[str, Any]], out: Path) -> None:
    metrics = [
        ("jerk_integral", "Jerk integral"),
        ("max_acceleration_norm", "Max acceleration"),
        ("trajectory_length_m", "Trajectory length"),
        ("reachable_frame_ratio", "Reachability"),
        ("grasp_angular_coverage_proxy", "Grasp coverage"),
        ("mean_penetration_ratio", "Penetration proxy"),
    ]
    colors = {"SceneHand": "#2F6F9F", "B1 linear": "#C46A3D"}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        data = [[float(r[key]) for r in rows if r["method"] == m] for m in ["SceneHand", "B1 linear"]]
        bp = ax.boxplot(data, labels=["SceneHand", "B1"], patch_artist=True, widths=0.55, showfliers=False)
        for patch, m in zip(bp["boxes"], ["SceneHand", "B1 linear"]):
            patch.set_facecolor(colors[m])
            patch.set_alpha(0.65)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle("Robot-readiness metrics across successful generated trajectories", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(rows, OUT / "distribution_figures.pdf")

    sh = summary["metrics"].get("SceneHand", {})
    b1 = summary["metrics"].get("B1 linear", {})
    text = ["# Robot-Readiness Summary", ""]
    text.append(f"Evaluated {len(rows)} method-sample rows across SceneHand and B1 linear successful trajectories.")
    text.append("")
    for metric in [
        "jerk_integral",
        "max_acceleration_norm",
        "trajectory_length_m",
        "reachable_frame_ratio",
        "grasp_angular_coverage_proxy",
        "mean_penetration_ratio",
    ]:
        if metric in sh and metric in b1:
            text.append(
                f"- {metric}: SceneHand mean {sh[metric]['mean']:.4f}, "
                f"B1 linear mean {b1[metric]['mean']:.4f}."
            )
    text.append("")
    text.append("Dense mesh interpenetration is not available in current logs; penetration is reported with a support-plane/object-sphere proxy.")
    (OUT / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
