#!/usr/bin/env python3
"""RRT* wrist-trajectory baseline for robot-readiness comparison.

This is a real RRT* planner with nearest-neighbor search, cost-to-come, and
rewiring. It plans in 3D wrist position space and reuses the existing
robot-readiness metric definitions for apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.bc_train import (
    CUSTOM_DATA,
    CUSTOM_RUN,
    HO_DATA,
    HO_RUN,
    load_json,
    parse_plane,
    reconstruct_trajectory,
    sample_dirs,
)
from scripts.experiments.robot_readiness_eval import (
    OUT as ROBOT_OUT,
    grasp_stability_proxy,
    metric_stats,
    object_center,
    penetration_proxy,
    trajectory_metrics,
)


OUT = ROOT / "paper/evidence/rrt_star_baseline"

STEP_SIZE = 0.02
MAX_ITER = 5000
GOAL_BIAS = 0.10
REWIRE_RADIUS = 0.10
GOAL_TOL = 0.035
TIME_BUDGET_SECONDS = 30.0
FPS24_DT = 4.0 / 23.0


@dataclass
class Node:
    point: np.ndarray
    parent: int
    cost: float


def is_success(sample_dir: Path) -> bool:
    s7 = load_json(sample_dir / "stage_07_trajectory/summary.json")
    return bool(s7 and s7.get("status") == "success" and s7.get("outputs", {}).get("validation_passed", False))


def sample_key(sample_dir: Path, dataset: str) -> str:
    return f"{dataset}:{sample_dir.name}"


def object_radius(sample_dir: Path) -> float:
    s3 = load_json(sample_dir / "stage_03_segmentation/summary.json") or {}
    shape = (s3.get("outputs") or {}).get("mask_shape") or [480, 640]
    area_ratio = float((s3.get("outputs") or {}).get("mask_area_ratio") or 0.01)
    # Conservative sphere proxy derived from visible mask area. Clamped so that
    # the planner treats the object as a real obstacle without making grasp
    # endpoints impossible in noisy logs.
    pixel_scale = math.sqrt(max(area_ratio, 1e-5))
    base = 0.035 + 0.08 * min(pixel_scale, 0.4)
    if max(shape) >= 1000:
        base *= 1.10
    return float(np.clip(base, 0.035, 0.075))


def plane_clearance(point: np.ndarray, plane: np.ndarray) -> float:
    return float(np.dot(point, plane[:3]) + plane[3])


def workspace_valid(point: np.ndarray) -> bool:
    r = float(np.linalg.norm(point))
    return 0.2 <= r <= 0.855


def make_collision_checker(
    plane: np.ndarray,
    obj: np.ndarray,
    radius: float,
    allowed_contact: list[np.ndarray],
):
    allowed_contact = [np.asarray(p, dtype=np.float64) for p in allowed_contact]

    def valid(point: np.ndarray) -> bool:
        point = np.asarray(point, dtype=np.float64)
        if not workspace_valid(point):
            return False
        if plane_clearance(point, plane) < -0.02:
            return False
        dist_obj = float(np.linalg.norm(point - obj))
        if dist_obj < radius:
            # Grasp/lift waypoints may intentionally be near the target object.
            if not any(float(np.linalg.norm(point - p)) <= GOAL_TOL * 1.6 for p in allowed_contact):
                return False
        return True

    return valid


def edge_valid(a: np.ndarray, b: np.ndarray, valid) -> bool:
    dist = float(np.linalg.norm(b - a))
    steps = max(2, int(math.ceil(dist / (STEP_SIZE * 0.5))))
    for t in np.linspace(0.0, 1.0, steps):
        if not valid(a + t * (b - a)):
            return False
    return True


def steer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    norm = float(np.linalg.norm(d))
    if norm <= STEP_SIZE:
        return b.copy()
    return a + d / norm * STEP_SIZE


def reconstruct_path(nodes: list[Node], idx: int) -> np.ndarray:
    pts = []
    while idx >= 0:
        pts.append(nodes[idx].point)
        idx = nodes[idx].parent
    return np.asarray(pts[::-1], dtype=np.float64)


def sample_state(rng: np.random.Generator, bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    lo, hi = bounds
    for _ in range(200):
        p = rng.uniform(lo, hi)
        if workspace_valid(p):
            return p
    return rng.uniform(lo, hi)


def rrt_star_segment(
    start: np.ndarray,
    goal: np.ndarray,
    valid,
    bounds: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
    deadline: float,
) -> tuple[np.ndarray | None, str, int]:
    if not valid(start):
        return None, "invalid_start", 0
    if not valid(goal):
        return None, "invalid_goal", 0

    nodes = [Node(start.copy(), -1, 0.0)]
    points = np.asarray([start], dtype=np.float64)
    tree = cKDTree(points)
    tree_dirty = 0
    best_goal_idx: int | None = None

    for it in range(MAX_ITER):
        if time.perf_counter() > deadline:
            return None, "timeout", len(nodes)
        if rng.random() < GOAL_BIAS:
            target = goal
        else:
            target = sample_state(rng, bounds)

        if tree_dirty:
            points = np.asarray([n.point for n in nodes], dtype=np.float64)
            tree = cKDTree(points)
            tree_dirty = 0
        _, nearest_idx = tree.query(target)
        nearest_idx = int(nearest_idx)
        new_point = steer(nodes[nearest_idx].point, target)
        if not edge_valid(nodes[nearest_idx].point, new_point, valid):
            continue

        near_indices = tree.query_ball_point(new_point, REWIRE_RADIUS)
        parent = nearest_idx
        parent_cost = nodes[nearest_idx].cost + float(np.linalg.norm(new_point - nodes[nearest_idx].point))
        for idx in near_indices:
            cand_cost = nodes[idx].cost + float(np.linalg.norm(new_point - nodes[idx].point))
            if cand_cost < parent_cost and edge_valid(nodes[idx].point, new_point, valid):
                parent = int(idx)
                parent_cost = cand_cost

        new_idx = len(nodes)
        nodes.append(Node(new_point, parent, parent_cost))
        tree_dirty += 1

        # Rewire neighbors through the new node.
        for idx in near_indices:
            idx = int(idx)
            if idx == parent:
                continue
            new_cost = parent_cost + float(np.linalg.norm(nodes[idx].point - new_point))
            if new_cost + 1e-9 < nodes[idx].cost and edge_valid(new_point, nodes[idx].point, valid):
                nodes[idx].parent = new_idx
                nodes[idx].cost = new_cost

        if float(np.linalg.norm(new_point - goal)) <= GOAL_TOL and edge_valid(new_point, goal, valid):
            goal_cost = parent_cost + float(np.linalg.norm(goal - new_point))
            goal_idx = len(nodes)
            nodes.append(Node(goal.copy(), new_idx, goal_cost))
            best_goal_idx = goal_idx
            break

    if best_goal_idx is None:
        return None, "no_path_found", len(nodes)
    return reconstruct_path(nodes, best_goal_idx), "success", len(nodes)


def resample_path(path: np.ndarray, n: int) -> np.ndarray:
    if len(path) == 1:
        return np.repeat(path, n, axis=0)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.repeat(path[:1], n, axis=0)
    targets = np.linspace(0.0, total, n)
    out = []
    for t in targets:
        j = int(np.searchsorted(cum, t, side="right") - 1)
        j = min(max(j, 0), len(seg) - 1)
        w = (t - cum[j]) / max(seg[j], 1e-9)
        out.append(path[j] * (1 - w) + path[j + 1] * w)
    return np.asarray(out, dtype=np.float64)


def stitch_segment_paths(paths: list[np.ndarray]) -> np.ndarray:
    out = []
    for i, p in enumerate(paths):
        out.append(p if i == 0 else p[1:])
    return np.concatenate(out, axis=0)


def keyframes_from_scenehand(sample_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    traj, _ = reconstruct_trajectory(sample_dir, "min_jerk")
    xyz = traj[:, :3].astype(np.float64)
    rpy = traj[:, 3:6].astype(np.float64)
    obj = object_center(sample_dir)
    plane = parse_plane(load_json(sample_dir / "stage_04_geometry/summary.json"))
    normal = plane[:3]
    if np.linalg.norm(normal) < 1e-9:
        normal = np.asarray([0.0, -1.0, 0.0], dtype=np.float64)
    dist = np.linalg.norm(xyz - obj[None, :], axis=1)
    grasp_idx = int(np.argmin(dist))
    tail = xyz[grasp_idx:]
    proj = tail @ normal
    lift_idx = grasp_idx + int(np.argmax(proj))
    return xyz[0], xyz[grasp_idx], xyz[lift_idx], xyz[-1], rpy


def plan_sample(sample_dir: Path, dataset: str, rng: np.random.Generator, time_budget: float) -> dict[str, Any]:
    started = time.perf_counter()
    start, grasp, lift, end, scene_rpy = keyframes_from_scenehand(sample_dir)
    obj = object_center(sample_dir)
    plane = parse_plane(load_json(sample_dir / "stage_04_geometry/summary.json"))
    radius = object_radius(sample_dir)
    waypoints = [start, grasp, lift, end]
    allowed = [grasp, lift]
    valid = make_collision_checker(plane, obj, radius, allowed)
    pts = np.vstack(waypoints + [obj])
    lo = np.minimum(pts.min(axis=0) - 0.25, np.asarray([-0.8, -0.8, 0.15]))
    hi = np.maximum(pts.max(axis=0) + 0.25, np.asarray([0.8, 0.8, 0.9]))
    hi[2] = min(hi[2], 0.95)
    lo[2] = max(lo[2], 0.05)
    deadline = started + time_budget

    segment_paths: list[np.ndarray] = []
    node_counts = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        path, status, nodes = rrt_star_segment(a, b, valid, (lo, hi), rng, deadline)
        node_counts.append(nodes)
        if path is None:
            return {
                "status": "failed",
                "reason": status,
                "sample_id": sample_dir.name,
                "dataset": dataset,
                "seconds": time.perf_counter() - started,
                "nodes": int(sum(node_counts)),
                "object_radius_m": radius,
                "start": start.tolist(),
                "goal": end.tolist(),
            }
        segment_paths.append(path)
    path = stitch_segment_paths(segment_paths)
    xyz24 = resample_path(path, 24)
    # Use SceneHand's rotation timing for a controlled wrist-position-only comparison.
    if scene_rpy.shape[0] != 24:
        idx = np.linspace(0, scene_rpy.shape[0] - 1, 24)
        lo_i = np.floor(idx).astype(int)
        hi_i = np.ceil(idx).astype(int)
        w = idx - lo_i
        rpy24 = scene_rpy[lo_i] * (1 - w[:, None]) + scene_rpy[hi_i] * w[:, None]
    else:
        rpy24 = scene_rpy
    traj = np.concatenate([xyz24, rpy24], axis=1).astype(np.float32)
    return {
        "status": "success",
        "sample_id": sample_dir.name,
        "dataset": dataset,
        "trajectory": traj,
        "seconds": time.perf_counter() - started,
        "nodes": int(sum(node_counts)),
        "path_points": int(len(path)),
        "object_radius_m": radius,
    }


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "jerk_integral",
        "max_acceleration_norm",
        "trajectory_length_m",
        "reachable_frame_ratio",
        "grasp_angular_coverage_proxy",
        "mean_penetration_ratio",
    ]
    return {m: metric_stats([float(r[m]) for r in rows]) for m in metrics}


def load_existing_robot_summary() -> dict[str, Any]:
    return json.loads((ROBOT_OUT / "summary.json").read_text(encoding="utf-8"))


def write_three_way_comparison(rrt_summary: dict[str, Any]) -> None:
    existing = load_existing_robot_summary()["metrics"]
    labels = [
        ("jerk_integral", "Jerk integral", "lower"),
        ("max_acceleration_norm", "Max acceleration norm", "lower"),
        ("trajectory_length_m", "Trajectory length", "lower"),
        ("reachable_frame_ratio", "Reachability ratio", "higher"),
        ("grasp_angular_coverage_proxy", "Grasp coverage proxy", "higher"),
        ("mean_penetration_ratio", "Penetration ratio proxy", "lower"),
    ]
    lines = [
        "# Three-way robot-readiness comparison",
        "",
        "| Metric | SceneHand mean | B1 linear mean | RRT* mean | Best |",
        "|---|---:|---:|---:|---|",
    ]
    for key, name, direction in labels:
        vals = {
            "SceneHand": float(existing["SceneHand"][key]["mean"]),
            "B1 linear": float(existing["B1 linear"][key]["mean"]),
            "RRT*": float(rrt_summary[key]["mean"]),
        }
        best = min(vals, key=vals.get) if direction == "lower" else max(vals, key=vals.get)
        lines.append(f"| {name} | {vals['SceneHand']:.4f} | {vals['B1 linear']:.4f} | {vals['RRT*']:.4f} | {best} |")
    path = ROBOT_OUT / "three_way_comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_md = ROBOT_OUT / "summary.md"
    old = summary_md.read_text(encoding="utf-8") if summary_md.exists() else "# Robot-Readiness Summary\n"
    marker = "## RRT* baseline comparison"
    old = old.split(marker)[0].rstrip()
    add = [
        "",
        marker,
        "",
        f"RRT* planned successfully for {rrt_summary['n_success']} samples and failed for {rrt_summary['n_failed']} samples under a 30-second per-sample budget.",
        "The comparison is apples-to-apples with the existing robot-readiness proxies: the same jerk, acceleration, path length, reachability, grasp-coverage, and penetration-proxy code is used.",
        "",
        (ROBOT_OUT / "three_way_comparison.md").read_text(encoding="utf-8").strip(),
        "",
        "Interpretation: RRT* is a motion-planning baseline, not an instruction parser or grasp-reasoning system. If it improves geometric metrics such as length or reachability, that shows SceneHand and B1 are not motion-planning optimal. If it is weaker on grasp coverage, that reflects the absence of task-aware fingertip or grasp semantics in a wrist-only planner.",
    ]
    summary_md.write_text(old + "\n" + "\n".join(add) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--time-budget", type=float, default=TIME_BUDGET_SECONDS)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    configs = [
        ("Custom-20", CUSTOM_RUN, CUSTOM_DATA),
        ("HO-3D-180", HO_RUN, HO_DATA),
    ]
    candidates: list[tuple[str, Path]] = []
    for dataset, run, _data in configs:
        for sd in sample_dirs(run):
            if is_success(sd):
                candidates.append((dataset, sd))
    if args.max_samples is not None:
        candidates = candidates[: args.max_samples]

    trajectories: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    for i, (dataset, sd) in enumerate(candidates, 1):
        result = plan_sample(sd, dataset, rng, args.time_budget)
        key = sample_key(sd, dataset)
        if result["status"] != "success":
            failures.append(result)
            manifest.append({k: v for k, v in result.items() if k != "trajectory"})
            continue
        traj = result["trajectory"]
        trajectories[key] = traj
        obj = object_center(sd)
        row: dict[str, Any] = {
            "sample_id": sd.name,
            "dataset": dataset,
            "method": "RRT* planned",
            "trajectory_source": "rrt_star_wrist_xyz_scenehand_rpy",
            "seconds": result["seconds"],
            "nodes": result["nodes"],
            "path_points": result["path_points"],
        }
        row.update(trajectory_metrics(traj, dt=FPS24_DT))
        row["grasp_angular_coverage_proxy"] = grasp_stability_proxy(traj, obj)
        pen, pen_source = penetration_proxy(traj, sd, obj)
        row["mean_penetration_ratio"] = pen
        row["penetration_source"] = pen_source
        metric_rows.append(row)
        manifest.append({k: v for k, v in result.items() if k != "trajectory"})
        if i % 25 == 0:
            print(f"processed {i}/{len(candidates)}; successes={len(metric_rows)} failures={len(failures)}", flush=True)

    # Save ragged metadata plus dense trajectories keyed by sample.
    if trajectories:
        keys = np.asarray(sorted(trajectories), dtype=object)
        arr = np.stack([trajectories[k] for k in keys], axis=0)
    else:
        keys = np.asarray([], dtype=object)
        arr = np.zeros((0, 24, 6), dtype=np.float32)
    np.savez_compressed(OUT / "trajectories.npz", trajectories=arr, sample_keys=keys)

    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(metric_rows[0].keys()) if metric_rows else [
            "sample_id",
            "dataset",
            "method",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)

    rrt_metrics = aggregate_metrics(metric_rows)
    summary = {
        "method": "RRT* planned",
        "planner": {
            "state_space": "3D wrist xyz",
            "step_size_m": STEP_SIZE,
            "max_iterations": MAX_ITER,
            "goal_bias": GOAL_BIAS,
            "rewiring_radius_m": REWIRE_RADIUS,
            "goal_tolerance_m": GOAL_TOL,
            "seed": args.seed,
            "time_budget_seconds": args.time_budget,
            "has_rewiring": True,
        },
        "n_candidates": len(candidates),
        "n_success": len(metric_rows),
        "n_failed": len(failures),
        "metrics": rrt_metrics,
        "notes": [
            "RRT* plans wrist xyz only; wrist rotation is copied from the matched SceneHand reconstructed trajectory for controlled position-planning comparison.",
            "Failed RRT* samples are not replaced by linear interpolation or any fallback path.",
        ],
    }
    # Convenience mirror so table writer can read rrt_summary[key].
    summary.update(rrt_metrics)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUT / "failure_log.json").write_text(json.dumps({"failures": failures, "manifest": manifest}, indent=2) + "\n", encoding="utf-8")
    write_three_way_comparison(summary)
    print(json.dumps({"n_candidates": len(candidates), "n_success": len(metric_rows), "n_failed": len(failures)}, indent=2))


if __name__ == "__main__":
    main()
