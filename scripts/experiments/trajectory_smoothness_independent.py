#!/usr/bin/env python3
"""Validator-independent smoothness metrics for SceneHand and B1 trajectories."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.bc_train import is_success, reconstruct_trajectory, sample_dirs  # noqa: E402

OUT = ROOT / "paper/evidence/trajectory_smoothness_independent"

RUNS = [
    ("SceneHand core", "Custom-20", ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk", "min_jerk"),
    ("SceneHand core", "HO-3D-180", ROOT / "logs/2026-06-23/ho3d180_b1_plus_minjerk", "min_jerk"),
    ("B1 linear", "Custom-20", ROOT / "logs/2026-06-25/custom20_b1_baseline", "linear"),
    ("B1 linear", "HO-3D-180", ROOT / "logs/2026-06-23/ho3d180_b1_wilor_linear", "linear"),
]


def normalized_jerk(traj: np.ndarray, duration_s: float = 4.0) -> float:
    """Dimensionless squared jerk: T^5 / L^2 * integral ||d3x/dt3||^2 dt."""
    xyz = np.asarray(traj[:, :3], dtype=np.float64)
    dt = duration_s / max(1, len(xyz) - 1)
    vel = np.gradient(xyz, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)
    length = float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))
    jerk_energy = float(np.trapz(np.sum(jerk * jerk, axis=1), dx=dt))
    return jerk_energy * (duration_s**5) / (length * length + 1e-12)


def sparc(traj: np.ndarray, duration_s: float = 4.0, padlevel: int = 4, fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Spectral arc length of the speed profile. Higher (less negative) is smoother."""
    xyz = np.asarray(traj[:, :3], dtype=np.float64)
    dt = duration_s / max(1, len(xyz) - 1)
    speed = np.linalg.norm(np.gradient(xyz, dt, axis=0), axis=1)
    if float(np.max(speed)) < 1e-12:
        return 0.0
    speed = speed / (float(np.max(speed)) + 1e-12)
    n_fft = int(2 ** (math.ceil(math.log2(len(speed))) + padlevel))
    spec = np.abs(np.fft.rfft(speed, n=n_fft))
    spec = spec / (float(np.max(spec)) + 1e-12)
    freq = np.fft.rfftfreq(n_fft, d=dt)
    keep = np.where((freq <= fc) & (spec >= amp_th))[0]
    if len(keep) < 2:
        keep = np.where(freq <= fc)[0]
    last = int(keep[-1])
    f = freq[: last + 1] / fc
    s = spec[: last + 1]
    return -float(np.sum(np.sqrt(np.diff(f) ** 2 + np.diff(s) ** 2)))


def stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)) if len(arr) else float("nan"),
        "median": float(np.median(arr)) if len(arr) else float("nan"),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def collect() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, dataset, run, profile in RUNS:
        for sd in sample_dirs(run):
            if not is_success(sd):
                continue
            traj, prov = reconstruct_trajectory(sd, profile)
            rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "sample_id": sd.name,
                    "normalized_jerk": normalized_jerk(traj),
                    "sparc": sparc(traj),
                    "trajectory_source": prov.get("source", "unknown"),
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_key[f"{row['method']}|{row['dataset']}"].append(row)
    summary: dict[str, Any] = {
        "scope": "Validator-independent trajectory smoothness metrics computed from reconstructed 24-frame wrist trajectories.",
        "metrics": {
            "normalized_jerk": "lower is smoother; dimensionless squared jerk normalized by duration and path length",
            "sparc": "higher / less negative is smoother; spectral arc length of the speed profile",
        },
        "by_method_dataset": {},
        "paired_tests": {},
    }
    for key, rs in sorted(by_key.items()):
        method, dataset = key.split("|", 1)
        summary["by_method_dataset"].setdefault(method, {})[dataset] = {
            "normalized_jerk": stats([float(r["normalized_jerk"]) for r in rs]),
            "sparc": stats([float(r["sparc"]) for r in rs]),
        }

    scene = {(r["dataset"], r["sample_id"]): r for r in rows if r["method"] == "SceneHand core"}
    base = {(r["dataset"], r["sample_id"]): r for r in rows if r["method"] == "B1 linear"}
    keys = sorted(scene.keys() & base.keys())
    for metric in ["normalized_jerk", "sparc"]:
        a = np.asarray([float(scene[k][metric]) for k in keys], dtype=np.float64)
        b = np.asarray([float(base[k][metric]) for k in keys], dtype=np.float64)
        stat, p = wilcoxon(a, b)
        summary["paired_tests"][metric] = {
            "n_pairs": int(len(keys)),
            "scenehand_mean": float(np.mean(a)),
            "b1_linear_mean": float(np.mean(b)),
            "wilcoxon_stat": float(stat),
            "p_value": float(p),
            "direction": "lower is better" if metric == "normalized_jerk" else "higher is better",
        }
    return summary


def write_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Validator-Independent Trajectory Smoothness",
        "",
        "These metrics do not use the Stage-7 velocity-change threshold.",
        "They are computed from the same reconstructed 24-frame wrist trajectories used by the BC and robot-readiness analyses.",
        "",
        "| Dataset | Method | Normalized jerk mean | SPARC mean | n |",
        "|---|---|---:|---:|---:|",
    ]
    for method, datasets in summary["by_method_dataset"].items():
        for dataset, vals in datasets.items():
            lines.append(
                f"| {dataset} | {method} | {vals['normalized_jerk']['mean']:.2f} | "
                f"{vals['sparc']['mean']:.3f} | {vals['normalized_jerk']['n']} |"
            )
    lines += ["", "## Paired tests", ""]
    for metric, vals in summary["paired_tests"].items():
        lines.append(
            f"- {metric}: SceneHand mean {vals['scenehand_mean']:.3f}, "
            f"B1 mean {vals['b1_linear_mean']:.3f}, n={vals['n_pairs']}, "
            f"Wilcoxon p={vals['p_value']:.3g} ({vals['direction']})."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "summary.md").write_text(write_markdown(summary), encoding="utf-8")
    print(json.dumps(summary["paired_tests"], indent=2))


if __name__ == "__main__":
    main()
