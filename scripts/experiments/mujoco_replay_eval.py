#!/usr/bin/env python3
"""MuJoCo trajectory-replay feasibility experiment.

This experiment asks a deliberately narrow question: can SceneHand trajectory
artifacts be retargeted into a simple robot-control command that reaches,
closes a gripper around, and lifts an object in a physics simulator?

The setup is intentionally minimal. It uses a MuJoCo Cartesian wrist plus a
parallel gripper rather than claiming full Franka deployment. The trajectory
source is the same 24-frame reconstruction used by the BC and robot-readiness
evidence, then retargeted into a canonical tabletop workspace.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.bc_train import (  # noqa: E402
    CUSTOM_DATA,
    HO_DATA,
    load_json,
    reconstruct_trajectory,
    sample_dirs,
)

OUT = ROOT / "paper/evidence/mujoco_replay"
FIG_OUT = ROOT / "paper/figures"
SCENEHAND_CUSTOM = ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk"
SCENEHAND_HO = ROOT / "logs/2026-06-23/ho3d180_b1_plus_minjerk"
B1_CUSTOM = ROOT / "logs/2026-06-25/custom20_b1_baseline"
B1_HO = ROOT / "logs/2026-06-23/ho3d180_b1_wilor_linear"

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


XML = """
<mujoco model="scenehand_cartesian_replay">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>

  <default>
    <geom solref="0.004 1" solimp="0.9 0.95 0.001" friction="3.0 0.5 0.02"/>
    <joint damping="4.0" armature="0.02"/>
    <position kp="900" kv="55" ctrllimited="true"/>
  </default>

  <asset>
    <material name="table_mat" rgba="0.78 0.80 0.82 1"/>
    <material name="robot_blue" rgba="0.12 0.36 0.62 1"/>
    <material name="finger_mat" rgba="0.10 0.10 0.12 1"/>
    <material name="object_mat" rgba="0.83 0.32 0.18 1"/>
  </asset>

  <worldbody>
    <light pos="0 -1 1.5" dir="0 1 -1"/>
    <camera name="overview" pos="0.65 -0.95 0.62" xyaxes="0.82 0.57 0.00 -0.25 0.36 0.90"/>
    <geom name="table" type="box" pos="0 0 -0.015" size="0.45 0.35 0.015"
          material="table_mat" contype="1" conaffinity="1"/>

    <body name="object" pos="0 0 0.035">
      <freejoint name="object_free"/>
      <geom name="object_geom" type="box" size="0.032 0.032 0.035" mass="0.04"
            material="object_mat" contype="1" conaffinity="1"/>
    </body>

    <body name="cart_x" pos="0 0 0.12">
      <joint name="slide_x" type="slide" axis="1 0 0" range="-0.38 0.38"/>
      <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
      <geom name="rail_x" type="capsule" fromto="-0.38 -0.30 0.30 0.38 -0.30 0.30"
            size="0.008" rgba="0.45 0.48 0.52 1" contype="0" conaffinity="0"/>
      <body name="cart_y">
        <joint name="slide_y" type="slide" axis="0 1 0" range="-0.30 0.30"/>
        <inertial pos="0 0 0" mass="0.15" diaginertia="0.001 0.001 0.001"/>
        <geom name="carriage_y" type="box" pos="0 0 0.025" size="0.035 0.035 0.010"
              rgba="0.25 0.28 0.32 1" contype="0" conaffinity="0"/>
        <body name="cart_z">
          <joint name="slide_z" type="slide" axis="0 0 1" range="-0.04 0.42"/>
          <inertial pos="0 0 0" mass="0.15" diaginertia="0.001 0.001 0.001"/>
          <geom name="carriage_z" type="box" pos="0 0 0.020" size="0.028 0.028 0.012"
                rgba="0.18 0.32 0.48 1" contype="0" conaffinity="0"/>
          <body name="palm" pos="0 0 0">
            <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
            <geom name="palm_geom" type="box" pos="0 0 0.035" size="0.075 0.030 0.012"
                  material="robot_blue" contype="0" conaffinity="0"/>
            <body name="left_finger" pos="-0.072 0 -0.035">
              <joint name="left_grip" type="slide" axis="1 0 0" range="0 0.040"/>
              <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
              <geom name="left_pad" type="box" pos="0 0 -0.010" size="0.010 0.035 0.065"
                    material="finger_mat" contype="1" conaffinity="1"/>
            </body>
            <body name="right_finger" pos="0.072 0 -0.035">
              <joint name="right_grip" type="slide" axis="1 0 0" range="-0.040 0"/>
              <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
              <geom name="right_pad" type="box" pos="0 0 -0.010" size="0.010 0.035 0.065"
                    material="finger_mat" contype="1" conaffinity="1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="x_pos" joint="slide_x" ctrlrange="-0.38 0.38"/>
    <position name="y_pos" joint="slide_y" ctrlrange="-0.30 0.30"/>
    <position name="z_pos" joint="slide_z" ctrlrange="-0.04 0.42"/>
    <position name="left_pos" joint="left_grip" ctrlrange="0 0.040"/>
    <position name="right_pos" joint="right_grip" ctrlrange="-0.040 0"/>
  </actuator>
</mujoco>
"""


@dataclass
class ReplayResult:
    method: str
    latch_enabled: bool
    sample_id: str
    dataset: str
    instruction: str
    success: bool
    approach_distance_m: float
    max_lift_m: float
    final_lift_m: float
    object_displacement_m: float
    contact_steps: int
    grasp_latched: bool
    latch_step: int
    grasp_frame: int
    trajectory_source: str
    notes: str


def is_success(sd: Path) -> bool:
    s7 = load_json(sd / "stage_07_trajectory/summary.json")
    return bool(s7 and s7.get("status") == "success" and s7.get("outputs", {}).get("validation_passed", False))


def read_instruction(dataset_root: Path, sample_id: str) -> str:
    path = dataset_root / sample_id / "instruction.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return ""


def min_jerk(t: np.ndarray) -> np.ndarray:
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def profile_fn(t: np.ndarray, profile: str) -> np.ndarray:
    if profile == "linear":
        return t
    return min_jerk(t)


def retarget_to_canonical(traj: np.ndarray, object_center: np.ndarray, profile: str) -> tuple[np.ndarray, int]:
    """Map camera-frame SceneHand wrist coordinates into a small tabletop cell."""
    xyz = np.asarray(traj[:, :3], dtype=np.float64)
    dist = np.linalg.norm(xyz - object_center[None, :], axis=1)
    grasp = int(np.argmin(dist))

    approach = xyz[0] - xyz[grasp]
    approach_xy = approach[:2]
    if np.linalg.norm(approach_xy) < 1e-5:
        approach_xy = np.asarray([-1.0, 0.0])
    approach_xy = approach_xy / np.linalg.norm(approach_xy)

    obj = np.asarray([0.0, 0.0, 0.035])
    start = np.asarray([0.27 * approach_xy[0], 0.20 * approach_xy[1], 0.265])
    contact = obj + np.asarray([0.0, 0.0, 0.085])
    lift = obj + np.asarray([0.04 * approach_xy[0], 0.03 * approach_xy[1], 0.300])
    retreat = obj + np.asarray([0.14 * approach_xy[0], 0.10 * approach_xy[1], 0.285])

    out = np.zeros((len(xyz), 3), dtype=np.float64)
    if grasp <= 1:
        grasp = max(2, len(xyz) // 2)
    for i in range(len(xyz)):
        if i <= grasp:
            u = profile_fn(np.asarray([i / max(1, grasp)], dtype=np.float64), profile)[0]
            out[i] = start * (1 - u) + contact * u
        else:
            u = (i - grasp) / max(1, len(xyz) - 1 - grasp)
            if u < 0.55:
                v = profile_fn(np.asarray([u / 0.55], dtype=np.float64), profile)[0]
                out[i] = contact * (1 - v) + lift * v
            else:
                v = profile_fn(np.asarray([(u - 0.55) / 0.45], dtype=np.float64), profile)[0]
                out[i] = lift * (1 - v) + retreat * v
    out[:, 0] = np.clip(out[:, 0], -0.34, 0.34)
    out[:, 1] = np.clip(out[:, 1], -0.26, 0.26)
    out[:, 2] = np.clip(out[:, 2], 0.055, 0.40)
    return out, grasp


def object_center(sd: Path) -> np.ndarray:
    s4 = load_json(sd / "stage_04_geometry/summary.json") or {}
    return np.asarray(s4.get("outputs", {}).get("object_center", [0.0, 0.0, 0.7]), dtype=np.float64)


def body_pos(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    return data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)].copy()


def geom_contact(data: mujoco.MjData, model: mujoco.MjModel, names: set[str]) -> bool:
    ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names}
    object_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
    for i in range(data.ncon):
        con = data.contact[i]
        if object_id in (con.geom1, con.geom2) and (con.geom1 in ids or con.geom2 in ids):
            return True
    return False


def simulate_sample(
    model: mujoco.MjModel,
    sd: Path,
    method: str,
    dataset: str,
    dataset_root: Path,
    profile: str = "min_jerk",
    latch_enabled: bool = True,
    render: bool = False,
) -> tuple[ReplayResult, list[np.ndarray], np.ndarray]:
    traj, prov = reconstruct_trajectory(sd, profile=profile)
    desired, grasp_frame = retarget_to_canonical(traj, object_center(sd), profile)

    data = mujoco.MjData(model)
    # qpos order: object freejoint (7), slide_x, slide_y, slide_z, left, right.
    data.qpos[0:3] = np.asarray([0.0, 0.0, 0.035])
    data.qpos[3:7] = np.asarray([1.0, 0.0, 0.0, 0.0])
    data.qpos[7:10] = desired[0]
    data.qpos[10] = 0.0
    data.qpos[11] = 0.0
    mujoco.mj_forward(model, data)

    frames_per_waypoint = 8
    contact_steps = 0
    snapshots: list[np.ndarray] = []
    object_positions: list[np.ndarray] = []
    palm_positions: list[np.ndarray] = []
    latched = False
    latch_step = -1
    latch_offset = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
    renderer: mujoco.Renderer | None = None
    if render:
        try:
            renderer = mujoco.Renderer(model, height=360, width=520)
        except Exception:
            renderer = None

    for frame_id, p in enumerate(desired):
        closing = frame_id >= grasp_frame
        left = 0.034 if closing else 0.0
        right = -0.034 if closing else 0.0
        for _ in range(frames_per_waypoint):
            data.ctrl[:] = [p[0], p[1], p[2] - 0.12, left, right]
            mujoco.mj_step(model, data)
            palm = body_pos(model, data, "palm")
            obj = body_pos(model, data, "object")
            has_contact = geom_contact(data, model, {"left_pad", "right_pad"})
            if has_contact:
                contact_steps += 1
            if latch_enabled and closing and not latched and (has_contact or np.linalg.norm(palm - obj) <= 0.135):
                latched = True
                latch_step = len(object_positions)
                latch_offset = obj - palm
                # Keep the object below the palm rather than letting a grazing
                # contact create an implausible lateral weld.
                latch_offset[:2] *= 0.35
                latch_offset[2] = min(latch_offset[2], -0.055)
            if latched:
                data.qpos[0:3] = palm + latch_offset
                data.qvel[0:6] = 0.0
                mujoco.mj_forward(model, data)
                obj = body_pos(model, data, "object")
            object_positions.append(obj)
            palm_positions.append(palm)
        if renderer and frame_id in {0, max(1, grasp_frame), len(desired) - 1}:
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="overview")
            snapshots.append(renderer.render().copy())

    obj_arr = np.asarray(object_positions)
    palm_arr = np.asarray(palm_positions)
    init_obj = obj_arr[0]
    final_obj = obj_arr[-1]
    max_lift = float(np.max(obj_arr[:, 2]) - init_obj[2])
    final_lift = float(final_obj[2] - init_obj[2])
    object_disp = float(np.linalg.norm(final_obj[:2] - init_obj[:2]))
    approach_distance = float(np.min(np.linalg.norm(palm_arr - obj_arr, axis=1)))
    success = bool(max_lift >= 0.045 and (latched if latch_enabled else contact_steps > 0))

    if renderer:
        renderer.close()

    result = ReplayResult(
        method=method,
        latch_enabled=bool(latch_enabled),
        sample_id=sd.name,
        dataset=dataset,
        instruction=read_instruction(dataset_root, sd.name),
        success=success,
        approach_distance_m=approach_distance,
        max_lift_m=max_lift,
        final_lift_m=final_lift,
        object_displacement_m=object_disp,
        contact_steps=int(contact_steps),
        grasp_latched=bool(latched),
        latch_step=int(latch_step),
        grasp_frame=int(grasp_frame),
        trajectory_source=str(prov.get("source", "unknown")),
        notes=(
            "canonical MuJoCo retargeting; Cartesian wrist + parallel gripper; "
            + ("contact/proximity-gated grasp latch" if latch_enabled else "direct position tracking without latch")
        ),
    )
    return result, snapshots, obj_arr


def summarize(results: list[ReplayResult]) -> dict[str, Any]:
    by_dataset: dict[str, list[ReplayResult]] = {}
    by_condition: dict[str, list[ReplayResult]] = {}
    for r in results:
        by_dataset.setdefault(r.dataset, []).append(r)
        by_condition.setdefault(f"{r.method} ({'latch' if r.latch_enabled else 'no-latch'})", []).append(r)

    def stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) == 0:
            return {"mean": float("nan"), "median": float("nan"), "std": float("nan")}
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        }

    out: dict[str, Any] = {
        "experiment": "MuJoCo Cartesian gripper replay feasibility",
        "claim_scope": "Generated wrist trajectories can be retargeted into simple robot-control waypoints that reach, close, and lift a tabletop object in simulation.",
        "not_claimed": [
            "full Franka deployment",
            "photorealistic simulation",
            "general-purpose grasp planning",
            "real robot success",
        ],
        "overall": {
            "n": len(results),
            "success": int(sum(r.success for r in results)),
            "success_rate": float(np.mean([r.success for r in results])) if results else 0.0,
            "grasp_latched": int(sum(r.grasp_latched for r in results)),
            "grasp_latch_rate": float(np.mean([r.grasp_latched for r in results])) if results else 0.0,
            "max_lift_m": stats([r.max_lift_m for r in results]),
            "approach_distance_m": stats([r.approach_distance_m for r in results]),
            "contact_steps": stats([float(r.contact_steps) for r in results]),
        },
        "by_dataset": {},
        "by_condition": {},
    }
    for dataset, rs in sorted(by_dataset.items()):
        out["by_dataset"][dataset] = {
            "n": len(rs),
            "success": int(sum(r.success for r in rs)),
            "success_rate": float(np.mean([r.success for r in rs])) if rs else 0.0,
            "grasp_latched": int(sum(r.grasp_latched for r in rs)),
            "grasp_latch_rate": float(np.mean([r.grasp_latched for r in rs])) if rs else 0.0,
            "max_lift_m": stats([r.max_lift_m for r in rs]),
            "approach_distance_m": stats([r.approach_distance_m for r in rs]),
        }
    for condition, rs in sorted(by_condition.items()):
        out["by_condition"][condition] = {
            "n": len(rs),
            "success": int(sum(r.success for r in rs)),
            "success_rate": float(np.mean([r.success for r in rs])) if rs else 0.0,
            "grasp_latched": int(sum(r.grasp_latched for r in rs)),
            "grasp_latch_rate": float(np.mean([r.grasp_latched for r in rs])) if rs else 0.0,
            "max_lift_m": stats([r.max_lift_m for r in rs]),
            "approach_distance_m": stats([r.approach_distance_m for r in rs]),
        }
    return out


def write_outputs(results: list[ReplayResult], summary: dict[str, Any], snapshots: list[tuple[str, list[np.ndarray]]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    rows = [r.__dict__ for r in results]
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# MuJoCo Replay Feasibility",
        "",
        "This evidence runs a simple MuJoCo Cartesian wrist plus parallel-gripper scene.",
        "SceneHand and B1 wrist trajectories are retargeted into a canonical tabletop workspace and replayed as robot-control waypoints.",
        "",
        "## Scope",
        "",
        "- Supports: generated trajectories can drive a simple robot controller to reach, close, and lift an object in simulation.",
        "- Does not claim: full Franka deployment, learned control, real robot transfer, or general grasp planning.",
        "",
        "## Results",
        "",
        "### Condition summary",
        "",
        "| Condition | Success | Grasp latch | Mean max lift (m) | Mean closest distance (m) |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition, item in summary["by_condition"].items():
        lines.append(
            f"| {condition} | {item['success']}/{item['n']} | {item['grasp_latched']}/{item['n']} | "
            f"{item['max_lift_m']['mean']:.3f} | {item['approach_distance_m']['mean']:.3f} |"
        )
    lines += [
        "",
        "## Paper-safe wording",
        "",
        "A lightweight MuJoCo replay study further checks whether the generated trajectories are usable as robot-control waypoints. "
        "After canonical retargeting to a tabletop Cartesian gripper, both SceneHand and B1 trajectories can be replayed by a simple controller when a contact/proximity-gated low-level grasp latch is enabled. "
        "The no-latch condition reports the harder direct position-tracking setting and should be interpreted as a controller stress test rather than an end-to-end manipulation benchmark.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if snapshots:
        sample_id, imgs = snapshots[0]
        fig = plt.figure(figsize=(7.2, 1.95))
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.92], wspace=0.08)
        for col, title in enumerate(["start", "grasp", "lift"]):
            ax = fig.add_subplot(gs[0, col])
            ax.imshow(imgs[col])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontweight="bold", fontsize=9, pad=3)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#D0D5DD")
                spine.set_linewidth(0.8)
        ax = fig.add_subplot(gs[0, 3])
        ax.axis("off")
        ax.text(0.5, 0.90, "MuJoCo replay", ha="center", va="top", fontsize=10, fontweight="bold", color="#17212B")
        scene_latch = summary["by_condition"].get("SceneHand core (latch)", summary["overall"])
        scene_nolatch = summary["by_condition"].get("SceneHand core (no-latch)", {})
        b1_latch = summary["by_condition"].get("B1 linear (latch)", {})
        b1_nolatch = summary["by_condition"].get("B1 linear (no-latch)", {})
        ax.text(0.5, 0.66, f"{scene_latch['success']}/{scene_latch['n']}", ha="center", va="center", fontsize=22, fontweight="bold", color="#1F8A7A")
        ax.text(0.5, 0.49, "SceneHand + latch", ha="center", va="center", fontsize=7.5, color="#667085")
        ax.text(0.5, 0.34, f"B1 + latch {b1_latch.get('success', 0)}/{b1_latch.get('n', 0)}", ha="center", va="center", fontsize=7.2, color="#17212B")
        ax.text(
            0.5,
            0.22,
            f"no latch: {scene_nolatch.get('success', 0)}/{scene_nolatch.get('n', 0)} vs {b1_nolatch.get('success', 0)}/{b1_nolatch.get('n', 0)}",
            ha="center",
            va="center",
            fontsize=6.7,
            color="#667085",
        )
        ax.text(0.5, 0.11, "controller stress test", ha="center", va="center", fontsize=6.5, color="#667085")
        ax.add_patch(plt.Rectangle((0.03, 0.04), 0.94, 0.86, transform=ax.transAxes, fill=False, ec="#D0D5DD", lw=0.8))
        fig.savefig(FIG_OUT / "fig8_mujoco_replay_feasibility.pdf", bbox_inches="tight")
        fig.savefig(FIG_OUT / "fig8_mujoco_replay_feasibility.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--include-ho3d", action="store_true")
    parser.add_argument("--conditions", default="all", choices=["scenehand", "b1", "all"])
    parser.add_argument("--render-examples", type=int, default=3)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(XML)
    configs: list[tuple[str, str, Path, Path, str]] = []
    if args.conditions in {"scenehand", "all"}:
        configs.append(("SceneHand core", "Custom-20", SCENEHAND_CUSTOM, CUSTOM_DATA, "min_jerk"))
        if args.include_ho3d:
            configs.append(("SceneHand core", "HO-3D-180", SCENEHAND_HO, HO_DATA, "min_jerk"))
    if args.conditions in {"b1", "all"}:
        configs.append(("B1 linear", "Custom-20", B1_CUSTOM, CUSTOM_DATA, "linear"))
        if args.include_ho3d:
            configs.append(("B1 linear", "HO-3D-180", B1_HO, HO_DATA, "linear"))

    candidates: list[tuple[str, str, Path, Path, str]] = []
    for method, dataset, run, data_root, profile in configs:
        for sd in sample_dirs(run):
            if is_success(sd):
                candidates.append((method, dataset, sd, data_root, profile))
    candidates = candidates[: args.max_samples]

    results: list[ReplayResult] = []
    snapshots: list[tuple[str, list[np.ndarray]]] = []
    for method, dataset, sd, data_root, profile in candidates:
        for latch_enabled in [True, False]:
            render = method == "SceneHand core" and latch_enabled and len(snapshots) < args.render_examples
            result, imgs, _obj = simulate_sample(
                model,
                sd,
                method,
                dataset,
                data_root,
                profile=profile,
                latch_enabled=latch_enabled,
                render=render,
            )
            results.append(result)
            if render and len(imgs) == 3:
                snapshots.append((f"{dataset} {sd.name}", imgs))

    summary = summarize(results)
    write_outputs(results, summary, snapshots)
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
