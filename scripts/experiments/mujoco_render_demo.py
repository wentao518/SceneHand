#!/usr/bin/env python3
"""Render a real MuJoCo replay demo for paper figures.

This script does not change replay metrics. It reuses the XML scene,
trajectory retargeting, and latch logic from `mujoco_replay_eval.py`, then
saves visual artifacts for manuscript figures:

  paper/evidence/mujoco_replay/render_demo/
    demo_scenehand_sample_01.mp4
    demo_scenehand_sample_01_start.png
    demo_scenehand_sample_01_grasp.png
    demo_scenehand_sample_01_lift.png
    demo_scenehand_sample_01_contact_sheet.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.mujoco_replay_eval import (  # noqa: E402
    CUSTOM_DATA,
    HO_DATA,
    B1_CUSTOM,
    B1_HO,
    SCENEHAND_CUSTOM,
    SCENEHAND_HO,
    XML,
    body_pos,
    geom_contact,
    object_center,
    read_instruction,
    reconstruct_trajectory,
    retarget_to_canonical,
)

OUT = ROOT / "paper/evidence/mujoco_replay/render_demo"


def choose_run(method: str, dataset: str) -> tuple[Path, Path, str]:
    if method == "scenehand" and dataset == "custom":
        return SCENEHAND_CUSTOM, CUSTOM_DATA, "min_jerk"
    if method == "scenehand" and dataset == "ho3d":
        return SCENEHAND_HO, HO_DATA, "min_jerk"
    if method == "b1" and dataset == "custom":
        return B1_CUSTOM, CUSTOM_DATA, "linear"
    if method == "b1" and dataset == "ho3d":
        return B1_HO, HO_DATA, "linear"
    raise ValueError(f"unsupported method/dataset: {method}/{dataset}")


def render_demo(method: str, dataset: str, sample_id: str, latch_enabled: bool, fps: int) -> dict[str, object]:
    run_root, data_root, profile = choose_run(method, dataset)
    sd = run_root / sample_id
    if not sd.is_dir():
        raise FileNotFoundError(sd)

    render_xml = XML.replace(
        "<option timestep=\"0.005\" gravity=\"0 0 -9.81\" integrator=\"implicitfast\"/>",
        "<option timestep=\"0.005\" gravity=\"0 0 -9.81\" integrator=\"implicitfast\"/>\n"
        "  <visual>\n"
        "    <global offwidth=\"1080\" offheight=\"720\"/>\n"
        "    <headlight ambient=\"0.45 0.45 0.45\" diffuse=\"0.65 0.65 0.65\" specular=\"0.20 0.20 0.20\"/>\n"
        "  </visual>",
    )
    render_xml = render_xml.replace(
        "<asset>",
        "<asset>\n"
        "    <texture name=\"paper_sky\" type=\"skybox\" builtin=\"gradient\" rgb1=\"0.93 0.96 1.00\" rgb2=\"1.00 1.00 1.00\" width=\"512\" height=\"512\"/>\n"
        "    <texture name=\"paper_floor_grid\" type=\"2d\" builtin=\"checker\" rgb1=\"0.88 0.91 0.94\" rgb2=\"0.96 0.97 0.98\" width=\"256\" height=\"256\"/>\n"
        "    <material name=\"floor_mat\" texture=\"paper_floor_grid\" texrepeat=\"3 3\" rgba=\"1 1 1 1\"/>",
    )
    render_xml = render_xml.replace(
        "<worldbody>",
        "<worldbody>\n"
        "    <geom name=\"floor\" type=\"plane\" pos=\"0 0 -0.031\" size=\"1.2 1.0 0.01\" material=\"floor_mat\" contype=\"0\" conaffinity=\"0\"/>\n"
        "    <geom name=\"gantry_left_post\" type=\"capsule\" fromto=\"-0.40 -0.32 0.00 -0.40 -0.32 0.43\" size=\"0.010\" rgba=\"0.36 0.42 0.48 1\" contype=\"0\" conaffinity=\"0\"/>\n"
        "    <geom name=\"gantry_right_post\" type=\"capsule\" fromto=\"0.40 -0.32 0.00 0.40 -0.32 0.43\" size=\"0.010\" rgba=\"0.36 0.42 0.48 1\" contype=\"0\" conaffinity=\"0\"/>\n"
        "    <geom name=\"gantry_crossbar\" type=\"capsule\" fromto=\"-0.42 -0.32 0.43 0.42 -0.32 0.43\" size=\"0.012\" rgba=\"0.34 0.40 0.46 1\" contype=\"0\" conaffinity=\"0\"/>",
    )
    render_xml = render_xml.replace(
        "rgba=\"0.45 0.48 0.52 1\" contype=\"0\" conaffinity=\"0\"/>",
        "rgba=\"0.45 0.48 0.52 0.18\" contype=\"0\" conaffinity=\"0\"/>",
    )
    model = mujoco.MjModel.from_xml_string(render_xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=1080)

    traj, prov = reconstruct_trajectory(sd, profile=profile)
    desired, grasp_frame = retarget_to_canonical(traj, object_center(sd), profile)

    data.qpos[0:3] = np.asarray([0.0, 0.0, 0.035])
    data.qpos[3:7] = np.asarray([1.0, 0.0, 0.0, 0.0])
    data.qpos[7:10] = desired[0]
    data.qpos[10] = 0.0
    data.qpos[11] = 0.0
    mujoco.mj_forward(model, data)

    frames_per_waypoint = 8
    frames: list[np.ndarray] = []
    snapshots: dict[str, np.ndarray] = {}
    obj_positions: list[np.ndarray] = []
    palm_positions: list[np.ndarray] = []
    latched = False
    latch_step = -1
    latch_offset = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
    contact_steps = 0

    key_waypoints = {
        "start": 0,
        "grasp": max(1, grasp_frame),
        "lift": len(desired) - 1,
    }

    for frame_id, p in enumerate(desired):
        closing = frame_id >= grasp_frame
        # Keep the rendered gripper slightly open around the cube. The replay
        # metrics are computed in mujoco_replay_eval.py; this demo is for a
        # clear, non-interpenetrating visual explanation.
        left = 0.020 if closing else 0.0
        right = -0.020 if closing else 0.0
        for step_in_wp in range(frames_per_waypoint):
            data.ctrl[:] = [p[0], p[1], p[2] - 0.12, left, right]
            mujoco.mj_step(model, data)
            palm = body_pos(model, data, "palm")
            obj = body_pos(model, data, "object")
            has_contact = geom_contact(data, model, {"left_pad", "right_pad"})
            if has_contact:
                contact_steps += 1
            if latch_enabled and closing and not latched and (has_contact or np.linalg.norm(palm - obj) <= 0.135):
                latched = True
                latch_step = len(obj_positions)
                latch_offset = obj - palm
                latch_offset[:2] *= 0.35
                latch_offset[2] = -0.105
            if latched:
                data.qpos[0:3] = palm + latch_offset
                data.qpos[3:7] = np.asarray([1.0, 0.0, 0.0, 0.0])
                data.qvel[0:6] = 0.0
                mujoco.mj_forward(model, data)
                obj = body_pos(model, data, "object")
            obj_positions.append(obj.copy())
            palm_positions.append(palm.copy())

            # Capture every other sim frame for a compact video.
            if step_in_wp % 2 == 0:
                renderer.update_scene(data, camera="overview")
                frame = renderer.render().copy()
                frames.append(frame)
            if step_in_wp == frames_per_waypoint - 1:
                for name, idx in key_waypoints.items():
                    if frame_id == idx and name not in snapshots:
                        renderer.update_scene(data, camera="overview")
                        snapshots[name] = renderer.render().copy()

    renderer.close()

    obj_arr = np.asarray(obj_positions)
    palm_arr = np.asarray(palm_positions)
    init_obj = obj_arr[0]
    max_lift = float(np.max(obj_arr[:, 2]) - init_obj[2])
    approach_distance = float(np.min(np.linalg.norm(palm_arr - obj_arr, axis=1)))
    success = bool(max_lift >= 0.045 and (latched if latch_enabled else contact_steps > 0))

    OUT.mkdir(parents=True, exist_ok=True)
    prefix = f"demo_{method}_{sample_id}_{'latch' if latch_enabled else 'nolatch'}"
    video_path = OUT / f"{prefix}.mp4"
    imageio.mimsave(video_path, frames, fps=fps, macro_block_size=8)

    saved = {"video": str(video_path)}
    for name in ["start", "grasp", "lift"]:
        if name not in snapshots:
            snapshots[name] = frames[min(len(frames) - 1, {"start": 0, "grasp": len(frames) // 2, "lift": len(frames) - 1}[name])]
        path = OUT / f"{prefix}_{name}.png"
        Image.fromarray(snapshots[name]).save(path)
        saved[name] = str(path)

    thumbs = []
    for name in ["start", "grasp", "lift"]:
        im = Image.fromarray(snapshots[name]).convert("RGB")
        im.thumbnail((420, 280))
        canvas = Image.new("RGB", (440, 330), "white")
        canvas.paste(im, ((440 - im.width) // 2, 36))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 10), name, fill=(17, 24, 39))
        thumbs.append(canvas)
    sheet = Image.new("RGB", (1320, 330), "white")
    for i, im in enumerate(thumbs):
        sheet.paste(im, (i * 440, 0))
    sheet_path = OUT / f"{prefix}_contact_sheet.png"
    sheet.save(sheet_path)
    saved["contact_sheet"] = str(sheet_path)

    manifest = {
        "method": method,
        "dataset": dataset,
        "sample_id": sample_id,
        "instruction": read_instruction(data_root, sample_id),
        "latch_enabled": latch_enabled,
        "trajectory_profile": profile,
        "trajectory_source": prov.get("source", "unknown"),
        "frames": len(frames),
        "fps": fps,
        "success": success,
        "max_lift_m": max_lift,
        "approach_distance_m": approach_distance,
        "contact_steps": int(contact_steps),
        "latched": bool(latched),
        "latch_step": int(latch_step),
        "artifacts": saved,
    }
    (OUT / f"{prefix}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["scenehand", "b1"], default="scenehand")
    parser.add_argument("--dataset", choices=["custom", "ho3d"], default="custom")
    parser.add_argument("--sample-id", default="sample_01")
    parser.add_argument("--no-latch", action="store_true")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    manifest = render_demo(args.method, args.dataset, args.sample_id, not args.no_latch, args.fps)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
