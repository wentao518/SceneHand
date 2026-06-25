from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IDS = [f"sample_{index:02d}" for index in range(1, 21)]
VELOCITY_RE = re.compile(r"adjacent velocity delta ([0-9.]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-API paired trajectory cache audit.")
    parser.add_argument("--main-root", type=Path, default=ROOT / "logs/2026-06-19/main_run_v1")
    parser.add_argument("--linear-root", type=Path, default=ROOT / "logs/2026-06-19/a4_no_minjerk")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/evidence/paired_trajectory")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def stage(root: Path, sample_id: str, index: int, name: str) -> dict[str, Any]:
    return read_json(root / sample_id / f"stage_{index:02d}_{name}" / "summary.json")


def nested_outputs(root: Path, sample_id: str, index: int, name: str) -> dict[str, Any]:
    return stage(root, sample_id, index, name).get("outputs", {})


def velocity(root: Path, sample_id: str) -> tuple[float | None, str]:
    summary = stage(root, sample_id, 7, "trajectory")
    if not summary:
        return None, "not_reached"
    outputs = summary.get("outputs", {})
    value = outputs.get("max_velocity_delta_mps")
    if value is None:
        match = VELOCITY_RE.search(str(outputs.get("error", "")))
        value = float(match.group(1)) if match else None
    passed = summary.get("status") == "success" and outputs.get("validation_passed") is not False
    return (float(value) if value is not None else None), ("pass" if passed else "fail")


def equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if isinstance(a, list) and isinstance(b, list):
        try:
            return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0, atol=1e-9))
        except (TypeError, ValueError):
            return a == b
    return a == b


def cache_supports_replay(root: Path, sample_id: str) -> bool:
    trajectory = nested_outputs(root, sample_id, 7, "trajectory")
    required = {
        "hand_transform",
        "object_transform",
        "hand_pose",
        "table_plane",
        "hand_vertices_local",
        "object_points_local",
        "betas",
        "mano_faces",
    }
    keyframes = trajectory.get("keyframes")
    return isinstance(keyframes, list) and bool(keyframes) and required.issubset(keyframes[0])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    replayable = [sample_id for sample_id in SAMPLE_IDS if cache_supports_replay(args.main_root, sample_id)]
    rows: list[dict[str, Any]] = []
    for sample_id in SAMPLE_IDS:
        main_grounding = nested_outputs(args.main_root, sample_id, 2, "grounding")
        linear_grounding = nested_outputs(args.linear_root, sample_id, 2, "grounding")
        main_geometry = nested_outputs(args.main_root, sample_id, 4, "geometry")
        linear_geometry = nested_outputs(args.linear_root, sample_id, 4, "geometry")
        main_hand = nested_outputs(args.main_root, sample_id, 5, "hand")
        linear_hand = nested_outputs(args.linear_root, sample_id, 5, "hand")
        main_parse = nested_outputs(args.main_root, sample_id, 6, "parse")
        linear_parse = nested_outputs(args.linear_root, sample_id, 6, "parse")
        min_value, min_status = velocity(args.main_root, sample_id)
        linear_value, linear_status = velocity(args.linear_root, sample_id)
        checks = {
            "bbox_match": equal(main_grounding.get("final_bbox"), linear_grounding.get("final_bbox")),
            "object_center_match": equal(main_geometry.get("object_center"), linear_geometry.get("object_center")),
            "table_plane_match": equal(main_geometry.get("table_plane"), linear_geometry.get("table_plane")),
            "final_wrist_match": equal(main_hand.get("final_wrist_3d"), linear_hand.get("final_wrist_3d")),
            "primitives_match": equal(main_parse.get("primitive_sequence"), linear_parse.get("primitive_sequence")),
        }
        rows.append(
            {
                "sample_id": sample_id,
                "min_jerk_max_velocity_delta_mps": min_value,
                "min_jerk_status": min_status,
                "linear_max_velocity_delta_mps": linear_value,
                "linear_status": linear_status,
                **checks,
                "verified_identical_logged_inputs": all(checks.values()),
            }
        )
    write_csv(args.output_dir / "per_sample.csv", rows)
    min_pass = sum(row["min_jerk_status"] == "pass" for row in rows)
    linear_pass = sum(row["linear_status"] == "pass" for row in rows)
    identical = sum(row["verified_identical_logged_inputs"] for row in rows)
    payload = {
        "mode": "log_only_degraded" if len(replayable) != len(SAMPLE_IDS) else "cache_replay",
        "replayable_samples": replayable,
        "sample_count": len(rows),
        "min_jerk_pass": min_pass,
        "linear_pass": linear_pass,
        "verified_identical_logged_inputs": identical,
        "rows": rows,
    }
    (args.output_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# Paired Trajectory Comparison",
        "",
        "## Protocol Status",
        "",
        f"- Mode: `{payload['mode']}`.",
        f"- Samples with complete cached keyframe tensors required for pure replay: {len(replayable)}/20.",
        "- No VLM, SAM2, WiLoR, or pipeline command was invoked by this analysis.",
        "- The Stage 7 cache stores only primitive names and summary metrics, not the transforms, poses, local geometry, MANO parameters, and table-plane tensors needed to recompute interpolation.",
        "- Therefore the table below extracts the existing main and A4 logs. Both runs use the same canonical samples and configuration except interpolation, but they made independent perception calls and RANSAC estimates.",
        f"- Fully identical inputs cannot be verified from the logged summaries ({identical}/20 rows match every logged input field). This is not a clean fixed-input causal replay.",
        "",
        "## Results",
        "",
        f"Min-jerk passes {min_pass}/20 total samples ({min_pass}/19 reaching Stage 7); linear passes {linear_pass}/20 ({linear_pass}/19 reaching Stage 7).",
        "",
        "| sample | min-jerk delta (m/s) | min-jerk | linear delta (m/s) | linear | bbox | geometry center | plane | wrist | primitives | verified paired |",
        "|---|---:|---|---:|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        def number(value: Any) -> str:
            return "n/a" if value is None else f"{float(value):.6f}"
        yn = lambda value: "yes" if value else "no"
        md.append(
            f"| {row['sample_id']} | {number(row['min_jerk_max_velocity_delta_mps'])} | {row['min_jerk_status']} | "
            f"{number(row['linear_max_velocity_delta_mps'])} | {row['linear_status']} | "
            f"{yn(row['bbox_match'])} | {yn(row['object_center_match'])} | {yn(row['table_plane_match'])} | "
            f"{yn(row['final_wrist_match'])} | {yn(row['primitives_match'])} | {yn(row['verified_identical_logged_inputs'])} |"
        )
    md.extend(
        [
            "",
            "## Interpretation",
            "",
            "The observed logs show four linear-only F5 failures (`sample_13`, `sample_15`, `sample_16`, and `sample_17`) while all 19 main samples reaching Stage 7 pass. This is strong robustness evidence under repeated end-to-end runs, but not a clean paired causal estimate because the cache is insufficient and upstream outputs were not frozen. The paper must use this wording and list exact cached replay as future protocol work.",
        ]
    )
    (args.output_dir / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
