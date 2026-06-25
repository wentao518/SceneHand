from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IDS = [f"sample_{index:02d}" for index in range(1, 21)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build traceable evidence from StageContext logs.")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def stage(logs_root: Path, sample_id: str, index: int, name: str) -> dict[str, Any]:
    return read_json(logs_root / sample_id / f"stage_{index:02d}_{name}" / "summary.json", {})


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_proxy(logs_root: Path, sample_id: str) -> tuple[bool, float | None]:
    summary = stage(logs_root, sample_id, 3, "segmentation")
    if summary.get("status") != "success":
        return False, None
    outputs = summary.get("outputs", {})
    npy_path = Path(outputs.get("mask_npy", ""))
    png_path = Path(outputs.get("mask_png", ""))
    if not npy_path.is_absolute():
        npy_path = ROOT / npy_path
    if not png_path.is_absolute():
        png_path = ROOT / png_path
    if not npy_path.is_file() or not png_path.is_file():
        return False, None
    mask = np.asarray(np.load(npy_path)).astype(bool)
    png = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if png is None or png.shape != mask.shape:
        return False, None
    png_mask = png > 0
    union = np.logical_or(mask, png_mask).sum()
    iou = float(np.logical_and(mask, png_mask).sum() / union) if union else 0.0
    return bool(mask.any() and iou >= 0.999), iou


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_summary = read_json(args.logs_root / "inference_20_summary.json", {"samples": {}})
    normalized_summary = read_json(args.output_dir / "normalized_ifa" / "summary.json", {})
    normalized_rows_path = args.output_dir / "normalized_ifa" / "per_sample.csv"
    normalized_rows = {}
    if normalized_rows_path.is_file():
        with normalized_rows_path.open(encoding="utf-8", newline="") as handle:
            normalized_rows = {row["sample_id"]: row for row in csv.DictReader(handle)}
    failures = read_json(args.output_dir / "failure_taxonomy.json", {"counts": {}, "rows": []})
    failure_by_sample = {row["sample_id"]: row["failure_type"] for row in failures["rows"]}

    stage_times: dict[str, list[float]] = defaultdict(list)
    per_sample: list[dict[str, Any]] = []
    dual_count = single_count = local_count = grounding_failed_count = grounding_fallback_count = 0
    proxy_passes = 0
    keypoint_before: list[float] = []
    keypoint_after: list[float] = []
    for sample_id in SAMPLE_IDS:
        sample_run = run_summary.get("samples", {}).get(sample_id, {})
        grounding = stage(args.logs_root, sample_id, 2, "grounding")
        hand = stage(args.logs_root, sample_id, 5, "hand")
        trajectory = stage(args.logs_root, sample_id, 7, "trajectory")
        votes = grounding.get("outputs", {}).get("vlm_votes") or {}
        payloads = votes.get("payloads") or {}
        plus_payload = payloads.get("plus") or {}
        max_payload = payloads.get("max") or {}
        has_plus = plus_payload.get("_backend") == "api"
        has_max = max_payload.get("_backend") == "api"
        if grounding.get("status") != "success":
            grounding_mode = "failed"
            grounding_failed_count += 1
        elif has_plus and has_max:
            grounding_mode = "dual_vlm"
            dual_count += 1
        elif has_plus or has_max:
            grounding_mode = "single_vlm"
            single_count += 1
        else:
            grounding_mode = "local_fallback"
            local_count += 1
        actions = sample_run.get("actions") or []
        used_grounding_fallback = any(action.get("type") == "grounding_fallback" for action in actions)
        grounding_fallback_count += int(used_grounding_fallback)

        proxy_ok, mask_iou = mask_proxy(args.logs_root, sample_id)
        proxy_passes += int(proxy_ok)
        hand_outputs = hand.get("outputs", {})
        before = (hand_outputs.get("keypoint_error_before") or {}).get("mean_px")
        after = (hand_outputs.get("keypoint_error_after") or {}).get("mean_px")
        if isinstance(before, (int, float)):
            keypoint_before.append(float(before))
        if isinstance(after, (int, float)):
            keypoint_after.append(float(after))
        trajectory_outputs = trajectory.get("outputs", {})
        norm_row = normalized_rows.get(sample_id, {})
        per_sample.append(
            {
                "sample_id": sample_id,
                "status": sample_run.get("status", "missing"),
                "seconds": sample_run.get("seconds"),
                "predicted_label": norm_row.get("predicted_label") or None,
                "strict_match": norm_row.get("strict_match") == "True",
                "normalized_match": norm_row.get("normalized_match") == "True",
                "failure_type": failure_by_sample.get(sample_id, "missing"),
                "grounding_mode": grounding_mode,
                "grounding_final_source": votes.get("final_source"),
                "grounding_fallback_used": used_grounding_fallback,
                "proxy_ga_pass": proxy_ok,
                "mask_npy_png_iou": mask_iou,
                "keypoint_mean_error_before_px": before,
                "keypoint_mean_error_after_px": after,
                "trajectory_validation_passed": trajectory_outputs.get("validation_passed", False),
                "max_velocity_delta_mps": trajectory_outputs.get("max_velocity_delta_mps"),
                "retry_count": 0,
            }
        )
        for stage_dir in (args.logs_root / sample_id).glob("stage_*"):
            summary = read_json(stage_dir / "summary.json", {})
            elapsed = summary.get("elapsed_seconds")
            if isinstance(elapsed, (int, float)):
                stage_times[summary.get("stage_name", stage_dir.name)].append(float(elapsed))

    successes = [row["sample_id"] for row in per_sample if row["status"] == "success"]
    failed = [row["sample_id"] for row in per_sample if row["status"] != "success"]
    seconds = [float(row["seconds"]) for row in per_sample if isinstance(row["seconds"], (int, float))]
    summary = {
        "experiment": args.experiment,
        "logs_root": str(args.logs_root),
        "sample_count": len(SAMPLE_IDS),
        "success_count": len(successes),
        "failed_count": len(failed),
        "success_samples": successes,
        "failed_samples": failed,
        "strict_ifa": normalized_summary.get("strict_ifa_all_samples"),
        "strict_correct": normalized_summary.get("strict_correct"),
        "normalized_ifa": normalized_summary.get("normalized_ifa_all_samples_missing_as_incorrect"),
        "normalized_correct": normalized_summary.get("normalized_correct"),
        "proxy_ga": proxy_passes / len(SAMPLE_IDS),
        "proxy_ga_correct": proxy_passes,
        "ga_source": "sam2_self_consistency",
        "mean_inference_time_seconds": mean(seconds),
        "mean_per_stage_time_seconds": {name: mean(values) for name, values in sorted(stage_times.items())},
        "failure_distribution": dict(Counter(row["failure_type"] for row in per_sample)),
        "dual_vlm_samples": dual_count,
        "single_vlm_samples": single_count,
        "local_grounding_samples": local_count,
        "grounding_failed_samples": grounding_failed_count,
        "grounding_fallback_samples": grounding_fallback_count,
        "mean_keypoint_error_before_px": mean(keypoint_before),
        "mean_keypoint_error_after_px": mean(keypoint_after),
        "gmp_gb": None,
        "gmp_status": "not recorded by scripts/run_inference_20.py",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    results = {"experiment": args.experiment, "metrics": summary, "per_sample": per_sample}
    (args.output_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "results.csv", [{key: value for key, value in summary.items() if not isinstance(value, (list, dict))}])
    write_csv(args.output_dir / "per_sample.csv", per_sample)
    mask_payload = {
        "ga_source": "sam2_self_consistency",
        "paper_grade": False,
        "correct": proxy_passes,
        "sample_count": len(SAMPLE_IDS),
        "proxy_ga": proxy_passes / len(SAMPLE_IDS),
        "per_sample": {row["sample_id"]: {"pass": row["proxy_ga_pass"], "npy_png_iou": row["mask_npy_png_iou"]} for row in per_sample},
    }
    (args.output_dir / "mask_sanity.json").write_text(
        json.dumps(mask_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.config and args.config.is_file():
        shutil.copy2(args.config, args.output_dir / "config.yaml")
    elif not (args.output_dir / "config.yaml").exists():
        (args.output_dir / "config.yaml").write_text("{}\n", encoding="utf-8")
    manifest = {
        "experiment": args.experiment,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "requirements_frozen_sha256": file_sha256(ROOT / "requirements_frozen.txt"),
        "logs_root": str(args.logs_root),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    run_log = args.output_dir / "run.log"
    if not run_log.exists():
        run_log.write_text(
            "Pipeline stdout was not captured for this run. Traceable execution data is in "
            f"{args.logs_root}/inference_20_summary.json and per-stage summary.json files.\n",
            encoding="utf-8",
        )

    md = [
        f"# {args.experiment} Summary",
        "",
        f"- Success: {len(successes)}/20",
        f"- Strict IFA: {summary['strict_correct']}/20 = {summary['strict_ifa']:.3f}" if summary["strict_ifa"] is not None else "- Strict IFA: unavailable",
        f"- Normalized IFA: {summary['normalized_correct']}/20 = {summary['normalized_ifa']:.3f}" if summary["normalized_ifa"] is not None else "- Normalized IFA: unavailable",
        f"- Proxy GA: {proxy_passes}/20 = {summary['proxy_ga']:.3f} (`sam2_self_consistency`, not paper-grade)",
        f"- Mean inference time: {summary['mean_inference_time_seconds']:.3f} s/sample" if summary["mean_inference_time_seconds"] is not None else "- Mean inference time: unavailable",
        f"- Grounding modes: dual VLM={dual_count}, single VLM={single_count}, local={local_count}, failed={grounding_failed_count}, local quality fallback={grounding_fallback_count}",
        "- GMP: not recorded; no value is inferred after the run.",
        "",
        "## Failure Distribution",
        "",
        "| type | count |",
        "|---|---:|",
    ]
    counts = Counter(row["failure_type"] for row in per_sample)
    for label in ["OK", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "missing"]:
        if counts.get(label):
            md.append(f"| {label} | {counts[label]} |")
    md.extend(
        [
            "",
            "## Sample Status",
            "",
            f"- Success: {', '.join(successes) if successes else 'none'}",
            f"- Failed: {', '.join(failed) if failed else 'none'}",
            "",
            "## Caveats",
            "",
            "- Proxy GA checks SAM2 mask artifact self-consistency; it is not paper-grade GA.",
            "- This run has only 20 samples; v2 expansion is required.",
            "- Missing stage artifacts are counted as failures, not imputed.",
            "- GMP was not recorded by the pipeline.",
        ]
    )
    (args.output_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
