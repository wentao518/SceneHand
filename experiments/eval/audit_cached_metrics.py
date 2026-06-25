from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "backups/submit_20260614_150833/results_snapshot"
STAGE_LOGS = ROOT / "logs/2026-06-19/g2_stage_replay"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G3.6 audit cached fields and reusable metrics.")
    parser.add_argument("--snapshot-root", type=Path, default=SNAPSHOT)
    parser.add_argument("--stage-logs-root", type=Path, default=STAGE_LOGS)
    parser.add_argument("--gt-labels", type=Path, default=ROOT / "experiments/eval/gt_labels.json")
    parser.add_argument(
        "--predicted-labels",
        type=Path,
        default=ROOT / "experiments/eval/predicted_labels.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/evidence/g3_6_cache_audit")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and value == value and value not in (float("inf"), float("-inf"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def stage_statuses(sample_id: str, root: Path) -> dict[str, str]:
    statuses: dict[str, str] = {}
    sample_dir = root / sample_id
    for summary_path in sorted(sample_dir.glob("stage_*/summary.json")):
        data = load_json(summary_path)
        statuses[summary_path.parent.name] = str(data.get("status", "missing"))
    return statuses


def main() -> int:
    args = parse_args()
    gt = load_json(args.gt_labels)
    predicted = load_json(args.predicted_labels)
    rows: list[dict[str, Any]] = []
    field_counter: Counter[str] = Counter()
    reusable_metrics: dict[str, Any] = {
        "sample_count": 0,
        "recovered_predicted_labels": 0,
        "strict_ifa_correct": 0,
        "stage_replay_complete_samples": 0,
        "grounding_final_bbox_samples": 0,
        "quality_upgraded_samples": 0,
        "pipeline_metrics_samples": 0,
        "pipeline_metrics_total_seconds": [],
        "pipeline_metrics_stage_times_seconds": {},
        "proxy_mask_samples": 0,
        "true_gt_mask_samples": 0,
        "manual_gt_bbox_samples": 0,
    }

    for sample_id in sorted(gt):
        sample_dir = args.snapshot_root / sample_id
        grounding = load_json(sample_dir / "grounding_diagnostics.json")
        quality = load_json(sample_dir / "quality_upgraded.json")
        pipeline_metrics = load_json(sample_dir / "pipeline_metrics.json")
        stages = stage_statuses(sample_id, args.stage_logs_root)
        pred_label = predicted.get(sample_id, {}).get("predicted_label")
        gt_item = gt[sample_id]

        for source_name, data in [
            ("grounding", grounding),
            ("quality_upgraded", quality),
            ("pipeline_metrics", pipeline_metrics),
        ]:
            for key in data:
                field_counter[f"{source_name}.{key}"] += 1

        strict = str(pred_label or "").strip().casefold() == str(gt_item.get("gt_target_label", "")).strip().casefold()
        final_bbox = grounding.get("final_bbox") or quality.get("final_bbox")
        stage_complete = len(stages) == 8 and all(status == "success" for status in stages.values())
        row = {
            "sample_id": sample_id,
            "has_predicted_label": bool(pred_label),
            "strict_ifa": strict,
            "has_grounding_final_bbox": isinstance(final_bbox, list) and len(final_bbox) == 4,
            "bbox_source_is_placeholder": gt_item.get("bbox_source") == "predicted_placeholder",
            "has_true_gt_mask": bool(gt_item.get("gt_target_mask_path")),
            "has_proxy_mask": bool(gt_item.get("proxy_target_mask_path")),
            "has_quality_upgraded": bool(quality),
            "has_pipeline_metrics": bool(pipeline_metrics),
            "stage_summary_count": len(stages),
            "stage_replay_all_success": stage_complete,
            "total_seconds": pipeline_metrics.get("total_seconds"),
            "frames": pipeline_metrics.get("written_frames") or pipeline_metrics.get("expected_frames"),
            "quality_overall": quality.get("overall"),
        }
        rows.append(row)

        reusable_metrics["sample_count"] += 1
        reusable_metrics["recovered_predicted_labels"] += int(bool(pred_label))
        reusable_metrics["strict_ifa_correct"] += int(strict)
        reusable_metrics["stage_replay_complete_samples"] += int(stage_complete)
        reusable_metrics["grounding_final_bbox_samples"] += int(row["has_grounding_final_bbox"])
        reusable_metrics["quality_upgraded_samples"] += int(bool(quality))
        reusable_metrics["pipeline_metrics_samples"] += int(bool(pipeline_metrics))
        reusable_metrics["proxy_mask_samples"] += int(bool(gt_item.get("proxy_target_mask_path")))
        reusable_metrics["true_gt_mask_samples"] += int(bool(gt_item.get("gt_target_mask_path")))
        reusable_metrics["manual_gt_bbox_samples"] += int(gt_item.get("bbox_source") == "manual")
        if finite_number(pipeline_metrics.get("total_seconds")):
            reusable_metrics["pipeline_metrics_total_seconds"].append(pipeline_metrics["total_seconds"])
        for stage, seconds in (pipeline_metrics.get("stage_times_seconds") or {}).items():
            if finite_number(seconds):
                reusable_metrics["pipeline_metrics_stage_times_seconds"].setdefault(stage, []).append(seconds)

    totals = reusable_metrics.pop("pipeline_metrics_total_seconds")
    reusable_metrics["pipeline_metrics_total_seconds_count"] = len(totals)
    reusable_metrics["pipeline_metrics_total_seconds_mean"] = sum(totals) / len(totals) if totals else None
    stage_times = reusable_metrics["pipeline_metrics_stage_times_seconds"]
    reusable_metrics["pipeline_metrics_stage_times_seconds_mean"] = {
        stage: sum(values) / len(values) for stage, values in sorted(stage_times.items()) if values
    }
    reusable_metrics["pipeline_metrics_stage_times_seconds_count"] = {
        stage: len(values) for stage, values in sorted(stage_times.items())
    }
    del reusable_metrics["pipeline_metrics_stage_times_seconds"]
    reusable_metrics["field_coverage_counts"] = dict(sorted(field_counter.items()))
    reusable_metrics["non_publishable_metrics"] = [
        "Grounding accuracy from predicted_placeholder bboxes or proxy masks.",
        "Failure taxonomy OK=20 from cached replay only.",
        "Runtime means from the small subset with pipeline_metrics.json, unless explicitly labeled cached subset.",
    ]
    reusable_metrics["publishable_after_labeling_or_rerun"] = [
        "Strict cached-label IFA with source caveat.",
        "Normalized cached-label IFA with the G3.5 equivalence table.",
        "Field coverage and missing-data audit.",
        "Stage logging infrastructure description, excluding performance claims from cached replay.",
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_sample_cache_audit.csv", rows)
    (args.output_dir / "reusable_metrics.json").write_text(
        json.dumps(reusable_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# G3.6 Cached Field Audit",
        "",
        "This audit reads cached outputs only. It does not run the main pipeline or any new experiment.",
        "",
        f"- Samples in GT label file: {reusable_metrics['sample_count']}",
        f"- Recovered predicted labels: {reusable_metrics['recovered_predicted_labels']}/20",
        f"- Strict cached-label IFA: {reusable_metrics['strict_ifa_correct']}/20",
        f"- Stage replay complete/all-success samples: {reusable_metrics['stage_replay_complete_samples']}/20",
        f"- Grounding final bbox available: {reusable_metrics['grounding_final_bbox_samples']}/20",
        f"- Proxy masks attached: {reusable_metrics['proxy_mask_samples']}/20",
        f"- True GT masks attached: {reusable_metrics['true_gt_mask_samples']}/20",
        f"- Manual GT bboxes: {reusable_metrics['manual_gt_bbox_samples']}/20",
        f"- Samples with `pipeline_metrics.json`: {reusable_metrics['pipeline_metrics_samples']}/20",
        "",
        "Reusable with caveats:",
        "- Cached strict and normalized IFA can be reported as cached-label analysis.",
        "- Field availability and missing-data counts are reusable for the paper's dataset/evaluation limitations section.",
        "- G2 stage logs are reusable as infrastructure evidence, not as a fresh main-pipeline success-rate experiment.",
        "",
        "Not paper-grade:",
        "- Proxy-mask or placeholder-bbox GA.",
        "- Failure distribution from cached replay as a task success claim.",
        "- Runtime averages from incomplete cached pipeline metrics unless labeled as a cached subset.",
    ]
    (args.output_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(reusable_metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
