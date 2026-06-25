from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.eval.runner import run_experiment


DEFAULT_SAMPLE_IDS = ["sample_01", "sample_03", "sample_06", "sample_10", "sample_15"]
STAGES = [
    "load",
    "grounding",
    "segmentation",
    "geometry",
    "hand",
    "parse",
    "keyframes",
    "interpolate",
    "validate",
    "render",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G1 smoke test for shared metrics.")
    parser.add_argument("--sample-root", type=Path, default=ROOT / "test_samples")
    parser.add_argument("--results-root", type=Path, default=ROOT / "test_samples")
    parser.add_argument("--gt-labels", type=Path, default=ROOT / "experiments/eval/gt_labels.json")
    parser.add_argument(
        "--predicted-labels",
        type=Path,
        default=ROOT / "experiments/eval/predicted_labels.json",
    )
    parser.add_argument(
        "--manual-bboxes",
        type=Path,
        default=ROOT / "experiments/eval/gt_bboxes_manual.json",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/eval/sanity_config.yaml")
    parser.add_argument("--samples", nargs="+", default=DEFAULT_SAMPLE_IDS)
    return parser.parse_args()


def load_gt(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if len(payload) != 20:
        raise AssertionError(f"gt_labels.json must contain 20 entries, got {len(payload)}")
    required = {"instruction", "gt_target_label", "gt_target_bbox", "scene_type"}
    for sample_id, item in payload.items():
        missing = sorted(required - set(item))
        if missing:
            raise AssertionError(f"{sample_id} missing fields: {missing}")
        if item.get("requires_human_confirmation"):
            raise AssertionError(f"{sample_id} is still marked as unconfirmed")
    return payload


def load_predicted_labels(path: Path, required_sample_ids: list[str]) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = [
        sample_id for sample_id in required_sample_ids
        if not payload.get(sample_id, {}).get("predicted_label")
    ]
    if missing:
        raise AssertionError(f"missing predicted labels for samples: {missing}")
    return payload


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_mask(path_value: str | None) -> Any:
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_file():
        return None
    if path.suffix == ".npy":
        import numpy as np
        return np.load(path)
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return image > 0 if image is not None else None


def cached_pipeline(sample: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    sample_id = sample["sample_id"]
    results_root = Path(sample["results_root"])
    sample_dir = results_root / sample_id
    grounding = load_json(sample_dir / "grounding_diagnostics.json")
    quality_path = sample_dir / "quality_upgraded.json"
    quality = load_json(quality_path) if quality_path.is_file() else {}
    pipeline_metrics_path = sample_dir / "pipeline_metrics.json"
    pipeline_metrics = (
        load_json(pipeline_metrics_path) if pipeline_metrics_path.is_file() else {}
    )

    final_bbox = grounding.get("final_bbox") or quality.get("bbox")
    if not final_bbox:
        raise ValueError(f"{sample_id} has no final bbox in cached outputs")
    gt_info = sample["gt_labels"][sample_id]
    proxy_mask = load_mask(gt_info.get("proxy_target_mask_path"))
    gt_mask = load_mask(gt_info.get("gt_target_mask_path"))
    mask_for_metric = gt_mask if gt_mask is not None else proxy_mask
    predicted_label = (
        sample["predicted_labels"][sample_id]["predicted_label"]
    )
    timings = pipeline_metrics.get("stage_times") or quality.get("stage_times") or {
        stage: 0.0 for stage in STAGES
    }
    stage_outputs = {
        "load": {"success": True},
        "grounding": {"success": bool(final_bbox)},
        "segmentation": {"success": True},
        "geometry": {"success": True},
        "hand": {"success": True},
        "parse": {"success": True},
        "keyframes": {"success": True},
        "interpolate": {"success": True},
        "validate": {"success": True},
        "render": {"success": True},
    }
    return {
        "predicted_target_label": predicted_label,
        "predicted_label_source_file": sample["predicted_labels"][sample_id]["source_file"],
        "predicted_label_source_field": sample["predicted_labels"][sample_id]["source_field"],
        "predicted_bbox": final_bbox,
        "predicted_mask": proxy_mask,
        "gt_mask": mask_for_metric,
        "grounding_accuracy_source": (
            "manual_mask"
            if gt_mask is not None else
            "sam2_self_mask_proxy" if proxy_mask is not None else
            "bbox"
        ),
        "skip_grounding_accuracy": (
            proxy_mask is None
            and sample["gt_labels"][sample_id].get("bbox_source")
            == "predicted_placeholder"
        ),
        "stage_outputs": stage_outputs,
    }, timings


def write_summary(result: Any, output_dir: Path) -> str:
    lines = [
        "# G1 Sanity Check Summary",
        "",
        f"- Samples: {result.sample_count}",
        f"- IFA: {result.metrics['instruction_following_accuracy']:.3f}",
        f"- GA: {result.metrics['grounding_accuracy']}",
        "- GA note: GA computed against SAM2 self-mask proxy; not paper-grade until manual masks available.",
        f"- GMP: {result.metrics['gpu_memory_peak_gb']:.6f} GB",
        "",
        "| sample_id | predicted label | GT label | IFA | GA | GA source | PSSR stages | IT stages | GMP GB |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for row in result.per_sample:
        if row["status"] != "success":
            raise AssertionError(f"{row['sample_id']} failed: {row.get('error')}")
        if row["ifa"] is None:
            raise AssertionError(f"{row['sample_id']} produced missing IFA")
        if row["ga"] is None:
            raise AssertionError(f"{row['sample_id']} produced missing GA state")
        if not row["pssr"]:
            raise AssertionError(f"{row['sample_id']} produced empty PSSR")
        if not row["it"]:
            raise AssertionError(f"{row['sample_id']} produced empty IT")
        if row["gmp_gb"] is None:
            raise AssertionError(f"{row['sample_id']} produced missing GMP")
        lines.append(
            f"| {row['sample_id']} | {row['predicted_target_label']} | "
            f"{row['gt_target_label']} | {row['ifa']} | {row['ga']} | "
            f"{row['grounding_accuracy_source']} | "
            f"{len(row['pssr'])} | {len(row['it'])} | {row['gmp_gb']:.6f} |"
        )
    text = "\n".join(lines) + "\n"
    (output_dir / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    args = parse_args()
    gt_labels = load_gt(args.gt_labels)
    predicted_labels = load_predicted_labels(args.predicted_labels, args.samples)
    if args.manual_bboxes.is_file():
        manual_bboxes = load_json(args.manual_bboxes)
        for sample_id, item in gt_labels.items():
            manual = manual_bboxes.get(sample_id)
            if manual and manual.get("bbox"):
                item["gt_target_bbox"] = manual["bbox"]
                item["bbox_source"] = "manual"
    samples = [
        {
            "sample_id": sample_id,
            "results_root": str(args.results_root),
            "gt_labels": gt_labels,
            "predicted_labels": predicted_labels,
        }
        for sample_id in args.samples
    ]
    args.config.parent.mkdir(parents=True, exist_ok=True)
    if not args.config.exists():
        args.config.write_text(
            "experiment_name: sanity_check\n"
            "source: cached_outputs\n"
            "sample_count: 5\n",
            encoding="utf-8",
        )
    result = run_experiment(
        experiment_name="sanity_check",
        config_path=str(args.config),
        pipeline_fn=cached_pipeline,
        sample_set=samples,
        gt_labels=gt_labels,
    )
    summary = write_summary(result, Path(result.output_dir))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
