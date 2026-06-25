from __future__ import annotations

import csv
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from experiments.eval.metrics import (
    bbox_iou,
    gpu_memory_peak,
    grounding_accuracy,
    inference_time_breakdown,
    instruction_following_accuracy,
    per_stage_success_rate,
)


@dataclass
class ExperimentResult:
    experiment_name: str
    output_dir: str
    sample_count: int
    metrics: dict[str, Any]
    per_sample: list[dict[str, Any]]


def _read_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml
        payload = yaml.safe_load(text)
    except Exception:
        payload = json.loads(text)
    return payload or {}


def _write_config_copy(config_path: Path, output_dir: Path) -> None:
    destination = output_dir / "config.yaml"
    if config_path.exists():
        shutil.copyfile(config_path, destination)
    else:
        destination.write_text("{}\n", encoding="utf-8")


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def _sample_id(sample: Any) -> str:
    if isinstance(sample, Mapping):
        return str(sample.get("sample_id") or sample.get("id"))
    return str(getattr(sample, "sample_id", getattr(sample, "id", sample)))


def _as_jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _as_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_jsonable(v) for v in value]
    return value


def _flatten(prefix: str, value: Any, row: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _flatten(f"{prefix}{key}.", child, row)
    elif isinstance(value, (list, tuple)):
        row[prefix[:-1]] = json.dumps(_as_jsonable(value), ensure_ascii=False)
    else:
        row[prefix[:-1]] = value


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_experiment(
    experiment_name: str,
    config_path: str,
    pipeline_fn: Callable[[Any], tuple[dict[str, Any], dict[str, float]]],
    sample_set: list[Any],
    gt_labels: dict[str, dict[str, Any]],
) -> ExperimentResult:
    """Run an experiment and emit the six reproducibility artifacts."""
    started = time.time()
    output_dir = Path("results") / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    config_file = Path(config_path)
    _write_config_copy(config_file, output_dir)

    logging.basicConfig(
        filename=str(output_dir / "run.log"),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("starting experiment %s", experiment_name)
    config = _read_config(output_dir / "config.yaml")

    per_sample: list[dict[str, Any]] = []
    for sample in sample_set:
        sid = _sample_id(sample)
        sample_started = time.perf_counter()
        try:
            outputs, timings = pipeline_fn(sample)
            gt = gt_labels[sid]
            timing_breakdown = inference_time_breakdown(timings)
            pssr = per_stage_success_rate(outputs.get("stage_outputs", {}))
            predicted_grounding = outputs.get("predicted_mask")
            gt_grounding = outputs.get("gt_mask")
            if predicted_grounding is None or gt_grounding is None:
                predicted_grounding = outputs.get("predicted_bbox")
                gt_grounding = gt.get("gt_target_bbox")
            skip_grounding = (
                outputs.get("skip_grounding_accuracy")
                or (
                    gt.get("bbox_source") == "predicted_placeholder"
                    and predicted_grounding is outputs.get("predicted_bbox")
                )
            )
            if skip_grounding:
                ga: bool | str = "n/a"
                grounding_iou: float | str = "n/a"
            else:
                ga = grounding_accuracy(predicted_grounding, gt_grounding)
                grounding_iou = (
                    "mask"
                    if outputs.get("predicted_mask") is not None
                    else bbox_iou(predicted_grounding, gt_grounding)
                )
            row = {
                "sample_id": sid,
                "ifa": instruction_following_accuracy(
                    outputs.get("predicted_target_label"),
                    gt.get("gt_target_label"),
                ),
                "predicted_target_label": outputs.get("predicted_target_label"),
                "gt_target_label": gt.get("gt_target_label"),
                "predicted_label_source_file": outputs.get("predicted_label_source_file"),
                "predicted_label_source_field": outputs.get("predicted_label_source_field"),
                "ga": ga,
                "grounding_iou": grounding_iou,
                "bbox_source": gt.get("bbox_source"),
                "grounding_accuracy_source": outputs.get("grounding_accuracy_source", "bbox"),
                "pssr": pssr,
                "it": timing_breakdown,
                "gmp_gb": gpu_memory_peak(),
                "status": "success",
                "elapsed_seconds": time.perf_counter() - sample_started,
            }
        except Exception as exc:
            logging.exception("sample %s failed", sid)
            row = {
                "sample_id": sid,
                "ifa": False,
                "ga": False,
                "grounding_iou": 0.0,
                "pssr": {},
                "it": {},
                "gmp_gb": gpu_memory_peak(),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": time.perf_counter() - sample_started,
            }
        per_sample.append(row)

    ifa_values = [bool(row["ifa"]) for row in per_sample]
    ga_values = [bool(row["ga"]) for row in per_sample if row["ga"] != "n/a"]
    metrics = {
        "instruction_following_accuracy": (
            sum(ifa_values) / len(ifa_values) if ifa_values else 0.0
        ),
        "grounding_accuracy": (
            sum(ga_values) / len(ga_values) if ga_values else "n/a"
        ),
        "sample_count": len(per_sample),
        "gpu_memory_peak_gb": gpu_memory_peak(),
        "elapsed_seconds": time.time() - started,
    }
    result = ExperimentResult(
        experiment_name=experiment_name,
        output_dir=str(output_dir),
        sample_count=len(per_sample),
        metrics=metrics,
        per_sample=per_sample,
    )

    (output_dir / "results.json").write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_dir / "results.csv", [metrics])
    flat_rows: list[dict[str, Any]] = []
    for row in per_sample:
        flat: dict[str, Any] = {}
        for key, value in row.items():
            _flatten(f"{key}.", value, flat)
        flat_rows.append(flat)
    _write_csv(output_dir / "per_sample.csv", flat_rows)
    manifest = {
        "experiment_name": experiment_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "config": config,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logging.info("finished experiment %s", experiment_name)
    return result
