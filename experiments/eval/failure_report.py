from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.eval.failure_classifier import classify_failure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build failure taxonomy report from stage logs.")
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/failure_taxonomy"))
    parser.add_argument("--gt-labels", type=Path, default=Path("experiments/eval/gt_labels.json"))
    return parser.parse_args()


def load_stage_outputs(sample_dir: Path) -> dict[str, dict[str, Any]]:
    outputs: dict[str, dict[str, Any]] = {}
    for stage_dir in sorted(sample_dir.glob("stage_*")):
        path = stage_dir / "summary.json"
        if path.is_file():
            outputs[stage_dir.name] = json.loads(path.read_text(encoding="utf-8"))
    return outputs


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gt = json.loads(args.gt_labels.read_text(encoding="utf-8")) if args.gt_labels.is_file() else {}
    rows = []
    for sample_dir in sorted(args.logs_root.glob("sample_*")):
        sample_id = sample_dir.name
        stages = load_stage_outputs(sample_dir)
        final_output = {}
        failure = classify_failure(stages, final_output, gt.get(sample_id))
        rows.append({"sample_id": sample_id, "failure_type": failure})

    csv_path = args.output_dir / "failure_taxonomy.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "failure_type"])
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["failure_type"] for row in rows)
    labels = ["OK", "F1", "F2", "F3", "F4", "F5", "F6", "F7"]
    values = [counts.get(label, 0) for label in labels]
    plt.figure(figsize=(8, 4))
    plt.bar(labels, values)
    plt.ylabel("count")
    plt.title("Failure taxonomy")
    plt.tight_layout()
    plt.savefig(args.output_dir / "failure_taxonomy.png", dpi=180)
    plt.close()

    examples_root = args.output_dir / "failure_examples"
    examples_root.mkdir(exist_ok=True)
    grouped: dict[str, list[str]] = {}
    for row in rows:
        grouped.setdefault(row["failure_type"], []).append(row["sample_id"])
    for failure_type, sample_ids in grouped.items():
        target = examples_root / failure_type
        target.mkdir(exist_ok=True)
        for sample_id in sample_ids[:3]:
            src = args.logs_root / sample_id
            dst = target / sample_id
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    summary = {"counts": dict(counts), "rows": rows}
    (args.output_dir / "failure_taxonomy.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# Failure Taxonomy",
        "",
        f"Logs root: `{args.logs_root}`",
        "",
        "| failure type | count |",
        "|---|---:|",
    ]
    for label, value in zip(labels, values):
        md.append(f"| {label} | {value} |")
    md.extend(["", "| sample | failure type |", "|---|---|"])
    for row in rows:
        md.append(f"| {row['sample_id']} | {row['failure_type']} |")
    (args.output_dir / "failure_taxonomy.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    print(f"CSV: {csv_path}")
    print(f"Counts: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
