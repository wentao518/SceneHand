from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def norm(value: Any) -> str:
    return str(value or "").strip().casefold()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G3.5 normalized cached-label IFA analysis.")
    parser.add_argument("--gt-labels", type=Path, default=ROOT / "experiments/eval/gt_labels.json")
    parser.add_argument(
        "--predicted-labels",
        type=Path,
        default=ROOT / "experiments/eval/predicted_labels.json",
    )
    parser.add_argument(
        "--equivalence",
        type=Path,
        default=ROOT / "experiments/eval/label_equivalence.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/evidence/g3_5_normalized_ifa")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sample_id",
        "instruction",
        "gt_label",
        "predicted_label",
        "strict_match",
        "normalized_match",
        "equivalence_type",
        "rationale",
        "predicted_label_source_file",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    gt = json.loads(args.gt_labels.read_text(encoding="utf-8"))
    predicted = json.loads(args.predicted_labels.read_text(encoding="utf-8"))
    equivalence = json.loads(args.equivalence.read_text(encoding="utf-8"))
    sample_rules = equivalence["samples"]

    rows: list[dict[str, Any]] = []
    for sample_id in sorted(gt):
        gt_item = gt[sample_id]
        pred_item = predicted.get(sample_id, {})
        pred_label = pred_item.get("predicted_label")
        rule = sample_rules[sample_id]
        accepted = {norm(label) for label in rule["accepted_predicted_labels"]}
        strict_match = norm(pred_label) == norm(gt_item.get("gt_target_label"))
        normalized_match = bool(norm(pred_label)) and norm(pred_label) in accepted
        rows.append(
            {
                "sample_id": sample_id,
                "instruction": gt_item.get("instruction", ""),
                "gt_label": gt_item.get("gt_target_label"),
                "predicted_label": pred_label,
                "strict_match": strict_match,
                "normalized_match": normalized_match,
                "equivalence_type": rule["equivalence_type"],
                "rationale": rule["rationale"],
                "predicted_label_source_file": pred_item.get("source_file"),
            }
        )

    strict_correct = sum(1 for row in rows if row["strict_match"])
    normalized_correct = sum(1 for row in rows if row["normalized_match"])
    recovered_rows = [row for row in rows if row["predicted_label"]]
    recovered_normalized = sum(1 for row in recovered_rows if row["normalized_match"])
    missing = [row["sample_id"] for row in rows if not row["predicted_label"]]
    summary = {
        "protocol": equivalence["protocol"],
        "sample_count": len(rows),
        "recovered_predicted_label_count": len(recovered_rows),
        "missing_predicted_label_count": len(missing),
        "missing_predicted_label_samples": missing,
        "strict_correct": strict_correct,
        "strict_ifa_all_samples": strict_correct / len(rows),
        "normalized_correct": normalized_correct,
        "normalized_ifa_all_samples_missing_as_incorrect": normalized_correct / len(rows),
        "normalized_ifa_recovered_labels_only": recovered_normalized / len(recovered_rows)
        if recovered_rows
        else 0.0,
        "note": "Normalized IFA is a cached-label analysis, not a newly run experiment.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "per_sample.csv", rows)

    md = [
        "# G3.5 Normalized IFA Analysis",
        "",
        "Source: cached recovered predicted labels only. The main pipeline and canonical strict IFA metric were not modified.",
        "",
        f"- Samples: {summary['sample_count']}",
        f"- Recovered predicted labels: {summary['recovered_predicted_label_count']}/20",
        f"- Missing predicted labels: {', '.join(missing) if missing else 'none'}",
        f"- Strict IFA: {strict_correct}/20 = {summary['strict_ifa_all_samples']:.3f}",
        f"- Normalized IFA, missing counted incorrect: {normalized_correct}/20 = {summary['normalized_ifa_all_samples_missing_as_incorrect']:.3f}",
        f"- Normalized IFA on recovered labels only: {recovered_normalized}/{len(recovered_rows)} = {summary['normalized_ifa_recovered_labels_only']:.3f}",
        "",
        "| sample | GT | predicted | strict | normalized | equivalence |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        md.append(
            f"| {row['sample_id']} | {row['gt_label']} | {row['predicted_label'] or 'MISSING'} | "
            f"{row['strict_match']} | {row['normalized_match']} | {row['equivalence_type']} |"
        )
    md.extend(
        [
            "",
            "Interpretation: normalized IFA removes semantic granularity false negatives such as brand modifiers, visual attributes, and manipulated affordance parts. It does not fill the unrecovered `sample_02` label.",
        ]
    )
    (args.output_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
