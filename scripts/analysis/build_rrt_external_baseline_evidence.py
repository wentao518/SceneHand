#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/evidence/rrt_star_baseline"


def main() -> None:
    success_rows = list(csv.DictReader((OUT / "metrics.csv").open(newline="", encoding="utf-8")))
    failures = json.loads((OUT / "failure_log.json").read_text(encoding="utf-8")).get("failures", [])

    by_dataset: dict[str, Counter] = defaultdict(Counter)
    reasons: dict[str, Counter] = defaultdict(Counter)
    for row in success_rows:
        by_dataset[row["dataset"]]["success"] += 1
    for row in failures:
        dataset = row["dataset"]
        by_dataset[dataset]["failed"] += 1
        reasons[dataset][row.get("reason", "unknown")] += 1

    rows = []
    total_success = 0
    total_candidates = 0
    for dataset in sorted(by_dataset):
        success = int(by_dataset[dataset]["success"])
        failed = int(by_dataset[dataset]["failed"])
        candidates = success + failed
        total_success += success
        total_candidates += candidates
        rows.append(
            {
                "dataset": dataset,
                "success_count": success,
                "candidate_count": candidates,
                "failed_count": failed,
                "success_rate": success / candidates if candidates else None,
                "failure_reasons": dict(reasons[dataset]),
            }
        )

    evidence = {
        "baseline": "RRT* wrist planner",
        "baseline_type": "external classical motion-planning baseline",
        "scope": (
            "3D wrist-position planning on artifact-complete SceneHand-core "
            "candidate trajectories; not a full source-scene animation pipeline"
        ),
        "planner_settings": json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["planner"],
        "total_success": total_success,
        "total_candidates": total_candidates,
        "total_success_rate": total_success / total_candidates,
        "rows": rows,
    }
    (OUT / "external_baseline_summary.json").write_text(json.dumps(evidence, indent=2) + "\n")

    lines = [
        "# RRT* External Baseline Summary",
        "",
        "This is a quantitative external baseline for the wrist-planning subtask. "
        "It uses a real RRT* planner with rewiring in 3D wrist-position space. "
        "It is not a full source-scene hand-object animation system.",
        "",
        "| Dataset | Planning success | Rate | Main failure modes |",
        "|---|---:|---:|---|",
    ]
    for row in rows:
        reason_text = ", ".join(f"{k}: {v}" for k, v in sorted(row["failure_reasons"].items()))
        lines.append(
            f"| {row['dataset']} | {row['success_count']}/{row['candidate_count']} | "
            f"{row['success_rate'] * 100:.1f}% | {reason_text} |"
        )
    lines += [
        "",
        f"Overall: `{total_success}/{total_candidates}` ({total_success / total_candidates * 100:.1f}%).",
        "",
        "Interpretation: RRT* gives a real non-learning planning baseline. It performs well on "
        "workspace-valid paths but lacks grounding, hand reconstruction, grasp semantics, "
        "source-scene rendering, and the end-to-end failure taxonomy.",
    ]
    (OUT / "external_baseline_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
