#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BREAKDOWN = ROOT / "paper/evidence/instruction_type_breakdown.json"
CROSS = ROOT / "paper/evidence/cross_domain_ablation_table.json"


def main() -> int:
    breakdown = json.loads(BREAKDOWN.read_text(encoding="utf-8"))
    cross = json.loads(CROSS.read_text(encoding="utf-8"))

    expected: dict[str, int] = {}
    for row in cross["rows"]:
        expected[row["variant"]] = int(row["custom20"]["success_count"]) + int(
            row["ho3d180"]["success_count"]
        )

    observed: dict[str, int] = defaultdict(int)
    totals: dict[str, int] = defaultdict(int)
    for row in breakdown["rows"]:
        observed[row["variant"]] += int(row["success_count"])
        totals[row["variant"]] += int(row["sample_count"])

    failures: list[str] = []
    for variant, exp in expected.items():
        obs = observed.get(variant, 0)
        total = totals.get(variant, 0)
        if obs != exp:
            failures.append(f"{variant} column sum = {obs}, expected {exp}")
        if total != 200:
            failures.append(f"{variant} sample total = {total}, expected 200")

    extra = sorted(set(observed) - set(expected))
    if extra:
        failures.append(f"unexpected variants: {extra}")

    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
