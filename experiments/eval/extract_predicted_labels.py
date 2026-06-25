from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TARGET_RE = re.compile(r"^target:\s*(?P<label>.+?)\s*$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract cached VLM predicted target labels for G1.5."
    )
    parser.add_argument("--sample-root", type=Path, default=ROOT / "test_samples")
    parser.add_argument(
        "--backup-root",
        type=Path,
        default=ROOT / "backups/before_3d_rerun_20260614_154944",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments/eval/predicted_labels.json",
    )
    parser.add_argument(
        "--logs-root",
        type=Path,
        default=ROOT / "logs",
        help="Optional StageContext logs root used as a higher-priority source.",
    )
    return parser.parse_args()


def sample_ids(sample_root: Path, backup_root: Path) -> list[str]:
    ids = {path.name for path in sample_root.glob("sample_*") if path.is_dir()}
    ids.update(path.name for path in backup_root.glob("sample_*") if path.is_dir())
    return sorted(ids)


def read_label_from_m1(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = TARGET_RE.match(line.strip())
        if match:
            label = match.group("label").strip()
            return label or None
    return None


def latest_stage_grounding(logs_root: Path, sample_id: str) -> Path | None:
    direct = logs_root / sample_id / "stage_02_grounding" / "summary.json"
    candidates = [direct] if direct.is_file() else []
    candidates.extend(logs_root.glob(f"*/**/{sample_id}/stage_02_grounding/summary.json"))
    candidates = sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def read_label_from_stage(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get("outputs", {}).get("vlm_raw_target_label")
    return str(value).strip() if value else None


def candidate_files(sample_root: Path, backup_root: Path, logs_root: Path, sample_id: str) -> list[Path]:
    stage = latest_stage_grounding(logs_root, sample_id)
    return [
        *( [stage] if stage is not None else [] ),
        sample_root / sample_id / "m1_diagnostics_api.txt",
        backup_root / sample_id / "m1_diagnostics_api.txt",
        sample_root / sample_id / "grounding_diagnostics.json",
        backup_root / sample_id / "grounding_diagnostics.json",
        backup_root / "m1_voting_summary.md",
    ]


def extract_one(sample_root: Path, backup_root: Path, logs_root: Path, sample_id: str) -> dict[str, Any]:
    candidates = candidate_files(sample_root, backup_root, logs_root, sample_id)
    checked = [str(path) for path in candidates]
    stage_path = latest_stage_grounding(logs_root, sample_id)
    label = read_label_from_stage(stage_path)
    if label is not None:
        return {
            "sample_id": sample_id,
            "predicted_label": label,
            "source_file": str(stage_path),
            "source_field": "outputs.vlm_raw_target_label",
            "checked_files": checked,
        }
    for path in candidates:
        if path.name == "m1_diagnostics_api.txt":
            label = read_label_from_m1(path)
            if label is not None:
                return {
                    "sample_id": sample_id,
                    "predicted_label": label,
                    "source_file": str(path),
                    "source_field": "target",
                    "checked_files": checked,
                }
    return {
        "sample_id": sample_id,
        "predicted_label": None,
        "source_file": None,
        "source_field": None,
        "checked_files": checked,
        "error": "No cached target label found in checked files.",
    }


def main() -> int:
    args = parse_args()
    records = {
        sample_id: extract_one(args.sample_root, args.backup_root, args.logs_root, sample_id)
        for sample_id in sample_ids(args.sample_root, args.backup_root)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    found = sum(1 for item in records.values() if item.get("predicted_label"))
    print(f"wrote {args.output}: found {found}/{len(records)} predicted labels")
    missing = [sample_id for sample_id, item in records.items() if not item.get("predicted_label")]
    if missing:
        print(f"missing: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
