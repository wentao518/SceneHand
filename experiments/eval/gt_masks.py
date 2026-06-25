from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach mask paths to gt_labels.json.")
    parser.add_argument("--gt-labels", type=Path, default=Path("experiments/eval/gt_labels.json"))
    parser.add_argument("--logs-root", type=Path, default=Path("logs/2026-06-19/g2_stage_replay"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    labels = json.loads(args.gt_labels.read_text(encoding="utf-8"))
    attached = 0
    for sample_id, item in labels.items():
        item.setdefault("gt_target_mask_path", "")
        stage_summary = args.logs_root / sample_id / "stage_03_segmentation" / "summary.json"
        mask_path = args.logs_root / sample_id / "stage_03_segmentation" / "mask.npy"
        if stage_summary.is_file() and mask_path.is_file():
            item["proxy_target_mask_path"] = str(mask_path)
            item["proxy_mask_source"] = "stage_03_segmentation_cached_mask_proxy"
            attached += 1
        else:
            item.setdefault("proxy_target_mask_path", "")
            item.setdefault("proxy_mask_source", "")
    args.gt_labels.write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"attached proxy masks: {attached}/{len(labels)}")
    print(args.gt_labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

