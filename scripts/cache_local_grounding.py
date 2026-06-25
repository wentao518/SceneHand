#!/usr/bin/env python3
"""Cache GroundingDINO boxes with one persistent model load."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from code.common.data_io import discover_sample_dirs, load_sample
from code.object_hand_estimation.grounding import (
    GROUNDING_DINO_MODEL,
    NORMALIZED_BBOX_MAX,
    _fallback_target_query,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", nargs="*")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample_dirs = discover_sample_dirs(args.input_dir)
    if args.samples:
        requested = set(args.samples)
        sample_dirs = [path for path in sample_dirs if path.name in requested]
    processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GROUNDING_DINO_MODEL
    ).to(args.device)
    model.eval()
    succeeded = 0
    for index, sample_dir in enumerate(sample_dirs, 1):
        sample = load_sample(sample_dir)
        output_dir = args.output_dir / sample.sample_id
        output_dir.mkdir(parents=True, exist_ok=True)
        diagnostics_path = output_dir / "grounding_diagnostics.json"
        if args.skip_existing and diagnostics_path.is_file():
            succeeded += 1
            continue
        target = _fallback_target_query(sample.instruction)
        image = Image.fromarray(sample.rgb)
        inputs = processor(
            images=image,
            text=target.lower().rstrip(".") + ".",
            return_tensors="pt",
        ).to(args.device)
        try:
            with torch.inference_mode():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=args.box_threshold,
                text_threshold=args.text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
            boxes = result["boxes"].detach().cpu().numpy()
            scores = result["scores"].detach().cpu().numpy()
            if len(boxes) == 0:
                raise RuntimeError(f"no local grounding for {target!r}")
            best = int(np.argmax(scores))
            height, width = sample.rgb.shape[:2]
            bbox = boxes[best].astype(float).tolist()
            normalized = (
                boxes[best]
                * np.asarray(
                    [
                        NORMALIZED_BBOX_MAX / width,
                        NORMALIZED_BBOX_MAX / height,
                        NORMALIZED_BBOX_MAX / width,
                        NORMALIZED_BBOX_MAX / height,
                    ]
                )
            ).tolist()
            diagnostics = {
                "sample_id": sample.sample_id,
                "instruction": sample.instruction,
                "payloads": {
                    "plus": {
                        "target": target,
                        "bbox": normalized,
                        "score": float(scores[best]),
                        "_backend": "local",
                    },
                    "max": None,
                },
                "targets": {"plus": target},
                "bbox_plus": bbox,
                "bbox_max": None,
                "iou": None,
                "agreement": None,
                "single_model": True,
                "final_bbox": bbox,
                "final_source": GROUNDING_DINO_MODEL,
            }
            diagnostics_path.write_text(
                json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
            )
            canvas = cv2.cvtColor(sample.rgb, cv2.COLOR_RGB2BGR)
            x0, y0, x1, y1 = (int(round(value)) for value in bbox)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.imwrite(str(output_dir / "bbox_local.png"), canvas)
            succeeded += 1
            print(
                f"[{index:03d}/{len(sample_dirs):03d}] {sample.sample_id}: "
                f"{target} score={scores[best]:.3f}"
            )
        except Exception as exc:
            diagnostics_path.write_text(
                json.dumps(
                    {
                        "sample_id": sample.sample_id,
                        "instruction": sample.instruction,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"[{index:03d}] {sample.sample_id}: FAILED {exc}")
        finally:
            del inputs
            if "outputs" in locals():
                del outputs
    print(f"cached local grounding: {succeeded}/{len(sample_dirs)}")
    return 0 if succeeded == len(sample_dirs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
