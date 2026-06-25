from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .data_io import FILE_PATTERNS, SUPPORTED_RESOLUTIONS


def make_fake_sample(sample_dir: Path, width: int, height: int) -> None:
    if (width, height) not in SUPPORTED_RESOLUTIONS:
        raise ValueError(f"unsupported fake sample resolution: {width}x{height}")
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    depth = rng.integers(500, 2501, size=(height, width), dtype=np.uint16)
    depth[0, 0] = 0

    if not cv2.imwrite(str(sample_dir / FILE_PATTERNS["rgb"]), rgb):
        raise OSError("failed to write fake RGB image")
    if not cv2.imwrite(str(sample_dir / FILE_PATTERNS["depth"]), depth):
        raise OSError("failed to write fake depth image")

    intrinsics = {
        "fx": float(width),
        "fy": float(width),
        "cx": width / 2.0,
        "cy": height / 2.0,
    }
    (sample_dir / FILE_PATTERNS["intrinsics"]).write_text(
        json.dumps(intrinsics, indent=2) + "\n", encoding="utf-8"
    )
    (sample_dir / FILE_PATTERNS["instruction"]).write_text(
        "拿起魔方并逆时针旋转90度放下\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an M0 synthetic input sample.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    make_fake_sample(args.output_dir, args.width, args.height)
    print(f"created fake sample: {args.output_dir} ({args.width}x{args.height})")


if __name__ == "__main__":
    main()
