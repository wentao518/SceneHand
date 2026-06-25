from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def write_video(frames: Iterable[np.ndarray], output_path: Path | str, fps: int = 30) -> tuple[str, int]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    codec = ""
    for candidate in ("avc1", "mp4v"):
        trial = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*candidate), float(fps), (1280, 720)
        )
        if trial.isOpened():
            writer, codec = trial, candidate
            if candidate != "avc1":
                print("warning: H.264 avc1 unavailable; falling back to mp4v")
            break
        trial.release()
    if writer is None:
        raise OSError(f"failed to open video writer: {output_path}")
    count = 0
    try:
        for frame in frames:
            if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
                raise ValueError(f"video frame must be 1280x720 uint8 BGR, got {frame.shape} {frame.dtype}")
            writer.write(frame)
            count += 1
    finally:
        writer.release()
    if count == 0:
        raise ValueError("cannot write an empty video")
    return codec, count
