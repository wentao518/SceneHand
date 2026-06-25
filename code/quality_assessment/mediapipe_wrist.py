from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models/mediapipe/hand_landmarker.task"


class MediaPipeHandDetector:
    """Lazy-loaded MediaPipe Tasks hand detector for static RGB images."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(
            model_path or os.getenv("MEDIAPIPE_HAND_MODEL", DEFAULT_MODEL_PATH)
        )
        self.detector = None
        self.load_seconds: float | None = None

    def _load(self) -> None:
        if self.detector is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"MediaPipe hand model not found: {self.model_path}")
        import mediapipe as mp

        started = time.perf_counter()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.1,
            min_hand_presence_confidence=0.1,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.load_seconds = time.perf_counter() - started
        print(f"MediaPipeHandDetector loaded in {self.load_seconds:.2f}s")

    def detect(self, rgb: np.ndarray) -> dict[str, object]:
        self._load()
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb, dtype=np.uint8))
        result = self.detector.detect(image)
        if not result.hand_landmarks:
            return {"detected": False, "wrist_2d": None, "handedness": None, "landmarks_2d": None}
        height, width = rgb.shape[:2]
        best_index = max(
            range(len(result.hand_landmarks)),
            key=lambda index: result.handedness[index][0].score if result.handedness else 0.0,
        )
        landmarks = result.hand_landmarks[best_index]
        points = np.asarray([[point.x * width, point.y * height] for point in landmarks], dtype=np.float32)
        handedness = None
        if result.handedness:
            handedness = result.handedness[best_index][0].category_name.lower()
        return {
            "detected": True,
            "wrist_2d": points[0].tolist(),
            "handedness": handedness,
            "landmarks_2d": points,
        }

    def close(self) -> None:
        if self.detector is not None:
            self.detector.close()
            self.detector = None
