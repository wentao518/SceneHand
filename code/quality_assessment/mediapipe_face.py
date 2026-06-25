from __future__ import annotations

import os
from pathlib import Path

import numpy as np


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models/mediapipe/blaze_face_short_range.tflite"
)


class MediaPipeFaceDetector:
    """Lazy-loaded MediaPipe Tasks short-range face detector."""

    def __init__(
        self,
        min_detection_confidence: float = 0.3,
        model_path: Path | str | None = None,
    ) -> None:
        self._confidence = min_detection_confidence
        self.model_path = Path(
            model_path or os.getenv("MEDIAPIPE_FACE_MODEL", DEFAULT_MODEL_PATH)
        )
        self.detector = None

    def _load(self) -> None:
        if self.detector is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe face model not found: {self.model_path}"
            )
        import mediapipe as mp

        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=self._confidence,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect(self, rgb: np.ndarray) -> list[dict[str, object]]:
        self._load()
        import mediapipe as mp

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.asarray(rgb, dtype=np.uint8),
        )
        result = self.detector.detect(image)
        height, width = rgb.shape[:2]
        faces: list[dict[str, object]] = []
        for detection in result.detections:
            bbox = detection.bounding_box
            x0 = max(0, int(bbox.origin_x))
            y0 = max(0, int(bbox.origin_y))
            x1 = min(width, int(bbox.origin_x + bbox.width))
            y1 = min(height, int(bbox.origin_y + bbox.height))
            faces.append({
                "bbox": [x0, y0, x1, y1],
                "confidence": float(detection.categories[0].score),
            })
        return faces

    def close(self) -> None:
        if self.detector is not None:
            self.detector.close()
            self.detector = None
