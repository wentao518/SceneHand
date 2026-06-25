from __future__ import annotations

import gc
import os
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from code.common.contracts import BoundingBox, CameraIntrinsics, HandEstimate
from code.object_hand_estimation.geometry import deproject_pixels
from code.object_hand_estimation.mano import mano_forward


class HandEstimationError(RuntimeError):
    """Raised when WiLoR cannot produce a depth-aligned hand."""


class HandEstimationContext(AbstractContextManager):
    def __init__(self, focal_length: float, device: str | None = None) -> None:
        self.focal_length = focal_length
        self.requested_device = device
        self.pipeline: Any = None
        self.device: Any = None

    def __enter__(self) -> "HandEstimationContext":
        try:
            import torch
            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
                WiLorHandPose3dEstimationPipeline,
            )
        except ImportError as exc:
            raise HandEstimationError("WiLoR-mini and torch are required") from exc
        selected = self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected)
        self.pipeline = WiLorHandPose3dEstimationPipeline(
            device=self.device, dtype=torch.float32,
            focal_length=self.focal_length, verbose=False,
        )
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.pipeline = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _bbox_from_values(values: list[float], width: int, height: int) -> BoundingBox:
    x0, y0, x1, y1 = (float(value) for value in values)
    return BoundingBox(
        x_min=float(np.clip(x0, 0, width - 1)),
        y_min=float(np.clip(y0, 0, height - 1)),
        x_max=float(np.clip(x1, 0, width - 1)),
        y_max=float(np.clip(y1, 0, height - 1)),
    )


def _project(points: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    if np.any(points[:, 2] <= 0):
        raise HandEstimationError("MANO joints contain non-positive camera depth")
    u = intrinsics.fx * points[:, 0] / points[:, 2] + intrinsics.cx
    v = intrinsics.fy * points[:, 1] / points[:, 2] + intrinsics.cy
    return np.column_stack((u, v)).astype(np.float32)


def _hand_depth(
    depth_m: np.ndarray, joints_2d: np.ndarray, bbox: BoundingBox
) -> float:
    height, width = depth_m.shape
    points = np.rint(joints_2d).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    hull = cv2.convexHull(points)
    mask = np.zeros(depth_m.shape, dtype=np.uint8)
    if len(hull) >= 3:
        cv2.fillConvexPoly(mask, hull, 1)
        mask = cv2.dilate(mask, np.ones((9, 9), dtype=np.uint8))
    valid = (mask.astype(bool)) & np.isfinite(depth_m)
    if not valid.any():
        x0, y0, x1, y1 = (int(round(value)) for value in bbox.as_xyxy())
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width - 1, x1), min(height - 1, y1)
        valid = np.zeros(depth_m.shape, dtype=bool)
        valid[y0 : y1 + 1, x0 : x1 + 1] = True
        valid &= np.isfinite(depth_m)
    if not valid.any():
        raise HandEstimationError("hand region contains no valid depth")
    return float(np.median(depth_m[valid]))


def _sample_depth_near(depth_m: np.ndarray, pixel: np.ndarray, radius: int = 5) -> float:
    height, width = depth_m.shape
    u, v = np.rint(pixel).astype(int)
    x0, x1 = max(0, u - radius), min(width, u + radius + 1)
    y0, y1 = max(0, v - radius), min(height, v + radius + 1)
    values = depth_m[y0:y1, x0:x1]
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else float("nan")


def _align_candidate(
    detection: dict[str, Any],
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    object_center: np.ndarray,
    mano_model_path: Path,
    image_shape: tuple[int, int],
) -> tuple[float, dict[str, Any]]:
    height, width = image_shape
    bbox = _bbox_from_values(detection["hand_bbox"], width, height)
    prediction = detection["wilor_preds"]
    global_orient = np.asarray(prediction["global_orient"][0], dtype=np.float32).reshape(3)
    hand_pose = np.asarray(prediction["hand_pose"][0], dtype=np.float32).reshape(45)
    betas = np.asarray(prediction["betas"][0], dtype=np.float32).reshape(10)
    is_right = bool(round(float(detection["is_right"])))
    vertices, joints, faces = mano_forward(
        mano_model_path, global_orient, hand_pose, betas, is_right
    )

    wilor_joints_2d = np.asarray(prediction["pred_keypoints_2d"][0], dtype=np.float32)
    wrist_pixel = wilor_joints_2d[0]
    median_depth = _hand_depth(depth_m, wilor_joints_2d, bbox)
    wrist_target = deproject_pixels(
        np.asarray([wrist_pixel[0]]),
        np.asarray([wrist_pixel[1]]),
        np.asarray([median_depth]),
        intrinsics,
    )[0]
    translation = wrist_target - joints[0]
    joints_camera = joints + translation
    vertices_camera = vertices + translation
    joints_2d = _project(joints_camera, intrinsics)
    depth_at_wrist = _sample_depth_near(depth_m, joints_2d[0])
    alignment_error = abs(depth_at_wrist - joints_camera[0, 2])
    object_distance = float(np.linalg.norm(joints_camera[0] - object_center))
    confidence = float(detection["confidence"])
    selection_cost = object_distance + 0.25 * (1.0 - confidence)
    return selection_cost, {
        "bbox": bbox,
        "confidence": confidence,
        "is_right": is_right,
        "global_orient": global_orient,
        "hand_pose": hand_pose,
        "betas": betas,
        "weak_camera": np.asarray(prediction["pred_cam"][0], dtype=np.float32),
        "weak_translation": np.asarray(prediction["pred_cam_t_full"][0], dtype=np.float32),
        "translation": translation.astype(np.float32),
        "joints_camera": joints_camera.astype(np.float32),
        "vertices_camera": vertices_camera.astype(np.float32),
        "joints_2d": joints_2d,
        "wrist_depth": median_depth,
        "alignment_error": float(alignment_error),
        "object_distance": object_distance,
        "mano_faces": faces,
    }


def estimate_hand(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    object_center: np.ndarray,
    mano_model_path: Path | str | None = None,
    device: str | None = None,
    hand_confidence: float = 0.3,
    cached_pipeline: HandEstimationContext | None = None,
) -> HandEstimate:
    try:
        import torch
        from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
            WiLorHandPose3dEstimationPipeline,
        )
    except ImportError as exc:
        raise HandEstimationError("WiLoR-mini and torch are required") from exc

    model_path_value = mano_model_path or os.getenv("MANO_MODEL_PATH")
    if not model_path_value:
        raise HandEstimationError("MANO_MODEL_PATH is not configured")
    model_path = Path(model_path_value)
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    focal_length = (intrinsics.fx + intrinsics.fy) * 0.5 * 256.0 / max(rgb.shape[:2])
    started = time.perf_counter()
    pipeline: Any = cached_pipeline.pipeline if cached_pipeline is not None else None
    owns_pipeline = pipeline is None
    try:
        if cached_pipeline is not None and pipeline is None:
            raise HandEstimationError("HandEstimationContext is not active")
        if pipeline is None:
            pipeline = WiLorHandPose3dEstimationPipeline(
                device=torch.device(selected_device), dtype=torch.float32,
                focal_length=focal_length, verbose=False,
            )
        detector_result = pipeline.hand_detector(
            rgb, conf=hand_confidence, verbose=False
        )[0].boxes
        if detector_result is None or len(detector_result) == 0:
            raise HandEstimationError("WiLoR hand detector found no hands")
        bboxes = detector_result.xyxy.detach().cpu().numpy()
        confidences = detector_result.conf.detach().cpu().numpy()
        is_rights = detector_result.cls.detach().cpu().numpy()
        predictions = pipeline.predict_with_bboxes(rgb, bboxes, is_rights)
        for prediction, confidence in zip(predictions, confidences):
            prediction["confidence"] = float(confidence)

        candidates = [
            _align_candidate(
                prediction,
                depth_m,
                intrinsics,
                np.asarray(object_center, dtype=np.float32),
                model_path,
                depth_m.shape,
            )
            for prediction in predictions
        ]
        _, selected = min(candidates, key=lambda item: item[0])
        elapsed = time.perf_counter() - started
        return HandEstimate(
            hand_bbox=selected["bbox"],
            detection_confidence=selected["confidence"],
            is_right=selected["is_right"],
            global_orient=selected["global_orient"],
            hand_pose=selected["hand_pose"],
            betas=selected["betas"],
            weak_perspective_camera=selected["weak_camera"],
            weak_perspective_translation=selected["weak_translation"],
            global_translation=selected["translation"],
            joints_camera=selected["joints_camera"],
            vertices_camera=selected["vertices_camera"],
            joints_2d=selected["joints_2d"],
            wrist_depth_m=selected["wrist_depth"],
            depth_alignment_error_m=selected["alignment_error"],
            object_distance_m=selected["object_distance"],
            elapsed_seconds=elapsed,
            mano_faces=selected["mano_faces"],
        )
    finally:
        if owns_pipeline and pipeline is not None:
            del pipeline
        if owns_pipeline:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def save_hand_overlay(
    rgb: np.ndarray,
    hand: HandEstimate,
    object_bbox: BoundingBox,
    output_path: Path | str,
) -> None:
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    x0, y0, x1, y1 = (int(round(value)) for value in object_bbox.as_xyxy())
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 0, 0), 3)
    for point in hand.joints_2d:
        cv2.circle(canvas, tuple(np.rint(point).astype(int)), 4, (0, 255, 0), -1)
    cv2.circle(
        canvas,
        tuple(np.rint(hand.joints_2d[0]).astype(int)),
        8,
        (0, 0, 255),
        -1,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"failed to write hand overlay: {output_path}")
