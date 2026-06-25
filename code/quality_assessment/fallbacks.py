from __future__ import annotations

import time

import cv2
import numpy as np
from PIL import Image

from code.common.contracts import BoundingBox, CameraIntrinsics
from code.object_hand_estimation.segmentation import SegmentationContext
from code.quality_assessment.color_prior import color_match_score


class FallbackFailure(RuntimeError):
    pass


def _mask_bbox(mask: np.ndarray) -> BoundingBox:
    y, x = np.nonzero(mask)
    return BoundingBox(float(x.min()), float(y.min()), float(x.max()), float(y.max()))


def _crop(rgb: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    height, width = rgb.shape[:2]
    x0 = max(0, int(np.floor(bbox.x_min)))
    y0 = max(0, int(np.floor(bbox.y_min)))
    x1 = min(width, int(np.ceil(bbox.x_max)) + 1)
    y1 = min(height, int(np.ceil(bbox.y_max)) + 1)
    return rgb[y0:y1, x0:x1]


def fallback_grounding_via_sam2_clip(
    rgb: np.ndarray,
    instruction: str,
    original_bbox: BoundingBox,
    segmentation_context: SegmentationContext,
    clip_scorer: object,
    color_hint: str | None,
) -> tuple[BoundingBox, dict[str, object]]:
    import torch

    if segmentation_context.model is None or segmentation_context.processor is None:
        raise FallbackFailure("SegmentationContext is not active")
    started = time.perf_counter()
    height, width = rgb.shape[:2]
    xs = np.linspace(width * 0.04, width * 0.96, 16)
    ys = np.linspace(height * 0.04, height * 0.96, 16)
    points = [[float(x), float(y)] for y in ys for x in xs]
    candidates: list[tuple[float, np.ndarray]] = []
    processor = segmentation_context.processor
    model = segmentation_context.model
    device = segmentation_context.device
    image = Image.fromarray(rgb)
    for start in range(0, len(points), 32):
        if time.perf_counter() - started > 30.0:
            break
        chunk = points[start:start + 32]
        inputs = processor(
            images=image,
            input_points=[[[point] for point in chunk]],
            input_labels=[[[1] for _ in chunk]],
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        masks = processor.post_process_masks(
            outputs.pred_masks.detach().cpu(), inputs["original_sizes"]
        )[0]
        scores = outputs.iou_scores.detach().cpu()[0]
        for object_index in range(masks.shape[0]):
            best = int(torch.argmax(scores[object_index]).item())
            candidates.append((float(scores[object_index, best]), masks[object_index, best].numpy().astype(bool)))
        del outputs, inputs
    if not candidates:
        raise FallbackFailure("SAM2 point-grid fallback returned no masks")

    ranked: list[tuple[float, BoundingBox, np.ndarray]] = []
    image_area = height * width
    for sam_score, mask in sorted(candidates, key=lambda item: item[0], reverse=True):
        area_ratio = float(np.mean(mask))
        if not 0.001 <= area_ratio <= 0.30:
            continue
        bbox = _mask_bbox(mask)
        if any(
            np.sum(mask & old_mask) / max(1, np.sum(mask | old_mask)) > 0.90
            for _, _, old_mask in ranked
        ):
            continue
        ranked.append((sam_score, bbox, mask))
        if len(ranked) >= 100:
            break
    if not ranked:
        raise FallbackFailure("SAM2 fallback masks all failed area filtering")

    crops = [_crop(rgb, bbox) for _, bbox, _ in ranked]
    clip_scores = clip_scorer.score_multiple_candidates(crops, instruction)
    color_scores = [
        color_match_score(crop, color_hint) if color_hint else None for crop in crops
    ]
    combined = [
        0.7 * clip_score + 0.3 * color_score
        if color_score is not None else clip_score
        for clip_score, color_score in zip(clip_scores, color_scores)
    ]
    semantic_floor = max(clip_scores) - 0.025
    eligible = [index for index, score in enumerate(clip_scores) if score >= semantic_floor]
    best = max(eligible, key=lambda index: combined[index])
    bbox = ranked[best][1]
    return bbox, {
        "strategy": "sam2_16x16_point_grid_clip",
        "candidate_count": len(ranked),
        "selected_index": best,
        "selected_clip_score": clip_scores[best],
        "selected_color_score": color_scores[best],
        "selected_combined_score": combined[best],
        "selected_sam_score": ranked[best][0],
        "max_clip_score": max(clip_scores),
        "semantic_gate": semantic_floor,
        "eligible_candidate_count": len(eligible),
        "original_bbox": original_bbox.as_xyxy(),
        "selected_bbox": bbox.as_xyxy(),
        "elapsed_seconds": time.perf_counter() - started,
    }


def fallback_wrist_via_mediapipe(
    mediapipe_result: dict[str, object],
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    if not mediapipe_result.get("detected") or mediapipe_result.get("wrist_2d") is None:
        raise FallbackFailure("MediaPipe did not detect a wrist")
    x, y = np.rint(mediapipe_result["wrist_2d"]).astype(int)
    height, width = depth_m.shape
    x0, x1 = max(0, x - 2), min(width, x + 3)
    y0, y1 = max(0, y - 2), min(height, y + 3)
    values = depth_m[y0:y1, x0:x1]
    values = values[np.isfinite(values) & (values > 0)]
    if not values.size:
        raise FallbackFailure(f"no valid depth near MediaPipe wrist ({x}, {y})")
    z = float(np.median(values))
    return np.asarray([
        (x - intrinsics.cx) * z / intrinsics.fx,
        (y - intrinsics.cy) * z / intrinsics.fy,
        z,
    ], dtype=np.float32)


def fallback_wrist_via_depth_correction(
    wilor_joints_2d: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: object,
) -> np.ndarray:
    """Back-project the WiLoR 2D wrist using observed depth."""
    wrist_2d = np.asarray(wilor_joints_2d[0], dtype=np.float64)
    x_pix, y_pix = np.rint(wrist_2d).astype(int)
    height, width = depth_m.shape
    if x_pix < 0 or x_pix >= width or y_pix < 0 or y_pix >= height:
        raise FallbackFailure("wrist 2D out of frame")

    patch = depth_m[
        max(0, y_pix - 2) : min(height, y_pix + 3),
        max(0, x_pix - 2) : min(width, x_pix + 3),
    ]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0:
        raise FallbackFailure("no valid depth at wrist 2D")

    depth = float(np.median(valid))
    x_world = (wrist_2d[0] - intrinsics.cx) * depth / intrinsics.fx
    y_world = (wrist_2d[1] - intrinsics.cy) * depth / intrinsics.fy
    return np.asarray([x_world, y_world, depth], dtype=np.float32)


def fallback_wrist_via_skin_excluding_face(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: object,
    face_bboxes: list[list[int]],
    min_area: int = 500,
    min_aspect_ratio: float = 1.1,
) -> tuple[np.ndarray, dict[str, object]]:
    """Back-project the best hand-like skin blob after erasing faces."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(
        ycrcb,
        np.asarray((0, 133, 77), dtype=np.uint8),
        np.asarray((255, 173, 127), dtype=np.uint8),
    )
    height, width = depth_m.shape
    for face_bbox in face_bboxes:
        x0, y0, x1, y1 = (int(value) for value in face_bbox)
        x0, x1 = np.clip((x0, x1), 0, width)
        y0, y1 = np.clip((y0, y1), 0, height)
        mask[y0:y1, x0:x1] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if count <= 1:
        raise FallbackFailure("no skin region remaining after face exclusion")

    best_label = -1
    best_score = -1.0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        component_width = max(1, int(stats[label, cv2.CC_STAT_WIDTH]))
        component_height = max(1, int(stats[label, cv2.CC_STAT_HEIGHT]))
        aspect = max(component_width, component_height) / min(
            component_width, component_height
        )
        if aspect < min_aspect_ratio:
            continue
        score = area * aspect
        if score > best_score:
            best_score = score
            best_label = label
    if best_label < 0:
        raise FallbackFailure("no skin region passes area/aspect filter")

    cx, cy = centroids[best_label]
    x_pix, y_pix = int(round(cx)), int(round(cy))
    patch = depth_m[
        max(0, y_pix - 5) : min(height, y_pix + 6),
        max(0, x_pix - 5) : min(width, x_pix + 6),
    ]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0:
        raise FallbackFailure("no valid depth at skin centroid")
    depth = float(np.median(valid))

    x_world = (cx - intrinsics.cx) * depth / intrinsics.fx
    y_world = (cy - intrinsics.cy) * depth / intrinsics.fy
    component_width = int(stats[best_label, cv2.CC_STAT_WIDTH])
    component_height = int(stats[best_label, cv2.CC_STAT_HEIGHT])
    wrist_3d = np.asarray([x_world, y_world, depth], dtype=np.float32)
    info = {
        "strategy": "skin_blob_excluding_face",
        "selected_centroid_2d": [float(cx), float(cy)],
        "selected_area_px": int(stats[best_label, cv2.CC_STAT_AREA]),
        "selected_aspect_ratio": float(
            max(component_width, component_height)
            / max(1, min(component_width, component_height))
        ),
        "face_bboxes_excluded": face_bboxes,
        "candidate_count": count - 1,
    }
    return wrist_3d, info
