from __future__ import annotations

import numpy as np

from code.common.contracts import BoundingBox, CameraIntrinsics, PlaneEstimate
from code.quality_assessment.color_prior import color_match_score, extract_color_hint
from code.quality_assessment.skin import is_skin_at_point


def _range_score(value: float, low: float, high: float, outer_low: float, outer_high: float) -> float:
    if not np.isfinite(value):
        return 0.0
    if low <= value <= high:
        return 1.0
    if value < low:
        return float(np.clip((value - outer_low) / (low - outer_low), 0.0, 1.0))
    return float(np.clip((outer_high - value) / (outer_high - high), 0.0, 1.0))


def grounding_geometric_sanity(
    bbox: BoundingBox,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    table_plane: PlaneEstimate | np.ndarray,
    object_center_3d: np.ndarray,
) -> dict[str, object]:
    del intrinsics  # Included in the verifier contract for future geometry checks.
    center = np.asarray(object_center_3d, dtype=np.float64).reshape(3)
    coefficients = np.asarray(
        table_plane.coefficients if isinstance(table_plane, PlaneEstimate) else table_plane,
        dtype=np.float64,
    ).reshape(4)
    normal_norm = float(np.linalg.norm(coefficients[:3]))
    height = (
        float(np.dot(coefficients[:3], center) + coefficients[3]) / normal_norm
        if normal_norm > 1e-8 else float("nan")
    )
    object_depth = float(center[2])
    image_area = float(depth_m.shape[0] * depth_m.shape[1])
    area_ratio = float(bbox.area / image_area) if image_area > 0 else float("nan")

    score_height = _range_score(height, 0.01, 0.50, 0.0, 1.0)
    score_depth = _range_score(object_depth, 0.20, 3.0, 0.05, 5.0)
    score_area = _range_score(area_ratio, 0.001, 0.30, 0.0, 0.60)
    reasons: list[str] = []
    if score_height < 1.0:
        reasons.append(f"object height {height:.3f}m outside [0.01, 0.50]m")
    if score_depth < 1.0:
        reasons.append(f"object depth {object_depth:.3f}m outside [0.20, 3.00]m")
    if score_area < 1.0:
        reasons.append(f"bbox area {area_ratio * 100.0:.3f}% outside [0.1, 30]%")
    return {
        "score": min(score_height, score_depth, score_area),
        "reasons": reasons,
        "object_height_above_table_m": height,
        "object_depth_m": object_depth,
        "bbox_area_ratio": area_ratio,
        "component_scores": {
            "height": score_height, "depth": score_depth, "area": score_area,
        },
    }


def hand_object_distance_sanity(
    wrist_3d: np.ndarray, object_center_3d: np.ndarray
) -> dict[str, object]:
    distance = float(np.linalg.norm(
        np.asarray(wrist_3d, dtype=np.float64).reshape(3)
        - np.asarray(object_center_3d, dtype=np.float64).reshape(3)
    ))
    score = _range_score(distance, 0.05, 1.50, 0.0, 3.0)
    reasons = [] if score == 1.0 else [
        f"hand-object distance {distance:.3f}m outside [0.05, 1.50]m"
    ]
    return {"score": score, "distance_m": distance, "reasons": reasons}


def wilor_self_consistency(
    joints_camera_3d: np.ndarray,
    joints_2d: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> dict[str, object]:
    wrist = np.asarray(joints_camera_3d, dtype=np.float64)[0]
    observed = np.asarray(joints_2d, dtype=np.float64)[0]
    if wrist[2] <= 0 or not np.isfinite(wrist).all() or not np.isfinite(observed).all():
        error = float("inf")
        score = 0.0
    else:
        projected = np.asarray([
            intrinsics.fx * wrist[0] / wrist[2] + intrinsics.cx,
            intrinsics.fy * wrist[1] / wrist[2] + intrinsics.cy,
        ])
        error = float(np.linalg.norm(projected - observed))
        score = float(np.clip((50.0 - error) / 45.0, 0.0, 1.0)) if error > 5.0 else 1.0
    reasons = [] if score == 1.0 else [f"WiLoR wrist reprojection error {error:.2f}px"]
    return {"score": score, "reprojection_error_px": error, "reasons": reasons}


def grounding_semantic_sanity(
    rgb: np.ndarray,
    bbox: BoundingBox,
    instruction: str,
    clip_scorer: object,
) -> dict[str, object]:
    height, width = rgb.shape[:2]
    x0 = max(0, int(np.floor(bbox.x_min)))
    y0 = max(0, int(np.floor(bbox.y_min)))
    x1 = min(width, int(np.ceil(bbox.x_max)) + 1)
    y1 = min(height, int(np.ceil(bbox.y_max)) + 1)
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return {
            "score": 0.0, "clip_score": 0.0, "color_score": None,
            "color_hint": extract_color_hint(instruction),
            "reasons": ["grounding bbox produced an empty crop"],
        }
    clip_score = float(clip_scorer.score(crop, instruction))
    color_hint = extract_color_hint(instruction)
    color_score = color_match_score(crop, color_hint) if color_hint else None
    score = (
        0.7 * clip_score + 0.3 * color_score
        if color_score is not None else clip_score
    )
    reasons = []
    if score < 0.45:
        reasons.append(
            f"semantic score {score:.3f} (CLIP={clip_score:.3f}, color={color_score})"
        )
    return {
        "score": float(score), "clip_score": clip_score,
        "color_score": color_score, "color_hint": color_hint,
        "reasons": reasons,
    }


def wrist_cross_detector_sanity(
    rgb: np.ndarray,
    wilor_joints_2d: np.ndarray,
    wilor_joints_camera: np.ndarray,
    mediapipe_detector: object,
) -> dict[str, object]:
    del wilor_joints_camera  # Kept in the API for future 3D cross-checks.
    wrist_2d = np.asarray(wilor_joints_2d, dtype=np.float64)[0]
    x, y = np.rint(wrist_2d).astype(int)
    skin_ratio = is_skin_at_point(rgb, x, y)
    mediapipe_result = mediapipe_detector.detect(rgb)
    reasons: list[str] = []
    if mediapipe_result.get("detected"):
        mp_wrist = np.asarray(mediapipe_result["wrist_2d"], dtype=np.float64)
        distance = float(np.linalg.norm(mp_wrist - wrist_2d))
        distance_score = (
            1.0 if distance < 30.0 else
            0.0 if distance > 100.0 else
            float((100.0 - distance) / 70.0)
        )
        # Watches and sleeves commonly cover the anatomical wrist. Keep skin as
        # a veto signal, but do not let an accessory override detector agreement.
        skin_score = max(skin_ratio, 0.5)
        score = min(distance_score, skin_score)
        if distance_score < 1.0:
            reasons.append(f"MediaPipe/WiLoR wrist distance {distance:.1f}px")
    else:
        distance = None
        distance_score = None
        skin_score = skin_ratio * 0.6
        score = skin_ratio * 0.6
        reasons.append("MediaPipe did not detect a hand; using skin-only weak signal")
    if skin_ratio < 0.45:
        reasons.append(f"skin ratio at WiLoR wrist is {skin_ratio:.3f}")
    public_result = {
        "detected": bool(mediapipe_result.get("detected")),
        "wrist_2d": mediapipe_result.get("wrist_2d"),
        "handedness": mediapipe_result.get("handedness"),
    }
    return {
        "score": float(score), "distance_px": distance,
        "distance_score": distance_score, "skin_ratio": skin_ratio,
        "skin_score": skin_score,
        "mediapipe": public_result, "reasons": reasons,
        "_mediapipe_result": mediapipe_result,
    }


def wrist_depth_consistency(
    wilor_joints_2d: np.ndarray,
    wilor_joints_camera: np.ndarray,
    depth_m: np.ndarray,
) -> dict[str, object]:
    """Verify WiLoR wrist depth against depth observed at its 2D landmark."""
    wrist_2d = np.asarray(wilor_joints_2d[0], dtype=np.float64)
    x, y = np.rint(wrist_2d).astype(int)
    height, width = depth_m.shape
    if x < 0 or x >= width or y < 0 or y >= height:
        return {
            "score": 0.0,
            "reasons": ["wrist 2D out of frame"],
            "depth_hole": False,
        }

    patch = depth_m[
        max(0, y - 2) : min(height, y + 3),
        max(0, x - 2) : min(width, x + 3),
    ]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0:
        return {
            "score": 0.5,
            "reasons": ["depth hole at wrist 2D, cannot verify"],
            "depth_hole": True,
        }

    depth_observed = float(np.median(valid))
    depth_wilor = float(wilor_joints_camera[0, 2])
    disagreement = abs(depth_wilor - depth_observed)
    if disagreement < 0.05:
        score = 1.0
    elif disagreement > 0.30:
        score = 0.0
    else:
        score = float((0.30 - disagreement) / 0.25)
    return {
        "score": score,
        "depth_wilor_m": depth_wilor,
        "depth_observed_m": depth_observed,
        "disagreement_cm": disagreement * 100.0,
        "depth_hole": False,
        "reasons": (
            [f"depth disagreement {disagreement * 100.0:.1f}cm"]
            if score < 1.0 else []
        ),
    }


def wrist_not_on_face(
    wilor_joints_2d: np.ndarray,
    rgb: np.ndarray,
    face_detector: object,
    margin_ratio: float = 0.15,
) -> dict[str, object]:
    """Verify that the WiLoR wrist does not overlap a detected face."""
    wrist_2d = np.asarray(wilor_joints_2d[0], dtype=np.float64)
    x, y = float(wrist_2d[0]), float(wrist_2d[1])
    faces = face_detector.detect(rgb)
    for face in faces:
        x0, y0, x1, y1 = face["bbox"]
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        half_w = (x1 - x0) * (0.5 + margin_ratio)
        half_h = (y1 - y0) * (0.5 + margin_ratio)
        if (
            cx - half_w <= x <= cx + half_w
            and cy - half_h <= y <= cy + half_h
        ):
            return {
                "score": 0.0,
                "wrist_2d": [x, y],
                "colliding_face_bbox": [x0, y0, x1, y1],
                "face_count": len(faces),
                "reasons": [
                    f"wrist (x={x:.0f}, y={y:.0f}) falls inside face bbox"
                ],
            }
    return {
        "score": 1.0,
        "wrist_2d": [x, y],
        "face_count": len(faces),
        "reasons": [],
    }


def overall_quality(
    grounding: dict[str, object],
    hand_obj: dict[str, object],
    wilor: dict[str, object],
) -> dict[str, object]:
    components = {
        "grounding": float(grounding["score"]),
        "hand_obj_distance": float(hand_obj["score"]),
        "wilor_self": float(wilor["score"]),
    }
    minimum = min(components.values())
    failed = [name for name, score in components.items() if abs(score - minimum) < 1e-9]
    reason_sources = {
        "grounding": grounding, "hand_obj_distance": hand_obj, "wilor_self": wilor,
    }
    details = []
    for name in failed:
        reasons = reason_sources[name].get("reasons", [])
        details.append(f"{name}: {reasons[0]}" if reasons else name)
    return {
        "overall": minimum,
        **components,
        "primary_failure": " + ".join(details) if minimum < 1.0 else "—",
    }
