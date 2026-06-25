from __future__ import annotations

import cv2
import numpy as np

from code.common.contracts import CameraIntrinsics, Trajectory


OUTPUT_SIZE = (1280, 720)


def _project(points: np.ndarray, intrinsics: CameraIntrinsics, source_size: tuple[int, int]) -> np.ndarray:
    projected, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64), np.zeros(3), np.zeros(3),
        np.asarray(intrinsics.matrix, dtype=np.float64), np.zeros(5),
    )
    projected = projected.reshape(-1, 2)
    source_width, source_height = source_size
    projected[:, 0] *= OUTPUT_SIZE[0] / source_width
    projected[:, 1] *= OUTPUT_SIZE[1] / source_height
    return projected


def _color(index: int, count: int) -> tuple[int, int, int]:
    fraction = index / max(1, count - 1)
    return (int(round(255 * (1.0 - fraction))), 0, int(round(255 * fraction)))


def _label_text(text: str, fallback: str) -> str:
    cleaned = " ".join(str(text).strip().split())
    if not cleaned:
        return fallback
    return cleaned if cleaned.isascii() else fallback


def _outlined_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
) -> None:
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
        scale, (255, 255, 255), 3, cv2.LINE_AA,
    )
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
        scale, (20, 20, 20), 1, cv2.LINE_AA,
    )


def render_trajectory_frames(
    rgb: np.ndarray,
    intrinsics: CameraIntrinsics,
    instruction: str,
    trajectory: Trajectory,
):
    source_size = (rgb.shape[1], rgb.shape[0])
    background = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), OUTPUT_SIZE, interpolation=cv2.INTER_AREA)
    wrists = _project(trajectory.hand_transforms[:, :3, 3], intrinsics, source_size)
    objects = _project(trajectory.object_transforms[:, :3, 3], intrinsics, source_size)
    total = len(wrists)
    instruction_label = _label_text(instruction, "Instruction")
    for frame_index in range(total):
        canvas = background.copy()
        for point_index in range(1, frame_index + 1):
            cv2.line(
                canvas, tuple(np.rint(wrists[point_index - 1]).astype(int)),
                tuple(np.rint(wrists[point_index]).astype(int)),
                _color(point_index, total), 4, cv2.LINE_AA,
            )
        wrist = tuple(np.rint(wrists[frame_index]).astype(int))
        object_center = tuple(np.rint(objects[frame_index]).astype(int))
        cv2.circle(canvas, wrist, 10, _color(frame_index, total), -1, cv2.LINE_AA)
        cv2.circle(canvas, object_center, 8, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, object_center, 12, (0, 0, 0), 2, cv2.LINE_AA)
        _outlined_text(
            canvas,
            f"{trajectory.primitive_types[frame_index]}  {frame_index + 1}/{total}",
            (24, 38),
            0.9,
        )
        _outlined_text(canvas, instruction_label[:58], (24, 72), 0.65)
        yield canvas
