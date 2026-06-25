from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from code.common.contracts import CameraIntrinsics, Trajectory


OUTPUT_SIZE = (1280, 720)


def _video_writer(path: Path, fps: int) -> tuple[cv2.VideoWriter, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), float(fps), OUTPUT_SIZE
        )
        if writer.isOpened():
            if codec == "mp4v":
                print("warning: H.264 avc1 unavailable; falling back to mp4v")
            return writer, codec
        writer.release()
    raise OSError(f"failed to open overlay video writer: {path}")


def _project(points: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    projected, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64),
        np.zeros(3),
        np.zeros(3),
        camera_matrix,
        None,
    )
    return projected.reshape(-1, 2)


def _outlined_text(image: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 0, 0), 4, cv2.LINE_AA,
    )
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (255, 255, 255), 2, cv2.LINE_AA,
    )


def draw_grounding_overlay(
    frame: np.ndarray,
    grounding_bbox: list[float] | tuple[float, float, float, float],
    label: str | None = None,
) -> np.ndarray:
    """Draw a green VLM grounding box and optional label in-place."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (int(round(value)) for value in grounding_bbox)
    x0, x1 = np.clip((x0, x1), 0, width - 1)
    y0, y1 = np.clip((y0, y1), 0, height - 1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 3)
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size, _ = cv2.getTextSize(label, font, 0.7, 2)
        label_top = max(0, y0 - text_size[1] - 8)
        label_right = min(width - 1, x0 + text_size[0] + 8)
        cv2.rectangle(
            frame, (x0, label_top), (label_right, y0), (0, 255, 0), -1
        )
        cv2.putText(
            frame,
            label,
            (x0 + 4, max(text_size[1] + 1, y0 - 4)),
            font,
            0.7,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return frame


def draw_hand_detection_overlay(
    frame: np.ndarray,
    hand_bbox: list[float] | None,
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw WiLoR's detected hand bbox to visualize raw hand detection."""
    if hand_bbox is None:
        return frame
    x0, y0, x1, y1 = (int(round(value)) for value in hand_bbox)
    height, width = frame.shape[:2]
    x0, x1 = np.clip((x0, x1), 0, width - 1)
    y0, y1 = np.clip((y0, y1), 0, height - 1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness)
    cv2.putText(
        frame,
        "WiLoR hand",
        (x0 + 4, max(20, y0 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )
    return frame


def draw_wrist_landmark_overlay(
    frame: np.ndarray,
    wrist_2d: list[float] | tuple[float, float] | None,
    color: tuple[int, int, int] = (255, 0, 0),
    size: int = 12,
) -> np.ndarray:
    """Draw WiLoR's raw wrist 2D keypoint as a cross marker."""
    if wrist_2d is None:
        return frame
    x, y = int(round(wrist_2d[0])), int(round(wrist_2d[1]))
    cv2.line(frame, (x - size, y), (x + size, y), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x, y - size), (x, y + size), color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), size + 4, color, 2, cv2.LINE_AA)
    return frame


def draw_wrist_trajectory_overlay(
    frame: np.ndarray,
    wrist_2d_trajectory: np.ndarray | None,
    current_frame_idx: int,
    color_past: tuple[int, int, int] = (0, 165, 255),
    color_future: tuple[int, int, int] = (180, 180, 180),
) -> np.ndarray:
    """Draw past wrist trajectory in orange and future trajectory in grey."""
    if wrist_2d_trajectory is None or len(wrist_2d_trajectory) < 2:
        return frame
    points = np.rint(np.asarray(wrist_2d_trajectory)).astype(np.int32)
    height, width = frame.shape[:2]

    def clipped(point: np.ndarray) -> tuple[int, int]:
        return (
            int(np.clip(point[0], 0, width - 1)),
            int(np.clip(point[1], 0, height - 1)),
        )

    current = int(np.clip(current_frame_idx, 0, len(points) - 1))
    for index in range(current):
        cv2.line(
            frame,
            clipped(points[index]),
            clipped(points[index + 1]),
            color_past,
            2,
            cv2.LINE_AA,
        )
    for index in range(current, len(points) - 1):
        if index % 2 == 0:
            cv2.line(
                frame,
                clipped(points[index]),
                clipped(points[index + 1]),
                color_future,
                1,
                cv2.LINE_AA,
            )
    return frame


def draw_phase_marker(
    frame: np.ndarray,
    phase_name: str,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """Draw a phase indicator in the bottom-right corner."""
    phase_colors = {
        "approach": (0, 200, 255),
        "grasp": (0, 0, 255),
        "lift": (0, 255, 0),
        "retreat": (255, 200, 0),
    }
    color = phase_colors.get(phase_name, (255, 255, 255))
    height, width = frame.shape[:2]
    text = f"{phase_name.upper()} [{frame_idx + 1}/{total_frames}]"
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, _ = cv2.getTextSize(text, font, 0.6, 2)
    x = width - text_size[0] - 24
    y = height - 16
    cv2.rectangle(
        frame,
        (x - 8, y - text_size[1] - 6),
        (x + text_size[0] + 8, y + 6),
        color,
        -1,
    )
    cv2.putText(
        frame, text, (x, y), font, 0.6, (0, 0, 0), 2, cv2.LINE_AA
    )
    return frame


def render_overlay_video(
    rgb: np.ndarray,
    intrinsics: CameraIntrinsics,
    trajectory: Trajectory,
    instruction: str,
    output_path: Path | str,
    fps: int = 30,
    grounding_bbox: list[float] | tuple[float, float, float, float] | None = None,
    hand_bbox: list[float] | None = None,
    wrist_landmark_2d: list[float] | None = None,
    wrist_trajectory_2d: np.ndarray | None = None,
    phase_per_frame: list[str] | None = None,
    enable_diagnostic_overlay: bool = False,
) -> tuple[str, int, str]:
    started = time.perf_counter()
    output_path = Path(output_path)
    source_height, source_width = rgb.shape[:2]
    scale_x = OUTPUT_SIZE[0] / source_width
    scale_y = OUTPUT_SIZE[1] / source_height
    camera_matrix = np.asarray(
        [
            [intrinsics.fx * scale_x, 0.0, intrinsics.cx * scale_x],
            [0.0, intrinsics.fy * scale_y, intrinsics.cy * scale_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    background = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), OUTPUT_SIZE,
        interpolation=cv2.INTER_AREA,
    )
    faces = np.asarray(trajectory.mano_faces, dtype=np.int32)
    if faces.shape != (1538, 3):
        raise ValueError(f"expected MANO faces shape (1538, 3), got {faces.shape}")
    wrists_2d = _project(trajectory.hand_transforms[:, :3, 3], camera_matrix)
    scaled_hand_bbox = None
    if hand_bbox is not None:
        scaled_hand_bbox = [
            hand_bbox[0] * scale_x,
            hand_bbox[1] * scale_y,
            hand_bbox[2] * scale_x,
            hand_bbox[3] * scale_y,
        ]
    scaled_wrist_landmark = None
    if wrist_landmark_2d is not None:
        scaled_wrist_landmark = [
            wrist_landmark_2d[0] * scale_x,
            wrist_landmark_2d[1] * scale_y,
        ]
    scaled_wrist_trajectory = None
    if wrist_trajectory_2d is not None:
        scaled_wrist_trajectory = np.asarray(
            wrist_trajectory_2d, dtype=np.float64
        ).copy()
        if scaled_wrist_trajectory.ndim != 2 or scaled_wrist_trajectory.shape[1] != 2:
            raise ValueError(
                "wrist_trajectory_2d must have shape (T, 2), got "
                f"{scaled_wrist_trajectory.shape}"
            )
        scaled_wrist_trajectory[:, 0] *= scale_x
        scaled_wrist_trajectory[:, 1] *= scale_y
    total_frames = len(trajectory.hand_vertices_per_frame)
    if phase_per_frame is not None and len(phase_per_frame) != total_frames:
        raise ValueError(
            f"phase_per_frame length {len(phase_per_frame)} != {total_frames}"
        )
    writer, codec = _video_writer(output_path, fps)
    frame_count = 0
    try:
        for index, vertices_3d in enumerate(trajectory.hand_vertices_per_frame):
            vertices_2d = _project(vertices_3d, camera_matrix)
            triangles = vertices_2d[faces]
            depth_valid = np.all(vertices_3d[faces, 2] > 1e-6, axis=1)
            visible = depth_valid & np.all(
                (triangles[..., 0] >= 0)
                & (triangles[..., 0] < OUTPUT_SIZE[0])
                & (triangles[..., 1] >= 0)
                & (triangles[..., 1] < OUTPUT_SIZE[1]),
                axis=1,
            )
            triangles_i = np.rint(triangles[visible]).astype(np.int32)
            overlay = np.zeros_like(background)
            mask = np.zeros(background.shape[:2], dtype=np.uint8)
            if len(triangles_i):
                cv2.fillPoly(overlay, list(triangles_i), (100, 180, 255))
                cv2.fillPoly(mask, list(triangles_i), 255)
                cv2.polylines(
                    overlay, list(triangles_i[::10]), True,
                    (50, 100, 180), 1, cv2.LINE_AA,
                )
            composite = background.copy()
            selected = mask > 0
            composite[selected] = (
                0.55 * overlay[selected] + 0.45 * background[selected]
            ).astype(np.uint8)

            wrist_path = np.rint(wrists_2d[: index + 1]).astype(np.int32)
            wrist_path[:, 0] = np.clip(wrist_path[:, 0], 0, OUTPUT_SIZE[0] - 1)
            wrist_path[:, 1] = np.clip(wrist_path[:, 1], 0, OUTPUT_SIZE[1] - 1)
            if index > 0:
                cv2.polylines(
                    composite, [wrist_path], False, (0, 165, 255), 2, cv2.LINE_AA
                )
            cv2.circle(
                composite, tuple(wrist_path[-1]), 7,
                (0, 255, 255), 2, cv2.LINE_AA,
            )
            if grounding_bbox is not None:
                scaled_bbox = [
                    grounding_bbox[0] * scale_x,
                    grounding_bbox[1] * scale_y,
                    grounding_bbox[2] * scale_x,
                    grounding_bbox[3] * scale_y,
                ]
                draw_grounding_overlay(
                    composite, scaled_bbox, label=instruction[:40]
                )
            if enable_diagnostic_overlay:
                draw_hand_detection_overlay(composite, scaled_hand_bbox)
                draw_wrist_landmark_overlay(
                    composite, scaled_wrist_landmark
                )
                draw_wrist_trajectory_overlay(
                    composite, scaled_wrist_trajectory, index
                )
                if phase_per_frame is not None:
                    draw_phase_marker(
                        composite,
                        phase_per_frame[index],
                        index,
                        total_frames,
                    )
            _outlined_text(composite, instruction, (24, 38))
            _outlined_text(
                composite,
                f"{trajectory.primitive_types[index]}  {index + 1}/{len(trajectory.hand_vertices_per_frame)}",
                (24, 72),
            )
            writer.write(composite)
            frame_count += 1
    finally:
        writer.release()
    print(
        f"overlay render: {frame_count} frames, elapsed "
        f"{time.perf_counter() - started:.2f}s"
    )
    return codec, frame_count, "overlay"
