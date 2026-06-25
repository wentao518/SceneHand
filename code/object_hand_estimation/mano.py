from __future__ import annotations

from pathlib import Path

import numpy as np


MANO_TIP_VERTEX_IDS = [744, 320, 443, 555, 672]
MANO_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


class ManoError(RuntimeError):
    """Raised when MANO parameters or model files are invalid."""


def mano_forward(
    model_path: Path | str,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    is_right: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import smplx
        import torch
        from smplx.lbs import batch_rodrigues
    except ImportError as exc:
        raise ManoError("smplx and torch are required for MANO forward") from exc

    model_path = Path(model_path)
    # WiLoR-mini always predicts with MANO_RIGHT and mirrors X for left hands.
    # Reproduce that convention so its axis-angle parameters remain consistent.
    model_file = model_path / "MANO_RIGHT.pkl"
    if not model_file.is_file():
        raise ManoError(f"MANO model file does not exist: {model_file}")

    global_orient = np.asarray(global_orient, dtype=np.float32).reshape(3).copy()
    hand_pose = np.asarray(hand_pose, dtype=np.float32).reshape(15, 3).copy()
    if not is_right:
        global_orient[1:] *= -1
        hand_pose[:, 1:] *= -1

    layer = smplx.MANOLayer(
        model_path=str(model_file),
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=False,
    )
    with torch.inference_mode():
        global_orient_tensor = torch.as_tensor(
            global_orient, dtype=torch.float32
        ).reshape(1, 3)
        hand_pose_tensor = torch.as_tensor(
            hand_pose, dtype=torch.float32
        ).reshape(15, 3)
        output = layer(
            global_orient=batch_rodrigues(global_orient_tensor).reshape(1, 1, 3, 3),
            hand_pose=batch_rodrigues(hand_pose_tensor).reshape(1, 15, 3, 3),
            betas=torch.as_tensor(betas, dtype=torch.float32).reshape(1, 10),
        )
    vertices = output.vertices[0].cpu().numpy().astype(np.float32)
    joints_16 = output.joints[0].cpu().numpy().astype(np.float32)
    if not is_right:
        vertices[:, 0] *= -1
        joints_16[:, 0] *= -1
    fingertips = vertices[np.asarray(MANO_TIP_VERTEX_IDS)]
    joints_21 = np.concatenate((joints_16, fingertips), axis=0)[MANO_TO_OPENPOSE]
    faces = layer.faces_tensor.cpu().numpy().astype(np.int32)
    return vertices, joints_21.astype(np.float32), faces
