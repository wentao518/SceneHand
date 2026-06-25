from __future__ import annotations

import gc
from contextlib import AbstractContextManager
from typing import Any

import numpy as np

from code.common.contracts import BoundingBox, SegmentationResult
from code.common.model_utils import device_model_scope


SAM2_MODEL = "facebook/sam2.1-hiera-small"


class SegmentationError(RuntimeError):
    """Raised when SAM2 cannot produce a usable object mask."""


class SegmentationContext(AbstractContextManager):
    def __init__(self, model_id: str = SAM2_MODEL, device: str | None = None) -> None:
        self.model_id = model_id
        self.requested_device = device
        self.processor: Any = None
        self.model: Any = None
        self.device = ""

    def __enter__(self) -> "SegmentationContext":
        try:
            import torch
            from transformers import Sam2Model, Sam2Processor
        except ImportError as exc:
            raise SegmentationError(
                "torch and a transformers version with SAM2 are required"
            ) from exc
        self.device = self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Sam2Processor.from_pretrained(self.model_id)
        self.model = Sam2Model.from_pretrained(self.model_id).to(self.device).eval()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        try:
            if self.model is not None:
                self.model.to("cpu")
        except RuntimeError:
            pass
        self.model = None
        self.processor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def segment_from_bbox(
    rgb: np.ndarray,
    bbox: BoundingBox,
    model_id: str = SAM2_MODEL,
    device: str | None = None,
    cached_model: SegmentationContext | None = None,
) -> SegmentationResult:
    try:
        import torch
        from PIL import Image
        from transformers import Sam2Model, Sam2Processor
    except ImportError as exc:
        raise SegmentationError(
            "torch, Pillow, and a transformers version with SAM2 are required"
        ) from exc

    if cached_model is not None:
        if cached_model.model is None or cached_model.processor is None:
            raise SegmentationError("SegmentationContext is not active")
        return _segment_with_model(
            rgb, bbox, cached_model.processor, cached_model.model, cached_model.device
        )

    image = Image.fromarray(rgb)
    processor = Sam2Processor.from_pretrained(model_id)

    def load_model() -> Any:
        return Sam2Model.from_pretrained(model_id)

    input_boxes = [[bbox.as_xyxy()]]
    with device_model_scope(load_model, device=device) as resource:
        inputs = processor(
            images=image, input_boxes=input_boxes, return_tensors="pt"
        ).to(resource.device)
        with torch.inference_mode():
            outputs = resource.model(**inputs)
        masks = processor.post_process_masks(
            outputs.pred_masks.detach().cpu(), inputs["original_sizes"]
        )[0]
        scores = outputs.iou_scores.detach().cpu()
        del outputs, inputs
    del resource

    if masks.numel() == 0 or scores.numel() == 0:
        raise SegmentationError("SAM2 returned no masks")
    object_masks = masks[0]
    object_scores = scores.reshape(-1)
    best = int(torch.argmax(object_scores).item())
    mask = object_masks[best].numpy().astype(bool)
    if mask.shape != rgb.shape[:2]:
        raise SegmentationError(
            f"SAM2 mask shape {mask.shape} does not match RGB shape {rgb.shape[:2]}"
        )
    if not mask.any():
        raise SegmentationError("SAM2 returned an empty best mask")
    return SegmentationResult(mask=mask, score=float(object_scores[best].item()))


def _segment_with_model(
    rgb: np.ndarray, bbox: BoundingBox, processor: Any, model: Any, device: str
) -> SegmentationResult:
    import torch
    from PIL import Image

    inputs = processor(
        images=Image.fromarray(rgb), input_boxes=[[bbox.as_xyxy()]], return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    masks = processor.post_process_masks(
        outputs.pred_masks.detach().cpu(), inputs["original_sizes"]
    )[0]
    scores = outputs.iou_scores.detach().cpu().reshape(-1)
    if masks.numel() == 0 or scores.numel() == 0:
        raise SegmentationError("SAM2 returned no masks")
    best = int(torch.argmax(scores).item())
    mask = masks[0][best].numpy().astype(bool)
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise SegmentationError(f"SAM2 returned unusable mask shape={mask.shape}")
    return SegmentationResult(mask=mask, score=float(scores[best].item()))
