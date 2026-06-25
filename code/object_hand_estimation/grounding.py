from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from code.common.contracts import BoundingBox, GroundingResult
from code.common.llm_client import LLMClient, VLM_MODEL, VLM_MODEL_STRONG
from code.common.model_utils import device_model_scope


GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-base"
NORMALIZED_BBOX_MAX = 1000.0
MIN_BBOX_SIDE_PX = 2.0


class GroundingError(RuntimeError):
    """Raised when no valid target bounding box can be produced."""


def _encode_png_data_url(rgb: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise GroundingError("failed to encode RGB image for Qwen3-VL")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def _clip_bbox(values: Any, width: int, height: int) -> BoundingBox:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise GroundingError(f"bbox must contain four coordinates, got {values!r}")
    try:
        x_min, y_min, x_max, y_max = (float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise GroundingError(f"bbox coordinates must be numeric: {values!r}") from exc
    if not np.isfinite([x_min, y_min, x_max, y_max]).all():
        raise GroundingError(f"bbox coordinates must be finite: {values!r}")

    bbox = BoundingBox(
        x_min=float(np.clip(x_min, 0.0, width - 1.0)),
        y_min=float(np.clip(y_min, 0.0, height - 1.0)),
        x_max=float(np.clip(x_max, 0.0, width - 1.0)),
        y_max=float(np.clip(y_max, 0.0, height - 1.0)),
    )
    if bbox.x_max - bbox.x_min < MIN_BBOX_SIDE_PX or bbox.y_max - bbox.y_min < MIN_BBOX_SIDE_PX:
        raise GroundingError(f"bbox is empty or too small after clipping: {bbox.as_xyxy()}")
    return bbox


def _normalized_to_pixels(values: Any, width: int, height: int) -> BoundingBox:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise GroundingError(f"normalized bbox must contain four coordinates, got {values!r}")
    try:
        normalized = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GroundingError(f"normalized bbox coordinates must be numeric: {values!r}") from exc
    if not np.isfinite(normalized).all() or np.any(normalized < 0) or np.any(normalized > 1000):
        raise GroundingError(f"Qwen bbox must be in [0, 1000], got {values!r}")
    scaled = normalized * np.asarray(
        [width, height, width, height], dtype=np.float64
    ) / NORMALIZED_BBOX_MAX
    return _clip_bbox(scaled.tolist(), width, height)


def _api_messages(rgb: np.ndarray, instruction: str) -> list[dict[str, Any]]:
    prompt = (
        "Locate the single physical object directly manipulated by the instruction. "
        "Return only a JSON object with keys target and bbox. bbox must be "
        "[x_min,y_min,x_max,y_max] using integer coordinates normalized to [0,1000]. "
        f"Instruction: {instruction}"
    )
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _encode_png_data_url(rgb)}},
            ],
        }
    ]


def _fallback_target_query(instruction: str) -> str:
    text = instruction.strip()
    chinese_noise = (
        "拿起|抓住|抓取|拾取|放下|放置|移动|平移|旋转|转动|抬起|举起|松开|"
        "向左|向右|向前|向后|向上|向下|顺时针|逆时针|然后|并且|并|再"
    )
    text = re.sub(chinese_noise, " ", text)
    text = re.sub(r"\d+(?:\.\d+)?\s*(?:度|厘米|毫米|米|cm|mm|m)?", " ", text)
    english_noise = (
        r"\b(?:pick up|pull out|open|grasp|grab|take|place|put down|move|translate|rotate|turn|lift|"
        r"release|clockwise|counterclockwise|anticlockwise|left|right|forward|backward|"
        r"up|down|then|and|by|the|degrees?|centimeters?|millimeters?|meters?)\b"
    )
    text = re.sub(english_noise, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\w\u4e00-\u9fff' -]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    text = re.split(
        r"\b(?:inserted|inside|hanging|located|sitting|standing|on|in|by|near|beside|under)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    return text or instruction.strip()


def make_local_grounding_handler(
    model_id: str = GROUNDING_DINO_MODEL,
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
    device: str | None = None,
) -> Callable[..., dict[str, Any]]:
    def handler(*, rgb: np.ndarray, instruction: str, **_: Any) -> dict[str, Any]:
        try:
            import torch
            from PIL import Image
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise GroundingError(
                "torch, Pillow, and transformers are required for local grounding"
            ) from exc

        target = _fallback_target_query(instruction)
        model_query = target.lower().rstrip(".") + "."
        image = Image.fromarray(rgb)
        processor = AutoProcessor.from_pretrained(model_id)

        def load_model() -> Any:
            return AutoModelForZeroShotObjectDetection.from_pretrained(model_id)

        with device_model_scope(load_model, device=device) as resource:
            inputs = processor(images=image, text=model_query, return_tensors="pt").to(
                resource.device
            )
            with torch.inference_mode():
                outputs = resource.model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
            boxes = result["boxes"].detach().cpu().numpy()
            scores = result["scores"].detach().cpu().numpy()
            del outputs, inputs
        del resource

        if len(boxes) == 0:
            raise GroundingError(f"Grounding DINO found no object for query {target!r}")
        best = int(np.argmax(scores))
        height, width = rgb.shape[:2]
        normalized_bbox = boxes[best] * np.asarray(
            [NORMALIZED_BBOX_MAX / width, NORMALIZED_BBOX_MAX / height] * 2,
            dtype=np.float32,
        )
        normalized_bbox = np.clip(
            normalized_bbox, 0.0, NORMALIZED_BBOX_MAX
        )
        return {
            "target": target,
            "bbox": normalized_bbox.tolist(),
            "score": float(scores[best]),
        }

    return handler


def ground_object(
    client: LLMClient,
    rgb: np.ndarray,
    instruction: str,
    output_dir: Path | str,
) -> GroundingResult:
    height, width = rgb.shape[:2]
    output_dir = Path(output_dir)
    messages = _api_messages(rgb, instruction)
    payloads: dict[str, dict[str, Any] | None] = {"plus": None, "max": None}
    errors: dict[str, str] = {}

    if client.backend == "api":
        for name, model in (("plus", VLM_MODEL), ("max", VLM_MODEL_STRONG)):
            try:
                payloads[name] = client.request_json(
                    task=f"grounding_{name}", model=model, messages=messages,
                    temperature=0,
                )
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                print(f"grounding {model} failed: {errors[name]}")
                message = str(exc).lower()
                if name == "max" and "model" in message and any(
                    token in message for token in ("not exist", "unsupported", "invalid")
                ):
                    raise
    else:
        payloads["plus"] = client.request_json(
            task="grounding", model=VLM_MODEL, messages=messages,
            local_payload={"rgb": rgb, "instruction": instruction}, temperature=0,
        )

    boxes: dict[str, BoundingBox] = {}
    try:
        for name, payload in payloads.items():
            if payload is not None:
                boxes[name] = _normalized_to_pixels(payload.get("bbox"), width, height)
    except GroundingError:
        print(f"raw grounding payload plus: {payloads['plus']!r}")
        print(f"raw grounding payload max: {payloads['max']!r}")
        raise

    iou = None
    agreement = None
    single_model = len(boxes) == 1
    if "plus" in boxes and "max" in boxes:
        intersection = max(0.0, min(boxes["plus"].x_max, boxes["max"].x_max) - max(boxes["plus"].x_min, boxes["max"].x_min)) * max(0.0, min(boxes["plus"].y_max, boxes["max"].y_max) - max(boxes["plus"].y_min, boxes["max"].y_min))
        iou = intersection / (boxes["plus"].area + boxes["max"].area - intersection)
        agreement = iou >= 0.5
        if not agreement:
            print(f"warning: grounding models disagree (IoU={iou:.3f}); using {VLM_MODEL_STRONG}")
        final_name = "max"
    elif boxes:
        final_name = next(iter(boxes))
    else:
        payloads["plus"] = make_local_grounding_handler()(
            messages=messages, rgb=rgb, instruction=instruction
        )
        boxes["plus"] = _normalized_to_pixels(payloads["plus"]["bbox"], width, height)
        final_name = "plus"
        single_model = True

    payload = payloads[final_name]
    assert payload is not None
    bbox = boxes[final_name]
    target = str(payload.get("target", "")).strip()
    if not target:
        raise GroundingError("grounding result did not contain a target name")
    backend = "api" if client.backend == "api" and final_name in {"plus", "max"} and not (errors.get("plus") and errors.get("max")) else "local"
    final_source = VLM_MODEL_STRONG if final_name == "max" else (VLM_MODEL if backend == "api" else GROUNDING_DINO_MODEL)
    score_value = payload.get("score")
    score = float(score_value) if score_value is not None else None
    result = GroundingResult(target=target, bbox=bbox, score=score, backend=backend)
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = {
        "sample_id": output_dir.name, "instruction": instruction,
        "payloads": payloads,
        "targets": {
            name: payload.get("target")
            for name, payload in payloads.items()
            if payload is not None
        },
        "bbox_plus": boxes["plus"].as_xyxy() if "plus" in boxes else None,
        "bbox_max": boxes["max"].as_xyxy() if "max" in boxes else None,
        "iou": iou, "agreement": agreement, "single_model": single_model,
        "final_bbox": bbox.as_xyxy(), "final_source": final_source,
    }
    (output_dir / "grounding_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"grounding target ({backend}): {target}")
    save_bbox_annotation(rgb, result, output_dir)
    return result


def save_bbox_annotation(
    rgb: np.ndarray, result: GroundingResult, output_dir: Path
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    x0, y0, x1, y1 = (int(round(value)) for value in result.bbox.as_xyxy())
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0), 3)
    if result.target.isascii():
        label = result.target
        if result.score is not None:
            label += f" {result.score:.3f}"
        cv2.putText(
            canvas,
            label,
            (x0, max(24, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    path = output_dir / f"bbox_{result.backend}.png"
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"failed to write bbox annotation: {path}")
    return path
