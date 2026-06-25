from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional


@dataclass
class DeviceModel:
    model: Any
    device: str


@contextmanager
def device_model_scope(
    loader: Callable[[], Any], device: Optional[str] = None
) -> Iterator[DeviceModel]:
    """Load one model on a device and release it as soon as inference finishes."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for model inference") from exc

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = loader()
    model = model.to(selected_device)
    model.eval()
    resource = DeviceModel(model=model, device=selected_device)
    try:
        yield resource
    finally:
        try:
            model.to("cpu")
        except (AttributeError, RuntimeError):
            pass
        resource.model = None
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
