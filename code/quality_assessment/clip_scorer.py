from __future__ import annotations

import time

import numpy as np
from PIL import Image


class CLIPScorer:
    """Load OpenCLIP once and score many image/text pairs."""

    def __init__(self, device: str = "cuda") -> None:
        import open_clip
        import torch

        started = time.perf_counter()
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.load_seconds = time.perf_counter() - started
        print(f"CLIPScorer loaded on {device} in {self.load_seconds:.2f}s")

    def score(self, image_crop: np.ndarray, text: str) -> float:
        return self.score_multiple_candidates([image_crop], text)[0]

    def score_multiple_candidates(
        self, image_crops: list[np.ndarray], text: str
    ) -> list[float]:
        if not image_crops:
            return []
        torch = self.torch
        images = torch.stack([
            self.preprocess(Image.fromarray(np.asarray(crop, dtype=np.uint8)))
            for crop in image_crops
        ]).to(self.device)
        tokens = self.tokenizer([text]).to(self.device)
        with torch.inference_mode():
            image_features = self.model.encode_image(images)
            text_features = self.model.encode_text(tokens)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            cosine = (image_features @ text_features.T).squeeze(1)
        normalized = ((cosine + 1.0) * 0.5).clamp(0.0, 1.0)
        return [float(value) for value in normalized.detach().cpu().tolist()]
