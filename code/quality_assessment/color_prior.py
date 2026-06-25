from __future__ import annotations

import re

import cv2
import numpy as np


INSTRUCTION_COLOR_HINTS = {
    "coca-cola": "red", "coca cola": "red", "coca": "red", "coke": "red",
    "pepsi": "blue", "sprite": "green", "fanta": "orange",
    "banana": "yellow", "orange": "orange",
    "red": "red", "green": "green", "blue": "blue", "yellow": "yellow",
    "orange": "orange", "purple": "purple", "pink": "pink",
    "black": "black", "white": "white", "brown": "brown", "gray": "gray",
    "grey": "gray",
}


def extract_color_hint(instruction: str) -> str | None:
    lowered = instruction.lower()
    for phrase in sorted(INSTRUCTION_COLOR_HINTS, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered):
            return INSTRUCTION_COLOR_HINTS[phrase]
    return None


def color_match_score(rgb_crop: np.ndarray, color_hint: str) -> float:
    crop = np.asarray(rgb_crop, dtype=np.uint8)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    h, s, v = (hsv[..., index] for index in range(3))
    if color_hint == "black":
        mask = v < 60
        relevant = np.ones_like(mask)
    elif color_hint == "white":
        mask = (s < 45) & (v > 170)
        relevant = np.ones_like(mask)
    elif color_hint == "gray":
        mask = (s < 55) & (v >= 60) & (v <= 210)
        relevant = np.ones_like(mask)
    else:
        relevant = (s > 60) & (v > 45)
        ranges = {
            "red": ((h <= 10) | (h >= 170)),
            "orange": ((h >= 5) & (h <= 25)),
            "yellow": ((h >= 20) & (h <= 38)),
            "green": ((h >= 35) & (h <= 90)),
            "blue": ((h >= 90) & (h <= 135)),
            "purple": ((h >= 125) & (h <= 160)),
            "pink": ((h >= 155) | (h <= 5)),
            "brown": ((h >= 5) & (h <= 25) & (v < 180)),
        }
        mask = ranges.get(color_hint, np.zeros_like(relevant)) & relevant
        if color_hint != "brown":
            # Suppress dark furniture/shadows that have a nominal hue but are
            # not visually perceived as the requested object color.
            mask &= v > 80
    denominator = int(np.count_nonzero(relevant))
    if denominator == 0:
        return 0.0
    return float(np.clip(np.count_nonzero(mask) / denominator, 0.0, 1.0))
