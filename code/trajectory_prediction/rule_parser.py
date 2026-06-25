from __future__ import annotations

import re
from typing import Any


def _distance(text: str, default: float) -> float:
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(cm|厘米|mm|毫米|m|米)", text, re.I)
    if not matches:
        return default
    value, unit = matches[0]
    distance = float(value)
    if unit.lower() in {"cm", "厘米"}:
        distance /= 100.0
    elif unit.lower() in {"mm", "毫米"}:
        distance /= 1000.0
    return float(min(1.0, max(0.01, distance)))


def _angle(text: str, default: float = 90.0) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?|deg|度)", text, re.I)
    return float(match.group(1)) if match else default


def _target(text: str) -> str:
    cleaned = re.sub(
        r"\b(?:pick up|grasp|grab|take|move|rotate|turn|place|put it down|put down|"
        r"pull out|unplug|open|lift|retreat|clockwise|counterclockwise|anticlockwise|"
        r"left|right|forward|backward|up|down|to|by|degrees?|the|it|and|then)\b",
        " ",
        text,
        flags=re.I,
    )
    cleaned = re.sub(
        r"拿起|抓住|抓取|拾取|移动|旋转|转动|放下|放置|拉出|拔出|打开|然后|逆时针|顺时针",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\d+(?:\.\d+)?\s*(?:degrees?|deg|度|cm|厘米|mm|毫米|m|米)?", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"[^\w\u4e00-\u9fff' -]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -.,")
    return cleaned or "object"


def parse_instruction_rule(instruction: str) -> dict[str, Any]:
    text = instruction.strip()
    lower = text.lower()
    primitives: list[dict[str, Any]] = [{"type": "approach"}, {"type": "grasp"}]

    if re.search(r"open\s+(?:the\s+)?(?:mac\s+)?laptop|打开.*(?:笔记本|电脑)", text, re.I):
        primitives += [{"type": "rotate", "axis": "x", "angle_deg": 70.0, "clockwise": False}, {"type": "retreat"}]
    elif re.search(r"open\s+(?:the\s+)?door|打开.*门", text, re.I):
        primitives += [
            {"type": "rotate", "axis": "y", "angle_deg": 30.0, "clockwise": True},
            {"type": "pull", "direction": "out", "distance_m": 0.3},
            {"type": "retreat"},
        ]
    elif re.search(r"turn on.*faucet|打开.*水龙头", text, re.I):
        primitives += [{"type": "rotate", "axis": "z", "angle_deg": 90.0, "clockwise": False}, {"type": "retreat"}]
    elif re.search(r"unplug|pull out|拔出|拉出", text, re.I):
        primitives += [{"type": "pull", "direction": "out", "distance_m": _distance(text, 0.15)}, {"type": "retreat"}]
    else:
        primitives.append({"type": "lift", "height_m": 0.1})
        directions = {
            "left": r"\bleft\b|向左|左移",
            "right": r"\bright\b|向右|右移",
            "forward": r"\bforward\b|向前|前移",
            "backward": r"\bbackward\b|向后|后移",
            "up": r"(?:move|translate)\s+(?:it\s+)?up\b|向上|上移",
            "down": r"(?:move|translate)\s+(?:it\s+)?down\b|向下|下移",
        }
        for direction, pattern in directions.items():
            if re.search(pattern, text, re.I):
                primitives.append({"type": "move", "direction": direction, "distance_m": _distance(text, 0.15)})
                break
        if re.search(r"rotate|turn|旋转|转动", text, re.I):
            primitives.append(
                {
                    "type": "rotate",
                    "axis": "z",
                    "angle_deg": _angle(text),
                    "clockwise": not bool(re.search(r"counterclockwise|anticlockwise|逆时针", lower)),
                }
            )
        if re.search(r"place|put (?:it )?down|放下|放置", text, re.I):
            primitives.append({"type": "place"})
        else:
            primitives.append({"type": "retreat"})
    return {"target": _target(text), "primitives": primitives}
