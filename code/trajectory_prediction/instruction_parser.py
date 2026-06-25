from __future__ import annotations

from typing import Any

from code.common.contracts import MotionPlan
from code.common.llm_client import LLMClient, LLMClientError, LLM_MODEL
from code.trajectory_prediction.rule_parser import parse_instruction_rule


SYSTEM_PROMPT = """You are a robot motion planner. Convert a natural-language manipulation
instruction into a JSON primitive sequence.

Available primitives:
- {"type":"approach"}                          # move hand above/near object
- {"type":"grasp"}                             # close fingers on object
- {"type":"lift","height_m":0.10}              # lift up, default 0.10
- {"type":"move","direction":"left|right|forward|backward|up|down","distance_m":0.15}
- {"type":"rotate","axis":"x|y|z","angle_deg":90,"clockwise":true}
  # axis z = table normal (vertical), x = camera right, y = camera forward
- {"type":"pull","direction":"out|up|down","distance_m":0.12}
  # straight-line extraction, e.g. unplug, pull out a key
- {"type":"place"}                             # lower onto surface and release
- {"type":"retreat"}                           # withdraw hand from scene

Output STRICT JSON only, no extra text:
{"target":"<object noun phrase>","primitives":[...]}

Rules:
- Always start with approach, then grasp (unless instruction implies no grasp).
- "Pick up / grasp / take" => approach, grasp, lift, retreat.
- "Open laptop" => approach, grasp (lid edge), rotate axis x angle 70 counterclockwise, retreat.
- "Open door" => approach, grasp (handle), rotate axis y angle 30 clockwise, pull direction out distance 0.3, retreat.
- "Turn on faucet" => approach, grasp, rotate axis z angle 90 counterclockwise, retreat.
- "Unplug / pull out X" => approach, grasp, pull direction out distance 0.15, retreat.
- "Pick up X hanging on Y" => approach, grasp, lift height 0.05, pull direction out 0.10, retreat.
- If user modifies direction/angle/order, follow the user's instruction exactly.
- Distances default to 0.10-0.15 m if unspecified; angles default to 90 deg."""

ALLOWED_TYPES = {"approach", "grasp", "lift", "move", "rotate", "pull", "place", "retreat"}


class PlanValidationError(ValueError):
    pass


def validate_plan(payload: dict[str, Any]) -> dict[str, Any]:
    if set(payload) - {"target", "primitives", "_backend"}:
        raise PlanValidationError("top-level fields must be target and primitives")
    target = payload.get("target")
    primitives = payload.get("primitives")
    if not isinstance(target, str) or not target.strip():
        raise PlanValidationError("target must be a non-empty string")
    if not isinstance(primitives, list) or not primitives:
        raise PlanValidationError("primitives must be a non-empty list")
    normalized = []
    fields = {
        "approach": {"type"}, "grasp": {"type"}, "place": {"type"}, "retreat": {"type"},
        "lift": {"type", "height_m"}, "move": {"type", "direction", "distance_m"},
        "rotate": {"type", "axis", "angle_deg", "clockwise"},
        "pull": {"type", "direction", "distance_m"},
    }
    for index, primitive in enumerate(primitives):
        if not isinstance(primitive, dict):
            raise PlanValidationError(f"primitive {index} must be an object")
        kind = primitive.get("type")
        if kind not in ALLOWED_TYPES:
            raise PlanValidationError(f"primitive {index} has invalid type {kind!r}")
        if set(primitive) != fields[kind]:
            raise PlanValidationError(f"primitive {index} fields must be {sorted(fields[kind])}")
        item = dict(primitive)
        if kind == "lift":
            item["height_m"] = _number(item["height_m"], 0.01, 1.0, "height_m")
        if kind in {"move", "pull"}:
            item["distance_m"] = _number(item["distance_m"], 0.01, 1.0, "distance_m")
        if kind == "move" and item["direction"] not in {"left", "right", "forward", "backward", "up", "down"}:
            raise PlanValidationError(f"primitive {index} has invalid move direction")
        if kind == "pull" and item["direction"] not in {"out", "up", "down"}:
            raise PlanValidationError(f"primitive {index} has invalid pull direction")
        if kind == "rotate":
            if item["axis"] not in {"x", "y", "z"} or not isinstance(item["clockwise"], bool):
                raise PlanValidationError(f"primitive {index} has invalid rotation fields")
            item["angle_deg"] = _number(item["angle_deg"], 1.0, 360.0, "angle_deg")
        normalized.append(item)
    return {"target": target.strip(), "primitives": normalized}


def _number(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, bool):
        raise PlanValidationError(f"{name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PlanValidationError(f"{name} must be numeric") from exc
    if not low <= number <= high:
        raise PlanValidationError(f"{name} must be in [{low}, {high}]")
    return number


def parse_instruction(client: LLMClient, instruction: str, force_rule: bool = False) -> MotionPlan:
    if force_rule or client.backend == "local":
        raw = validate_plan(parse_instruction_rule(instruction))
        return MotionPlan(raw["target"], raw["primitives"], "rule", raw)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}]
    errors = []
    for attempt in range(2):
        try:
            payload = client.request_json("instruction_parser", LLM_MODEL, messages, temperature=0)
            valid = validate_plan(payload)
            return MotionPlan(valid["target"], valid["primitives"], "api", valid)
        except (LLMClientError, PlanValidationError) as exc:
            errors.append(str(exc))
            messages.append({"role": "user", "content": f"Validation error: {exc}. Return corrected strict JSON only."})
    raw = validate_plan(parse_instruction_rule(instruction))
    return MotionPlan(raw["target"], raw["primitives"], "rule", raw, "; ".join(errors))
