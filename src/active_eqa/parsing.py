"""Robust structured JSON extraction and schema validation for VLM outputs."""
from __future__ import annotations

import json
import re
from typing import Any


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw model text (handles markdown fences & prose)."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    # 1. Strip markdown code fence if wrapped.
    fence = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fence.group(1).strip()] if fence else []
    candidates.append(text)

    for cand in candidates:
        try:
            decoded = json.loads(cand)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            pass

    # 2. Balanced-brace scan to salvage a JSON object embedded in chain-of-thought prose.
    depth = 0
    start = -1
    in_string = False
    escape = False
    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    snippet = text[start : idx + 1]
                    try:
                        decoded = json.loads(snippet)
                        if isinstance(decoded, dict):
                            return decoded
                    except json.JSONDecodeError:
                        # Try repairing common trailing comma issue.
                        repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
                        try:
                            decoded = json.loads(repaired)
                            if isinstance(decoded, dict):
                                return decoded
                        except json.JSONDecodeError:
                            pass
                    start = -1
    return None


def clamp_float(value: Any, low: float = 0.0, high: float = 1.0, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        v = float(value)
        if v > high and high == 1.0 and v <= 100.0 and v > 1.0:
            # Handle models returning 0-100 percentages or 0-10 scales gracefully when bounded
            v = v / 100.0 if v > 10.0 else v / 10.0
        return max(low, min(high, v))
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        if m:
            return clamp_float(float(m.group(0)), low, high, default)
    return default


def coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().casefold()
        if norm in ("true", "yes", "1", "sufficient"):
            return True
        if norm in ("false", "no", "0", "insufficient"):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def coerce_str_list(value: Any, max_items: int = 8, max_len: int = 100) -> list[str]:
    if isinstance(value, str):
        items = [part.strip() for part in re.split(r"[,;\n]+", value) if part.strip()]
    elif isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        return []
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = " ".join(item.split())[:max_len]
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            deduped.append(clean)
        if len(deduped) >= max_items:
            break
    return deduped


def canonicalize_action(value: Any, allowed: tuple[str, ...]) -> str | None:
    """Normalize an action string against the whitelisted action space."""
    if not isinstance(value, str):
        return None
    norm = re.sub(r"[\s_-]", "", value).casefold()
    aliases = {
        "moveahead": "MoveAhead",
        "moveforward": "MoveAhead",
        "forward": "MoveAhead",
        "ahead": "MoveAhead",
        "rotateleft": "RotateLeft",
        "turnleft": "RotateLeft",
        "left": "RotateLeft",
        "rotateright": "RotateRight",
        "turnright": "RotateRight",
        "right": "RotateRight",
        "lookup": "LookUp",
        "lookdown": "LookDown",
        "stop": "Stop",
    }
    mapped = aliases.get(norm)
    if mapped in allowed:
        return mapped
    for name in allowed:
        if name.casefold() == norm:
            return name
    return None


def parse_normalized_bbox(value: Any) -> tuple[float, float, float, float] | None:
    """Parse a 2D bounding box [x1, y1, x2, y2] in either [0, 1] or Qwen [0, 1000] scale.

    Returns normalized (x1, y1, x2, y2) in [0.0, 1.0], or None if invalid/absent.
    """
    if value is None or isinstance(value, bool):
        return None
    coords: list[float] = []
    if isinstance(value, (list, tuple)) and len(value) == 4:
        for item in value:
            if isinstance(item, bool):
                return None
            if isinstance(item, (int, float)):
                coords.append(float(item))
            elif isinstance(item, str):
                m = re.search(r"-?\d+(?:\.\d+)?", item)
                if not m:
                    return None
                coords.append(float(m.group(0)))
            else:
                return None
    elif isinstance(value, str):
        nums = re.findall(r"-?\d+(?:\.\d+)?", value)
        if len(nums) != 4:
            return None
        coords = [float(n) for n in nums]
    else:
        return None

    max_val = max(coords)
    min_val = min(coords)
    if min_val < 0.0:
        return None
    if max_val > 1.0:
        scale = 1000.0 if max_val <= 1000.0 else max_val
        coords = [c / scale for c in coords]

    x1 = max(0.0, min(1.0, coords[0]))
    y1 = max(0.0, min(1.0, coords[1]))
    x2 = max(0.0, min(1.0, coords[2]))
    y2 = max(0.0, min(1.0, coords[3]))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))


def parse_grounded_answer(raw: str, num_frames: int) -> tuple[str, int, float, str, bool]:
    """Parse final/verification answer JSON: returns (answer, frame_1based, confidence, reasoning, valid)."""
    obj = extract_json_object(raw)
    if obj is None:
        stripped = raw.strip()
        if stripped.casefold() == "unknown":
            return "unknown", 0, 0.0, "", True
        return "unknown", 0, 0.0, "", False

    ans_raw = obj.get("answer")
    if not isinstance(ans_raw, str) or not ans_raw.strip():
        return "unknown", 0, 0.0, "", False
    answer = " ".join(ans_raw.strip().split())

    frame_raw = obj.get("frame", obj.get("evidence_frame", 0))
    if isinstance(frame_raw, list) and len(frame_raw) == 1:
        frame_raw = frame_raw[0]
    if isinstance(frame_raw, str) and frame_raw.strip().isdigit():
        frame_raw = int(frame_raw.strip())
    if type(frame_raw) is not int:
        return "unknown", 0, 0.0, "", False

    confidence = clamp_float(obj.get("confidence", 0.5 if answer.casefold() != "unknown" else 0.0))
    reasoning = str(obj.get("reasoning", "")).strip()[:400]

    if answer.casefold() in ("unknown", "unsure", "cannot determine", "not visible"):
        return "unknown", 0, min(confidence, 0.25), reasoning, True
    if 1 <= frame_raw <= num_frames:
        return answer, frame_raw, confidence, reasoning, True
    if num_frames == 1 and frame_raw == 0:
        # Single-frame explicit answer without frame number: keep conservative invalid flag
        return answer, 1, confidence * 0.7, reasoning, False
    return "unknown", 0, 0.0, reasoning, False
