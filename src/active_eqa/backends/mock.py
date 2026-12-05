"""Deterministic vision-aware Mock VLM backend for CI, unit tests, and offline synthetic demos."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from active_eqa.backends.base import VLMBackend
from active_eqa.schemas import VLMResponse


def _read_image_marker(path: str | Path) -> dict[str, Any]:
    """Read optional PNG metadata embedded by SyntheticRoomEnv (never leaks hidden GT answers)."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        with Image.open(p) as img:
            raw = img.info.get("visible_scene_json")
            if raw:
                return json.loads(raw)
    except Exception:
        return {}
    return {}


class MockVLMBackend(VLMBackend):
    """Rule-based mock VLM that responds realistically to CATI, scan, nav, CTV, and LLM-Match prompts.

    When evaluating images rendered by SyntheticRoomEnv, it inspects ONLY what is visually rendered
    inside the current camera FOV (via visible_scene_json frame perception tags) to emulate a realistic
    8B VLM with imperfect distance perception and realistic confidence scores.
    """

    def __init__(self, model_id: str = "mock-qwen3-vl-8b", *, scripted: list[str] | None = None) -> None:
        super().__init__(model_id=model_id, max_retries=1)
        self._scripted = list(scripted or [])
        self._cursor = 0

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        tag: str = "",
    ) -> VLMResponse:
        if self._cursor < len(self._scripted):
            text = self._scripted[self._cursor]
            self._cursor += 1
            return VLMResponse(
                text=text,
                latency_s=0.005,
                prompt_tokens=max(20, len(prompt) // 4),
                completion_tokens=max(10, len(text) // 4),
                peak_vram_gib=0.1,
                model_id=self.model_id,
                tag=tag,
            )

        text = self._synthesize(prompt, image_paths or [], tag=tag)
        return VLMResponse(
            text=text,
            latency_s=0.01,
            prompt_tokens=max(30, len(prompt) // 4) + 128 * len(image_paths or []),
            completion_tokens=max(12, len(text) // 4),
            peak_vram_gib=0.25,
            model_id=self.model_id,
            tag=tag,
        )

    def _synthesize(self, prompt: str, image_paths: list[str | Path], *, tag: str) -> str:
        low = prompt.casefold()
        # 1. OpenEQA LLM-Match Judge
        if "mark a response" in low and "between 1 and 5" in low:
            return self._mock_llm_match(prompt)

        # 2. CATI Target Identification
        if "extract concrete visual targets" in low or tag == "cati":
            return self._mock_cati(prompt)

        markers = [_read_image_marker(p) for p in image_paths]
        question = self._extract_question(prompt)
        q_tokens = set(re.findall(r"[a-z]+", question.casefold()))

        # 3. Panoramic 4-view scan
        if "rotating 90 degrees left in place" in low or tag == "scan":
            views = []
            best_idx = 1
            best_rel = -1.0
            for idx, m in enumerate(markers, 1):
                rel, objs, room, note = self._score_marker(m, q_tokens)
                views.append({"relevance": round(rel, 2), "objects": objs, "room": room, "note": note})
                if rel > best_rel:
                    best_rel = rel
                    best_idx = idx
            return json.dumps(
                {
                    "views": views,
                    "best_view": best_idx,
                    "sufficient_now": best_rel >= 0.85,
                    "best_direction_reason": f"View {best_idx} has highest target/room relevance ({best_rel:.2f})",
                }
            )

        # 4. Batch frame relevance scoring
        if '"scores"' in prompt and "rate each of these" in low:
            scores = [round(self._score_marker(m, q_tokens)[0], 2) for m in markers]
            return json.dumps({"scores": scores})

        # 4b. Visual frontier selection (B3 multi-image doorway/corridor chooser)
        if '"chosen_candidate"' in prompt or tag == "visual_frontier":
            best_idx = 1
            best_rel = -1.0
            for idx, m in enumerate(markers, 1):
                rel, _, _, _ = self._score_marker(m, q_tokens)
                if rel > best_rel:
                    best_rel = rel
                    best_idx = idx
            return json.dumps(
                {
                    "chosen_candidate": best_idx,
                    "confidence": round(max(0.55, best_rel), 2),
                    "reason": f"Candidate {best_idx} shows the strongest visual cue toward the target room.",
                }
            )

        # 5a. Crop & Zoom fine-grained verification
        if "high-resolution zoomed close-up" in low or tag == "crop_zoom":
            return self._mock_crop_zoom(markers, q_tokens, question)

        # 5. CTV / Grounded Answer Verification
        if "think step-by-step before answering" in low or tag in ("verify", "answer", "b0_answer"):
            return self._mock_verify_answer(markers, q_tokens, question)

        # 6. Step navigation planner
        m = markers[-1] if markers else {}
        rel, objs, room, note = self._score_marker(m, q_tokens)
        collided = "last action collided: true" in low
        door_hint = m.get("doorway_direction")
        if collided:
            action, steps = "RotateRight", 1
        elif m.get("target_in_view") and m.get("target_distance", 9.0) > 1.0:
            action, steps = "MoveAhead", 2
        elif door_hint in ("MoveAhead", "RotateLeft", "RotateRight"):
            action, steps = door_hint, 1
        else:
            action, steps = "MoveAhead", 1

        chosen_frontier = None
        if "candidate unexplored frontiers" in low and not m.get("target_in_view"):
            fid_matches = re.findall(r"ID=(\d+)\s*\(score=([0-9.]+)", prompt)
            if fid_matches:
                best_fid = max(fid_matches, key=lambda pair: float(pair[1]))[0]
                chosen_frontier = int(best_fid)

        return json.dumps(
            {
                "observation": note,
                "objects": objs,
                "room": room,
                "relevance": round(rel, 2),
                "condition_match": round(min(1.0, rel + 0.05), 2),
                "target_visible": bool(m.get("target_in_view")),
                "action": action,
                "steps": steps,
                "chosen_frontier_id": chosen_frontier,
                "reason": "Move toward promising target cue or highest-value unexplored frontier.",
            }
        )

    @staticmethod
    def _extract_question(prompt: str) -> str:
        m = re.search(r"Question:\s*(.+)", prompt)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _mock_cati(prompt: str) -> str:
        q = MockVLMBackend._extract_question(prompt)
        ql = q.casefold()
        known_objects = [
            "stove", "mug", "sink", "clock", "couch", "sofa", "chair", "lamp", "bed",
            "microwave", "fridge", "table", "door", "car", "towel", "pillow", "tv",
            "washer", "oven", "plant", "desk", "bottle", "painting", "mirror",
        ]
        known_rooms = ["kitchen", "living room", "bedroom", "bathroom", "hallway", "garage", "dining room", "office"]
        targets = [obj for obj in known_objects if obj in ql] or ["object"]
        rooms = [rm for rm in known_rooms if rm in ql]
        conditions = []
        for rm in rooms:
            conditions.append(f"in the {rm}")
        for prep in ("above", "next to", "on", "in", "under", "left of", "right of"):
            m = re.search(rf"\b{prep}\s+(?:the\s+)?([a-z]+(?:\s+[a-z]+)?)", ql)
            if m:
                conditions.append(f"{prep} {m.group(1)}")
        if ql.startswith("how many"):
            qtype = "counting"
        elif ql.startswith(("is ", "are ", "does ", "do ", "can ")):
            qtype = "presence" if "there" in ql else "state"
        elif "color" in ql or "shape" in ql:
            qtype = "attribute"
        elif ql.startswith("where"):
            qtype = "location"
        else:
            qtype = "open"
        return json.dumps(
            {
                "reasoning": f"Identify {', '.join(targets)} satisfying extracted spatial/room conditions.",
                "targets": targets[:3],
                "conditions": conditions[:4],
                "expected_rooms": rooms or ["living room", "kitchen"],
                "query_type": qtype,
            }
        )

    @staticmethod
    def _score_marker(marker: dict[str, Any], q_tokens: set[str]) -> tuple[float, list[str], str, str]:
        if not marker:
            return 0.1, ["wall"], "unknown", "Generic indoor wall view"
        objs = list(marker.get("visible_objects", []))
        room = str(marker.get("room", "hallway"))
        if marker.get("target_in_view"):
            dist = float(marker.get("target_distance", 1.0))
            rel = 0.94 if dist <= 1.6 else 0.72
            note = str(marker.get("caption", f"Clearly sees {', '.join(objs)} in {room}"))
            return rel, objs, room, note
        # Partial semantic cue (same room or doorway toward target room)
        room_hit = any(tok in q_tokens for tok in room.casefold().split())
        if marker.get("leads_to_target_room"):
            return 0.52, objs, room, str(marker.get("caption", f"Open doorway from {room}"))
        if room_hit:
            return 0.42, objs, room, str(marker.get("caption", f"Inside {room}, scanning for target"))
        return 0.12, objs, room, str(marker.get("caption", f"View of {room}"))

    @staticmethod
    def _mock_verify_answer(markers: list[dict[str, Any]], q_tokens: set[str], question: str) -> str:
        best_idx = 0
        best_marker: dict[str, Any] | None = None
        best_score = -1.0
        for idx, m in enumerate(markers, 1):
            if m.get("target_in_view"):
                dist = float(m.get("target_distance", 1.5))
                sc = 1.0 / max(0.5, dist)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
                    best_marker = m
        if best_marker is None:
            return json.dumps(
                {
                    "reasoning": "None of the supplied frames clearly show the target object.",
                    "target_present": False,
                    "target_bbox": None,
                    "conditions_verified": False,
                    "sufficient": False,
                    "confidence": 0.15,
                    "answer": "unknown",
                    "frame": 0,
                    "needs_micro_focus": False,
                    "focus_direction": None,
                }
            )
        dist = float(best_marker.get("target_distance", 1.0))
        clear = dist <= 1.8
        vis_fact = str(best_marker.get("visible_fact", "yes"))
        conf = 0.93 if clear else 0.62
        return json.dumps(
            {
                "reasoning": f"Frame {best_idx} shows the target in the {best_marker.get('room', 'room')} at {dist:.1f}m.",
                "target_present": True,
                "target_bbox": [300, 300, 700, 720],
                "conditions_verified": True,
                "sufficient": clear,
                "confidence": conf,
                "answer": vis_fact if clear else "unknown",
                "frame": best_idx if clear else 0,
                "needs_micro_focus": not clear,
                "focus_direction": "MoveAhead" if not clear else None,
            }
        )

    @staticmethod
    def _mock_crop_zoom(markers: list[dict[str, Any]], q_tokens: set[str], question: str) -> str:
        m = markers[-1] if markers else (markers[0] if markers else {})
        if not m or not m.get("target_in_view"):
            return json.dumps(
                {
                    "reasoning": "Close-up crop does not confirm the primary target.",
                    "target_present": False,
                    "conditions_verified": False,
                    "sufficient": False,
                    "confidence": 0.2,
                    "answer": "unknown",
                    "keep_citation": False,
                }
            )
        vis_fact = str(m.get("visible_fact", "yes"))
        return json.dumps(
            {
                "reasoning": f"High-resolution crop confirms {vis_fact} in {m.get('room', 'room')}.",
                "target_present": True,
                "conditions_verified": True,
                "sufficient": True,
                "confidence": 0.95,
                "answer": vis_fact,
                "keep_citation": True,
            }
        )

    @staticmethod
    def _mock_llm_match(prompt: str) -> str:
        ref_m = re.search(r"Correct Answer\(s\):\s*(.+)", prompt)
        pred_m = re.search(r"Model Response:\s*(.+)", prompt)
        refs = [r.strip().casefold() for r in (ref_m.group(1).split("|") if ref_m else []) if r.strip()]
        pred = pred_m.group(1).strip().casefold() if pred_m else ""
        if not pred or pred in ("unknown", "unsure"):
            return json.dumps({"score": 1, "reason": "Model abstained or returned unknown."})
        if pred in refs:
            return json.dumps({"score": 5, "reason": "Exact semantic match."})
        pred_toks = set(re.findall(r"[a-z0-9]+", pred))
        best_overlap = 0.0
        for r in refs:
            rt = set(re.findall(r"[a-z0-9]+", r))
            if rt:
                best_overlap = max(best_overlap, len(pred_toks & rt) / len(rt))
        if best_overlap >= 0.8:
            score = 5
        elif best_overlap >= 0.5:
            score = 4
        elif best_overlap > 0.0:
            score = 2
        else:
            score = 1
        return json.dumps({"score": score, "reason": f"Token overlap ratio={best_overlap:.2f}"})
