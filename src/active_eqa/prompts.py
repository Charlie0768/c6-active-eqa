"""Versioned prompt templates for CATI, panoramic scan, semantic navigation, CTV, answering, and LLM-Match."""
from __future__ import annotations

import json
from typing import Any

from active_eqa.schemas import TargetSpec

PROMPT_VERSION = "active-eqa-v2.0"


def build_cati_prompt(question: str) -> str:
    """Condition-Aware Target Identification (CATI): decompose question into targets + constraints."""
    return (
        "You are an embodied home-assistant planner. Analyze the user's question and extract "
        "concrete visual targets and semantic constraints needed to find and disambiguate the right object.\n"
        "Reason briefly first, then output ONE JSON object with keys:\n"
        '- "reasoning": brief 1-sentence analysis\n'
        '- "targets": list of 1-3 primary physical object categories to look for (e.g. ["mug", "sink"])\n'
        '- "conditions": list of specific room, spatial, or attribute constraints '
        '(e.g. ["in the kitchen", "above the oven", "blue color"])\n'
        '- "expected_rooms": list of 1-3 likely rooms where evidence should be found '
        '(e.g. ["kitchen", "dining room"])\n'
        '- "query_type": one of "presence", "attribute", "counting", "location", "state", "open"\n'
        f"Question: {question}\n"
        "Return ONLY valid JSON."
    )


def build_panoramic_scan_prompt(question: str, spec: TargetSpec, num_views: int) -> str:
    """Score the 4 cardinal panoramic views from the start position in one batched VLM call."""
    return (
        f"You are looking at {num_views} first-person photos taken by rotating 90 degrees left in place "
        "(Photo 1=start, Photo 2=left 90 deg, Photo 3=back 180 deg, Photo 4=right 90 deg).\n"
        f"Question: {question}\n"
        f"Target specification: {spec.summary_prompt()}\n"
        "For EACH photo in order, rate how well it shows the target or a promising path toward it:\n"
        "- relevance: float in [0.0, 1.0] (0.0=irrelevant wall/room, 0.4=promising doorway/room cue, "
        "0.7=target partially visible, 0.9-1.0=target clearly visible & satisfies conditions)\n"
        "- objects: short list of 1-4 visible objects/landmarks\n"
        "- room: guessed room name (e.g. kitchen, living room, hallway, bedroom, bathroom, garage)\n"
        "- note: concise 4-10 word visual summary\n"
        "Also pick the best_view (1..4) to face or explore next, and whether ANY single photo is already "
        "sufficient to answer the question confidently.\n"
        'Return ONLY JSON: {"views":[{"relevance":0.0,"objects":[],"room":"","note":""},...],'
        '"best_view":1,"sufficient_now":false,"best_direction_reason":""}'
    )


def build_navigation_prompt(
    question: str,
    spec: TargetSpec,
    *,
    actions_left: int,
    collided: bool,
    allowed_actions: tuple[str, ...],
    map_context: str | None = None,
    frontier_summary: str | None = None,
) -> str:
    """Question-guided next-action planner (supports both B2 memoryless and B3 semantic-map modes)."""
    action_list = ", ".join(allowed_actions)
    parts = [
        "You are an active embodied agent exploring a home to answer a visual question.",
        f"Question: {question}",
        f"Target specification: {spec.summary_prompt()}",
        f"Remaining action budget: {actions_left}. Last action collided: {collided}.",
        f"Available actions: {action_list} (MoveAhead=0.25m, RotateLeft/RotateRight=90 deg).",
    ]
    if map_context:
        parts.append(f"Spatial-Semantic Memory Map:\n{map_context}")
    if frontier_summary:
        parts.append(
            f"Candidate Unexplored Frontiers:\n{frontier_summary}\n"
            'If a frontier looks promising, set "chosen_frontier_id" to its integer ID (or null to choose a direct action).'
        )
    parts.append(
        "Inspect the current camera photo carefully. Do NOT guess the answer if the target is not clearly visible.\n"
        "Return ONLY ONE JSON object with keys:\n"
        '- "observation": concise 4-12 word description of what is currently visible\n'
        '- "objects": list of 1-4 key objects visible now\n'
        '- "room": guessed room name\n'
        '- "relevance": float 0.0-1.0 indicating how strongly this view provides direct evidence for the question\n'
        '- "condition_match": float 0.0-1.0 indicating whether semantic constraints (room/position/attribute) are satisfied\n'
        '- "target_visible": boolean (true ONLY if the primary target is directly visible in this photo)\n'
        '- "action": one of [' + action_list + "]\n"
        '- "steps": integer 1 to 3 (how many times to repeat MoveAhead if clear; use 1 for turns)\n'
        '- "chosen_frontier_id": integer frontier ID or null\n'
        '- "reason": short 1-sentence justification'
    )
    return "\n".join(parts)


def build_verification_prompt(
    question: str,
    spec: TargetSpec,
    num_frames: int,
    memory_notes: list[dict[str, Any]] | None = None,
    *,
    allow_micro_focus: bool = True,
) -> str:
    """Condition-Guided Target Verification (CTV) + Reason-Before-Answering with confidence."""
    frame_desc = (
        "The single photo is frame 1."
        if num_frames == 1
        else f"The photos are numbered frames 1 through {num_frames} in order."
    )
    focus_clause = (
        '- "needs_micro_focus": boolean (true if the target is partially visible/far/clipped and 1-2 local moves would clarify it)\n'
        '- "focus_direction": "MoveAhead", "RotateLeft", "RotateRight", or null\n'
        if allow_micro_focus
        else ""
    )
    mem_block = ""
    if memory_notes:
        mem_block = (
            "\nSpatial-memory context for these frames (verify strictly against the pixels):\n"
            + json.dumps(memory_notes, ensure_ascii=False)
        )
    return (
        f"{frame_desc} Use ONLY visual evidence in these photos.\n"
        f"Question: {question}\n"
        f"Target specification: {spec.summary_prompt()}{mem_block}\n"
        "Think step-by-step before answering:\n"
        "1. Identify whether the target object is clearly visible.\n"
        "2. Check EVERY semantic condition (room, location, color, spatial relation) to avoid confusing similar objects.\n"
        "3. Decide if visual evidence is sufficient to answer accurately without guessing.\n"
        "Return ONLY ONE JSON object:\n"
        '- "reasoning": concise 1-2 sentence visual verification\n'
        '- "conditions_verified": boolean\n'
        '- "sufficient": boolean\n'
        '- "confidence": float in [0.0, 1.0] (be calibrated: >0.85 only when unambiguous)\n'
        '- "answer": concise direct English answer, or "unknown" if insufficient\n'
        f'- "frame": single integer 1..{num_frames} that directly proves the answer, or 0 if answer is "unknown"\n'
        f"{focus_clause}"
        'Never invent unseen details. If evidence is missing, return "sufficient": false, "answer": "unknown", "frame": 0.'
    )


def build_batch_relevance_prompt(question: str, spec: TargetSpec, num_frames: int) -> str:
    """Score a batch of up to 4 candidate frames for evidence relevance."""
    return (
        f"Question: {question}\n"
        f"Target specification: {spec.summary_prompt()}\n"
        f"Rate each of these {num_frames} photos in order on a 0.0 to 1.0 scale for answering the question "
        "(0.0=unrelated, 0.3=same room/context, 0.7=target partially visible, 1.0=clear unambiguous evidence).\n"
        'Return ONLY JSON: {"scores":[0.0, ...]} with exactly '
        f"{num_frames} floats."
    )


def build_openeqa_llm_match_prompt(
    question: str,
    reference_answers: list[str],
    predicted_answer: str,
) -> str:
    """Official OpenEQA (CVPR 2024) 1-5 semantic equivalence judge prompt."""
    refs = " | ".join(reference_answers)
    return (
        "You are an AI assistant who will help me to evaluate the response given the question and the correct answer.\n"
        "To mark a response, you should output a single integer between 1 and 5 (including 1, 5).\n"
        "5 means that the response perfectly matches the answer.\n"
        "1 means that the response is completely different from the answer.\n"
        "If the response is 'unknown' or refuses to answer, give a score of 1.\n\n"
        "Your mark should be based on semantic equivalence rather than exact wording.\n"
        f"Question: {question}\n"
        f"Correct Answer(s): {refs}\n"
        f"Model Response: {predicted_answer}\n\n"
        'Return ONLY JSON: {"score": <integer 1 to 5>, "reason": "<brief justification>"}'
    )
