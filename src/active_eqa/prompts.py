"""Versioned prompt templates for CATI, panoramic scan, semantic navigation, CTV, answering, and LLM-Match."""
from __future__ import annotations

import json
from typing import Any

from active_eqa.schemas import TargetSpec

PROMPT_VERSION = "active-eqa-v2.1"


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
    is_final_answer: bool = False,
    allow_pitch: bool = False,
) -> str:
    """Condition-Guided Target Verification (CTV) + 2D Grounding BBox + Reason-Before-Answering."""
    frame_desc = (
        "The single photo is frame 1."
        if num_frames == 1
        else f"The photos are numbered frames 1 through {num_frames} in order."
    )
    focus_dirs = (
        '"MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown", or null'
        if allow_pitch
        else '"MoveAhead", "RotateLeft", "RotateRight", or null'
    )
    focus_clause = (
        '- "needs_micro_focus": boolean (true if the target is partially visible/far/clipped and 1-2 local moves would clarify it)\n'
        f'- "focus_direction": {focus_dirs}\n'
        if allow_micro_focus
        else ""
    )
    mem_block = ""
    if memory_notes:
        mem_block = (
            "\nSpatial-memory context for these frames (verify strictly against the pixels):\n"
            + json.dumps(memory_notes, ensure_ascii=False)
        )

    if is_final_answer:
        abstention_policy = (
            "Exploration has ENDED (no more actions remain). Give your best concise, direct English answer "
            "strictly grounded in the visible evidence if ANY frame shows direct or partial relevant cues. "
            'Return "answer": "unknown", "frame": 0 ONLY if none of the photos contain any relevant evidence at all.'
        )
    else:
        abstention_policy = (
            "We still have exploration budget left. Be STRICT: do NOT guess from a vaguely similar object or room. "
            "Set \"target_present\": true and \"sufficient\": true ONLY when the primary target object/region itself "
            "is directly and clearly visible in the cited frame and satisfies the semantic conditions. "
            "If the target is absent, distant, or ambiguous, set \"sufficient\": false and \"answer\": \"unknown\"."
        )

    return (
        f"{frame_desc} Use ONLY visual evidence in these photos.\n"
        f"Question: {question}\n"
        f"Target specification: {spec.summary_prompt()}{mem_block}\n"
        "Think step-by-step before answering:\n"
        "1. Locate the exact primary target object/region in the frames (do not confuse similar objects in another room).\n"
        "2. Check EVERY semantic condition (room, location, color, spatial relation).\n"
        "3. Provide the 2D bounding box [x1, y1, x2, y2] in 0..1000 normalized coordinates of the primary target "
        "or relevant visual evidence region in the cited frame (or null if not visible).\n"
        f"{abstention_policy}\n"
        "Return ONLY ONE JSON object:\n"
        '- "reasoning": concise 1-2 sentence visual verification\n'
        '- "target_present": boolean (true ONLY if the primary target or queried scene region is directly visible)\n'
        '- "target_bbox": [x1, y1, x2, y2] in 0..1000 coordinates inside the cited frame, or null\n'
        '- "conditions_verified": boolean\n'
        '- "sufficient": boolean\n'
        '- "confidence": float in [0.0, 1.0] (be calibrated: >0.85 only when completely unambiguous)\n'
        '- "answer": concise direct English answer, or "unknown" if insufficient\n'
        f'- "frame": single integer 1..{num_frames} that directly proves the answer, or 0 if answer is "unknown"\n'
        f"{focus_clause}"
        "Never invent unseen details."
    )


def build_crop_zoom_prompt(
    question: str,
    spec: TargetSpec,
    *,
    initial_answer: str,
    initial_reasoning: str,
    is_final_answer: bool = False,
) -> str:
    """Two-view fine-grained verification using [full context frame, zoomed target crop]."""
    strict_clause = (
        "Exploration has ended: refine the answer based on the close-up pixels, or return \"unknown\" if the close-up "
        "shows the initial target was a false positive with no relevant evidence."
        if is_final_answer
        else "We can still keep exploring if needed: if the close-up reveals the object is NOT actually the queried target "
        "or is still too blurry/ambiguous, set \"target_present\": false, \"sufficient\": false, \"answer\": \"unknown\"."
    )
    return (
        "Photo 1 is the full first-person scene view. Photo 2 is a high-resolution zoomed close-up of the candidate target region.\n"
        f"Question: {question}\n"
        f"Target specification: {spec.summary_prompt()}\n"
        f"Initial candidate answer: {initial_answer!r} (initial reasoning: {initial_reasoning})\n"
        "Inspect Photo 2 carefully for fine visual details (exact color, text, object identity, count, exact attachment/location) "
        "while using Photo 1 for room and spatial context.\n"
        f"{strict_clause}\n"
        "Return ONLY ONE JSON object:\n"
        '- "reasoning": concise 1-2 sentence close-up verification\n'
        '- "target_present": boolean (true ONLY if Photo 2 confirms the real queried target/region)\n'
        '- "conditions_verified": boolean\n'
        '- "sufficient": boolean\n'
        '- "confidence": float in [0.0, 1.0]\n'
        '- "answer": refined concise direct English answer, or "unknown"\n'
        '- "keep_citation": boolean (true if Photo 1/2 visually proves the answer)'
    )


def build_visual_frontier_prompt(
    question: str,
    spec: TargetSpec,
    candidates_info: list[str],
    *,
    actions_left: int,
) -> str:
    """Visual frontier selection for B3 Semantic Map: choose the best doorway/corridor photo to explore."""
    cand_block = "\n".join(candidates_info)
    return (
        f"You are viewing {len(candidates_info)} numbered first-person photos taken along different unexplored directions "
        "in a home (Photo 1..N correspond to Candidate Frontier 1..N).\n"
        f"Question: {question}\n"
        f"Target specification: {spec.summary_prompt()}\n"
        f"Remaining action budget: {actions_left}.\n"
        f"Candidate Unexplored Directions:\n{cand_block}\n"
        "Look closely at doorways, hallways, rooms, and furniture cues in each photo. "
        "Which numbered candidate direction is MOST likely to lead toward the target object or expected room?\n"
        "Return ONLY ONE JSON object:\n"
        f'- "chosen_candidate": integer 1..{len(candidates_info)}\n'
        '- "confidence": float in [0.0, 1.0]\n'
        '- "reason": concise 1-sentence explanation of the doorway/room visual cue'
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
