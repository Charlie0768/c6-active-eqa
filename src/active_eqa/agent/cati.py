"""Condition-Aware Target Identification (CATI): structured question decomposition."""
from __future__ import annotations

import re

from active_eqa.backends.base import VLMBackend
from active_eqa.parsing import coerce_str_list
from active_eqa.prompts import build_cati_prompt
from active_eqa.schemas import TargetSpec, TelemetryStats

VALID_QUERY_TYPES = {"presence", "attribute", "counting", "location", "state", "open"}
STOPWORDS = {
    "what", "where", "which", "how", "many", "is", "are", "was", "were", "the", "a", "an",
    "in", "on", "at", "of", "to", "for", "with", "there", "this", "that", "color", "shape",
    "does", "do", "can", "it", "they", "room", "house", "home",
}


def fallback_target_spec(question: str) -> TargetSpec:
    """Deterministic linguistic fallback when VLM structured output is unavailable."""
    ql = question.casefold()
    tokens = [t for t in re.findall(r"[a-z]+", ql) if t not in STOPWORDS and len(t) > 2]
    rooms = [
        r for r in ("kitchen", "living room", "bedroom", "bathroom", "garage", "hallway", "dining room", "office")
        if r in ql
    ]
    if ql.startswith("how many"):
        qtype = "counting"
    elif ql.startswith(("is ", "are ", "does ", "do ")):
        qtype = "presence" if "there" in ql else "state"
    elif "color" in ql or "shape" in ql:
        qtype = "attribute"
    elif ql.startswith("where"):
        qtype = "location"
    else:
        qtype = "open"
    return TargetSpec(
        question=question,
        targets=tokens[:3] or ["object"],
        conditions=[f"in the {r}" for r in rooms],
        expected_rooms=rooms,
        query_type=qtype,
        reasoning="Heuristic fallback target extraction.",
    )


def extract_target_spec(
    question: str,
    backend: VLMBackend,
    *,
    telemetry: TelemetryStats | None = None,
) -> TargetSpec:
    """Decompose a natural-language EQA question into targets, constraints, and room priors."""
    prompt = build_cati_prompt(question)
    parsed, resp = backend.generate_json(
        prompt,
        image_paths=None,
        max_new_tokens=192,
        temperature=0.0,
        tag="cati",
        telemetry=telemetry,
    )
    if not isinstance(parsed, dict):
        fb = fallback_target_spec(question)
        fb.raw_response = resp.text
        return fb

    targets = coerce_str_list(parsed.get("targets"), max_items=4)
    conditions = coerce_str_list(parsed.get("conditions"), max_items=5)
    expected_rooms = coerce_str_list(parsed.get("expected_rooms"), max_items=3)
    qtype = str(parsed.get("query_type", "open")).strip().casefold()
    if qtype not in VALID_QUERY_TYPES:
        qtype = fallback_target_spec(question).query_type

    if not targets:
        targets = fallback_target_spec(question).targets

    return TargetSpec(
        question=question,
        targets=targets,
        conditions=conditions,
        expected_rooms=expected_rooms,
        query_type=qtype,
        reasoning=str(parsed.get("reasoning", "")).strip()[:300],
        raw_response=resp.text,
    )
