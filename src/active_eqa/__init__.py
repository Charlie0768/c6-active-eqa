"""Active Embodied Question Answering (C6) v2 framework.

Modular, budget-aware, RGB-only active EQA architecture combining:
- Condition-Aware Target Identification (CATI)
- RGB-only 2D occupancy & pose-anchored semantic frontier mapping
- Dual-objective (relevance + visual diversity) keyframe evidence buffering
- Budget-aware calibrated early stopping & local micro-focus
- OpenEQA LLM-Match evaluation, 3-way failure taxonomy, and replay visualization
"""

from active_eqa.schemas import (
    ActionDecision,
    ConditionName,
    EpisodeResult,
    EvidenceFrame,
    Pose,
    StepObservation,
    TargetSpec,
    TelemetryStats,
    VerificationResult,
)

__all__ = [
    "ActionDecision",
    "ConditionName",
    "EpisodeResult",
    "EvidenceFrame",
    "Pose",
    "StepObservation",
    "TargetSpec",
    "TelemetryStats",
    "VerificationResult",
]
