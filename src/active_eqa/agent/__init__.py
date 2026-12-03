"""Active EQA agent modules: CATI, evidence buffer, calibrated stopping, and 5-condition policies."""

from active_eqa.agent.cati import extract_target_spec, fallback_target_spec
from active_eqa.agent.evidence import EvidenceBuffer, compute_thumbnail_vector, visual_distance
from active_eqa.agent.policies import ActiveEQAAgent, AgentConfig
from active_eqa.agent.stopping import CalibratedStopper, StoppingConfig, calibrate_stopping_threshold

__all__ = [
    "ActiveEQAAgent",
    "AgentConfig",
    "CalibratedStopper",
    "EvidenceBuffer",
    "StoppingConfig",
    "calibrate_stopping_threshold",
    "compute_thumbnail_vector",
    "extract_target_spec",
    "fallback_target_spec",
    "visual_distance",
]
