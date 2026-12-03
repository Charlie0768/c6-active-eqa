"""Evaluation package: OpenEQA LLM-Match, efficiency metrics, and failure taxonomy."""

from active_eqa.evaluation.llm_match import (
    MatchScore,
    OpenEQAJudge,
    export_human_audit_sample,
    is_abstention,
    normalize_text,
    rule_match_score,
)
from active_eqa.evaluation.metrics import (
    FAILURE_TAXONOMY,
    classify_failure,
    evaluate_episodes,
    render_markdown_report,
    save_evaluation_artifacts,
)

__all__ = [
    "FAILURE_TAXONOMY",
    "MatchScore",
    "OpenEQAJudge",
    "classify_failure",
    "evaluate_episodes",
    "export_human_audit_sample",
    "is_abstention",
    "normalize_text",
    "render_markdown_report",
    "rule_match_score",
    "save_evaluation_artifacts",
]
