"""Budget-Aware Calibrated Early Stopping & Conformal Threshold Calibration.

Inspired by Explore until Confident (RSS 2024) and TF-EQA selective verification:
- Triggers CTV verification only when visual relevance exceeds a trigger threshold (saving VLM calls).
- Applies a budget-aware confidence threshold calibrated on the development split to bound premature stops.
- Supports 1-2 step local Micro-Focus when evidence is partial/ambiguous and budget remains.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from active_eqa.schemas import DEFAULT_BUDGET, VerificationResult

_ABSENCE_PATTERNS = (
    re.compile(r"\bno\s+\w+(?:\s+\w+){0,3}\s+(?:visible|present|found|seen|shown|portrayed|detected)\b", re.I),
    re.compile(r"\b(?:nothing|none|not visible|cannot see|can't see|unable to see|not shown|absent)\b", re.I),
    re.compile(r"^no\s+(?:cartoon|cleaning|person|object|item|towel|bottle|dog|painting|washing)\b", re.I),
)


def is_absence_claim(answer: str) -> bool:
    """Detect negative/absence claims ('no X visible', 'nothing', 'none') that must NOT trigger early stop."""
    norm = " ".join((answer or "").strip().split())
    if not norm:
        return True
    low = norm.casefold()
    if low in ("unknown", "unsure", "none", "nothing", "n/a"):
        return True
    return any(pat.search(norm) for pat in _ABSENCE_PATTERNS)


def answers_agree(ans_a: str, ans_b: str) -> bool:
    """Check whether two concise verification answers agree semantically across two viewpoints."""
    a = " ".join(re.findall(r"[a-z0-9]+", (ans_a or "").casefold()))
    b = " ".join(re.findall(r"[a-z0-9]+", (ans_b or "").casefold()))
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    stop = {"a", "an", "the", "is", "are", "on", "in", "at", "of", "to", "it", "there", "my", "your"}
    ta = {w for w in a.split() if w not in stop}
    tb = {w for w in b.split() if w not in stop}
    if not ta or not tb:
        return a == b
    overlap = len(ta & tb) / max(1, min(len(ta), len(tb)))
    return overlap >= 0.5


@dataclass
class StoppingConfig:
    """Calibrated stopping hyperparameters (tuned strictly on development split)."""

    base_confidence_threshold: float = 0.80
    verify_trigger_relevance: float = 0.72
    min_actions_before_stop: int = 6
    max_mid_verifications: int = 3
    require_two_view_consensus: bool = True
    require_conditions_verified: bool = True
    require_target_present: bool = True
    late_budget_relaxation: float = 0.12  # Smoothly relaxes threshold in final 25% of budget
    max_micro_focus_steps: int = 2
    allow_early_stop: bool = True

    def effective_threshold(self, actions_used: int, budget: int = DEFAULT_BUDGET) -> float:
        """Compute budget-aware confidence threshold tau_eff(t, B)."""
        if budget <= 0:
            return self.base_confidence_threshold
        progress = max(0.0, min(1.0, actions_used / float(budget)))
        if progress <= 0.70:
            return self.base_confidence_threshold
        # Linearly relax up to `late_budget_relaxation` in final 30% of budget
        ramp = (progress - 0.70) / 0.30
        return max(0.50, round(self.base_confidence_threshold - ramp * self.late_budget_relaxation, 4))


class CalibratedStopper:
    """Decides whether to verify, trigger local micro-focus, stop early, or continue exploring."""

    def __init__(self, config: StoppingConfig | None = None) -> None:
        self.config = config or StoppingConfig()

    def should_trigger_verification(self, relevance: float, actions_used: int) -> bool:
        if not self.config.allow_early_stop:
            return False
        if actions_used < self.config.min_actions_before_stop:
            return False
        return relevance >= self.config.verify_trigger_relevance

    def should_stop(
        self,
        verification: VerificationResult,
        *,
        actions_used: int,
        budget: int = DEFAULT_BUDGET,
    ) -> tuple[bool, str]:
        if not self.config.allow_early_stop:
            return False, "early_stop_disabled_ablation"
        if not verification.valid_json or not verification.sufficient:
            return False, "evidence_insufficient"
        if verification.answer.casefold() in ("unknown", "unsure", ""):
            return False, "abstained_answer"
        if is_absence_claim(verification.answer):
            return False, "absence_claim_blocked"
        if verification.cited_step is None:
            return False, "missing_grounded_citation"
        if self.config.require_target_present and not verification.target_present:
            return False, "target_not_grounded"
        if self.config.require_conditions_verified and not verification.conditions_verified:
            return False, "conditions_unverified"

        tau = self.config.effective_threshold(actions_used, budget)
        # Be extra conservative right after the initial 360 scan (step <= 3) so distant/ambiguous views get a closer look
        if actions_used <= 3:
            tau = max(tau, 0.88)
        if verification.confidence >= tau:
            return True, f"calibrated_confidence_met({verification.confidence:.2f}>={tau:.2f})"
        return False, f"confidence_below_threshold({verification.confidence:.2f}<{tau:.2f})"

    def should_micro_focus(
        self,
        verification: VerificationResult,
        *,
        actions_left: int,
        micro_focus_used: int,
        allowed_actions: tuple[str, ...] = ("MoveAhead", "RotateLeft", "RotateRight"),
    ) -> str | None:
        """Return a 1-step local focus action when target is partially seen and budget permits."""
        if actions_left <= 1 or micro_focus_used >= self.config.max_micro_focus_steps:
            return None
        if verification.needs_micro_focus and verification.focus_direction in allowed_actions:
            return verification.focus_direction
        return None


def calibrate_stopping_threshold(
    dev_records: list[dict[str, Any]],
    *,
    max_false_stop_rate: float = 0.15,
    budget: int = DEFAULT_BUDGET,
) -> dict[str, Any]:
    """Split-conformal / risk-controlled grid calibration on development verification records.

    Each record should contain:
      - confidence: float in [0, 1]
      - correct: bool (whether the verified answer matches ground truth)
      - actions_used: int (step at which verification occurred)
      - conditions_verified: bool (optional, default True)
    Returns the optimal threshold tau* maximizing efficiency-weighted score S while keeping
    false-early-stop rate <= max_false_stop_rate (conformal finite-sample upper bound).
    """
    if not dev_records:
        raise ValueError("dev_records must be non-empty for threshold calibration")

    candidate_taus = [round(0.50 + 0.02 * i, 2) for i in range(25)]  # 0.50 .. 0.98
    best_choice: dict[str, Any] | None = None
    curve: list[dict[str, Any]] = []

    for tau in candidate_taus:
        stopped = [
            r for r in dev_records
            if float(r["confidence"]) >= tau and r.get("conditions_verified", True)
        ]
        n_stop = len(stopped)
        if n_stop == 0:
            false_stop_rate = 0.0
            mean_eff = 0.0
            mean_acc = 0.0
            mean_actions = float(budget)
        else:
            wrong = sum(1 for r in stopped if not bool(r["correct"]))
            # Finite-sample conformal upper bound (wrong + 1) / (n + 1)
            false_stop_rate = (wrong + 1.0) / (n_stop + 1.0)
            eff_scores = [
                (1.0 - int(r["actions_used"]) / (2.0 * budget)) if bool(r["correct"]) else 0.0
                for r in stopped
            ]
            mean_eff = sum(eff_scores) / len(dev_records)
            mean_acc = sum(1 for r in stopped if bool(r["correct"])) / n_stop
            mean_actions = sum(int(r["actions_used"]) for r in stopped) / n_stop

        point = {
            "tau": tau,
            "stop_coverage": round(n_stop / len(dev_records), 4),
            "stopped_accuracy": round(mean_acc, 4),
            "conformal_false_stop_upper_bound": round(false_stop_rate, 4),
            "expected_efficiency_score": round(mean_eff, 4),
            "mean_stopped_actions": round(mean_actions, 2),
        }
        curve.append(point)
        if false_stop_rate <= max_false_stop_rate:
            if best_choice is None or point["expected_efficiency_score"] > best_choice["expected_efficiency_score"]:
                best_choice = point

    if best_choice is None:
        # Fallback to highest-precision threshold if no point satisfied strict conformal bound
        best_choice = max(curve, key=lambda p: (p["stopped_accuracy"], -p["conformal_false_stop_upper_bound"]))

    return {
        "calibrated_threshold": best_choice["tau"],
        "max_false_stop_rate": max_false_stop_rate,
        "selected_operating_point": best_choice,
        "num_dev_records": len(dev_records),
        "calibration_curve": curve,
    }
