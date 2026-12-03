"""OpenEQA (CVPR 2024) LLM-Match evaluator with deterministic rule fallback and human-audit export."""
from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from active_eqa.backends.base import VLMBackend
from active_eqa.prompts import build_openeqa_llm_match_prompt

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
YES_ALIASES = {"yes", "yeah", "true", "on", "open", "correct", "it is", "there is", "they are", "是"}
NO_ALIASES = {"no", "nope", "false", "off", "closed", "none", "there is no", "there are no", "not", "否"}
ABSTAIN_ALIASES = {"unknown", "unsure", "cannot determine", "not visible", "insufficient evidence", "不确定", ""}


def normalize_text(text: str) -> str:
    cleaned = " ".join(str(text).casefold().strip().split()).rstrip(".!?,;:")
    tokens = [NUMBER_WORDS.get(tok, tok) for tok in re.findall(r"[a-z0-9]+", cleaned)]
    return " ".join(tokens)


def is_abstention(text: str) -> bool:
    norm = normalize_text(text)
    return norm in ABSTAIN_ALIASES or norm.startswith("unknown")


def rule_match_score(predicted: str, references: list[str]) -> tuple[int, str]:
    """Deterministic fallback scoring on OpenEQA's 1..5 scale when no LLM judge is configured."""
    if is_abstention(predicted):
        return 1, "abstained"
    pred_norm = normalize_text(predicted)
    ref_norms = [normalize_text(r) for r in references if str(r).strip()]
    if not ref_norms:
        return 1, "missing_reference"

    if pred_norm in ref_norms:
        return 5, "exact_normalized_match"

    # Yes/No semantic equivalence
    if all(r in YES_ALIASES for r in ref_norms):
        if pred_norm in YES_ALIASES or pred_norm.startswith("yes "):
            return 5, "yes_alias_match"
        if pred_norm in NO_ALIASES or pred_norm.startswith("no "):
            return 1, "yes_no_contradiction"
    if all(r in NO_ALIASES for r in ref_norms):
        if pred_norm in NO_ALIASES or pred_norm.startswith("no "):
            return 5, "no_alias_match"
        if pred_norm in YES_ALIASES or pred_norm.startswith("yes "):
            return 1, "yes_no_contradiction"

    # Token F1 / containment against best reference
    pred_tokens = set(pred_norm.split())
    best_f1 = 0.0
    best_recall = 0.0
    for rn in ref_norms:
        ref_tokens = set(rn.split())
        if not ref_tokens:
            continue
        inter = len(pred_tokens & ref_tokens)
        if inter == 0:
            continue
        prec = inter / len(pred_tokens)
        rec = inter / len(ref_tokens)
        f1 = 2 * prec * rec / (prec + rec)
        best_f1 = max(best_f1, f1)
        best_recall = max(best_recall, rec)

    if best_recall >= 0.99 and len(pred_tokens) <= max(len(r.split()) for r in ref_norms) + 3:
        return 5, "reference_contained"
    if best_f1 >= 0.75:
        return 4, f"high_token_overlap(f1={best_f1:.2f})"
    if best_f1 >= 0.45:
        return 3, f"partial_token_overlap(f1={best_f1:.2f})"
    if best_f1 > 0.0:
        return 2, f"weak_token_overlap(f1={best_f1:.2f})"
    return 1, "no_semantic_match"


@dataclass
class MatchScore:
    sigma: int  # 1..5 integer OpenEQA score
    llm_match: float  # (sigma - 1) / 4 in [0.0, 1.0]
    binary_correct: bool  # sigma >= 4
    source: str  # "llm_judge" | "rule_exact" | "rule_fallback"
    reason: str


class OpenEQAJudge:
    """Computes OpenEQA LLM-Match scores via an LLM judge with fast exact-match short-circuit."""

    def __init__(self, judge_backend: VLMBackend | None = None, *, short_circuit_exact: bool = True) -> None:
        self.judge_backend = judge_backend
        self.short_circuit_exact = short_circuit_exact

    def score(
        self,
        *,
        question: str,
        references: list[str],
        predicted: str,
        valid_json: bool = True,
    ) -> MatchScore:
        if not valid_json:
            return MatchScore(1, 0.0, False, "invalid_json", "Invalid structured answer JSON")
        if is_abstention(predicted):
            return MatchScore(1, 0.0, False, "abstained", "Model abstained with unknown")

        rule_sigma, rule_reason = rule_match_score(predicted, references)
        if self.short_circuit_exact and rule_sigma == 5 and rule_reason in (
            "exact_normalized_match",
            "yes_alias_match",
            "no_alias_match",
        ):
            return MatchScore(5, 1.0, True, "rule_exact", rule_reason)

        if self.judge_backend is not None:
            prompt = build_openeqa_llm_match_prompt(question, references, predicted)
            parsed, _ = self.judge_backend.generate_json(
                prompt,
                image_paths=None,
                max_new_tokens=96,
                temperature=0.0,
                tag="llm_match_judge",
            )
            if isinstance(parsed, dict) and type(parsed.get("score")) is int and 1 <= parsed["score"] <= 5:
                sigma = int(parsed["score"])
                return MatchScore(
                    sigma=sigma,
                    llm_match=(sigma - 1) / 4.0,
                    binary_correct=sigma >= 4,
                    source="llm_judge",
                    reason=str(parsed.get("reason", "")).strip()[:200],
                )

        return MatchScore(
            sigma=rule_sigma,
            llm_match=(rule_sigma - 1) / 4.0,
            binary_correct=rule_sigma >= 4,
            source="rule_fallback",
            reason=rule_reason,
        )


def export_human_audit_sample(
    scored_rows: list[dict[str, Any]],
    output_csv: str | Path,
    *,
    sample_size: int = 30,
    seed: int = 42,
) -> Path:
    """Export a stratified sample of predictions for manual LLM-Match verification (C6 requirement)."""
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Stratify across conditions so manual check covers all baselines evenly
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for row in scored_rows:
        by_cond.setdefault(row["condition"], []).append(row)

    picked: list[dict[str, Any]] = []
    per_cond = max(1, sample_size // max(1, len(by_cond)))
    for cond, items in sorted(by_cond.items()):
        non_abstain = [r for r in items if not is_abstention(r["answer"])]
        pool = non_abstain if len(non_abstain) >= per_cond else items
        chosen = rng.sample(pool, min(per_cond, len(pool)))
        picked.extend(chosen)

    fieldnames = [
        "question_id",
        "condition",
        "question",
        "reference_answers",
        "predicted_answer",
        "auto_sigma_1_to_5",
        "auto_llm_match",
        "auto_source",
        "auto_reason",
        "cited_step",
        "human_sigma_1_to_5",
        "human_citation_supported",
        "human_note",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in picked:
            writer.writerow(
                {
                    "question_id": r["question_id"],
                    "condition": r["condition"],
                    "question": r["question"],
                    "reference_answers": " | ".join(r.get("reference_answers", [])),
                    "predicted_answer": r["answer"],
                    "auto_sigma_1_to_5": r["sigma"],
                    "auto_llm_match": round(r["llm_match"], 3),
                    "auto_source": r["judge_source"],
                    "auto_reason": r["judge_reason"],
                    "cited_step": r.get("cited_step"),
                    "human_sigma_1_to_5": "",
                    "human_citation_supported": "",
                    "human_note": "",
                }
            )
    return out
